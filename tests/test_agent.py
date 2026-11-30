import json

import httpx2
import pytest
from openai import OpenAI

from triage.agent import HUMAN_REVIEW_RESPONSES, triage_ticket
from triage.schemas import Ticket
from triage.tools import Tools, load_records
from tests.api_stub import api_client, final_message, function_call
from tests.test_tools import DATA


def kb_result(query):
    return [{"id": "credit-missing", "evidence_id": "kb:credit-missing",
             "title": "Missing credit", "content": "Billing reviews missing credit.",
             "applies_to": ["all plans"], "score": 0.9, "synthetic": True}]


def tool_sequence():
    return [
        [function_call("get_account", {"customer_id": "C101"}, "history")],
        [function_call("search_kb", {"query": "missing credit"}, "kb")],
    ]


def test_real_sdk_round_trip_executes_handlers(ticket_data, draft_data):
    requests = []
    draft_data["evidence_ids"] += ["account:C101", "kb:credit-missing"]
    client = api_client(tool_sequence() + [[final_message(draft_data)]], requests)
    tools = Tools(Ticket.model_validate(ticket_data), load_records(DATA), kb_result)
    result, trace = triage_ticket(tools.ticket, client, tools)
    assert result.run_status == "ok"
    assert result.decision.destination == "billing"
    assert "requires Billing review" in result.decision.response_draft
    outputs = [item for item in requests[-1]["input"] if item.get("type") == "function_call_output"]
    assert outputs[0]["call_id"] == "history"
    assert json.loads(outputs[0]["output"])["data"]["plan"] == "Shop"
    assert [call["name"] for call in trace["tool_calls"]] == ["get_account", "search_kb"]
    assert requests[-1]["text"]["format"]["strict"] is True
    assert all(request["model"] == "gpt-6-luna" and request["reasoning"] == {"effort": "low"}
               for request in requests)
    assert trace["reasoning_effort"] == "low"


def test_model_override_omits_luna_reasoning_setting(ticket_data, draft_data):
    requests = []
    client = api_client(tool_sequence() + [[final_message(draft_data)]], requests)
    tools = Tools(Ticket.model_validate(ticket_data), load_records(DATA), kb_result)
    result, trace = triage_ticket(tools.ticket, client, tools, model="gpt-4.1-mini-2025-04-14")
    assert result.run_status == "ok"
    assert all("reasoning" not in request for request in requests)
    assert trace["reasoning_effort"] is None


def test_plan_product_triggers_repair_without_discarding_case_details(ticket_data, draft_data):
    invalid = {**draft_data, "product": "Shop"}
    requests = []
    client = api_client(tool_sequence() + [[final_message(invalid)], [final_message(draft_data)]], requests)
    tools = Tools(Ticket.model_validate(ticket_data), load_records(DATA), kb_result)
    result, trace = triage_ticket(tools.ticket, client, tools)
    assert result.run_status == "ok"
    assert result.decision.product is None
    assert result.decision.handoff_summary == draft_data["handoff_summary"]
    assert len(trace["validation_errors"]) == 1
    assert "plans, not products" in trace["validation_errors"][0]
    assert len(requests) == 4


def test_continuation_uses_api_names_and_omits_absent_optional_fields(ticket_data, draft_data):
    outputs = tool_sequence()
    outputs[0][0]["async"] = False
    requests = []
    client = api_client(outputs + [[final_message(draft_data)]], requests)
    tools = Tools(Ticket.model_validate(ticket_data), load_records(DATA), kb_result)
    result, _ = triage_ticket(tools.ticket, client, tools)
    assert result.run_status == "ok"
    calls = [item for item in requests[-1]["input"] if item.get("type") == "function_call"]
    assert calls[0]["async"] is False
    for call in calls:
        assert "async_" not in call
        assert "caller" not in call
        assert "namespace" not in call
        assert "parsed_arguments" not in call
        assert all(value is not None for value in call.values())


def test_policy_repair_regenerates_the_whole_decision(ticket_data, draft_data):
    invalid = {**draft_data, "urgency": "critical"}
    corrected = {**invalid, "primary_action": "escalate_to_human", "specialist": None,
                 "response_draft": "This needs urgent human review.",
                 "handoff_summary": "Critical impact; human review needed."}
    requests = []
    client = api_client(tool_sequence() + [[final_message(invalid)], [final_message(corrected)]], requests)
    tools = Tools(Ticket.model_validate(ticket_data), load_records(DATA), kb_result)
    result, trace = triage_ticket(tools.ticket, client, tools)
    assert result.run_status == "ok"
    assert result.decision.destination == "human_support"
    assert result.decision.response_draft == HUMAN_REVIEW_RESPONSES["en"]
    assert trace["normalizations"][-1]["before"] == corrected["response_draft"]
    assert len(trace["validation_errors"]) == 1
    for item in requests[-1]["input"]:
        assert "parsed_arguments" not in item
        if item.get("type") == "message":
            assert all("parsed" not in part for part in item["content"])


def test_escalation_normalizes_specialist_after_prerequisite_repair(ticket_data, draft_data):
    draft_data.update(urgency="critical", primary_action="escalate_to_human",
                      specialist="device_support",
                      response_draft="We have escalated your case and will update you shortly.")
    requests = []
    client = api_client([[final_message(draft_data)]] + tool_sequence()
                        + [[final_message(draft_data)]], requests)
    tools = Tools(Ticket.model_validate(ticket_data), load_records(DATA), kb_result)
    result, trace = triage_ticket(tools.ticket, client, tools)
    assert result.run_status == "ok"
    assert result.decision.destination == "human_support"
    assert result.decision.response_draft == HUMAN_REVIEW_RESPONSES["en"]
    assert len(requests) == 4
    assert trace["validation_errors"] == ["call get_account and search_kb before deciding"]
    assert trace["normalizations"] == [{"model_call": 4, "field": "specialist",
                                        "before": "device_support", "after": None},
                                       {"model_call": 4, "field": "response_draft",
                                        "before": draft_data["response_draft"],
                                        "after": HUMAN_REVIEW_RESPONSES["en"]}]


@pytest.mark.parametrize("language", ["th", "en"])
def test_human_reply_uses_selected_language_without_extra_call(ticket_data, draft_data, language):
    draft_data.update(primary_action="escalate_to_human", specialist=None,
                      reply_language=language, response_draft="Already escalated!")
    requests = []
    client = api_client(tool_sequence() + [[final_message(draft_data)]], requests)
    tools = Tools(Ticket.model_validate(ticket_data), load_records(DATA), kb_result)
    result, trace = triage_ticket(tools.ticket, client, tools)
    assert result.run_status == "ok"
    assert result.decision.reply_language == language
    assert result.decision.response_draft == HUMAN_REVIEW_RESPONSES[language]
    assert len(requests) == 3
    assert trace["normalizations"][-1]["before"] == "Already escalated!"


@pytest.mark.parametrize("language", ["th", "en"])
@pytest.mark.parametrize("specialist", ["billing", "device_support"])
def test_specialist_reply_does_not_claim_delivery(ticket_data, draft_data, language, specialist):
    draft_data.update(specialist=specialist, reply_language=language,
                      response_draft="I've sent this to Billing; it is under review.")
    requests = []
    client = api_client(tool_sequence() + [[final_message(draft_data)]], requests)
    tools = Tools(Ticket.model_validate(ticket_data), load_records(DATA), kb_result)
    result, trace = triage_ticket(tools.ticket, client, tools)
    assert result.run_status == "ok"
    reply = result.decision.response_draft
    assert "I've sent" not in reply and "under review" not in reply
    assert ("ยังไม่ได้ส่ง" in reply) if language == "th" else ("has not been sent" in reply)
    assert ("Billing" if specialist == "billing" else "Device Support") in reply
    assert result.decision.handoff_summary == draft_data["handoff_summary"]
    assert result.decision.issues[0].summary == draft_data["issues"][0]["summary"]
    assert len(requests) == 3
    assert trace["normalizations"][-1]["before"] == draft_data["response_draft"]


@pytest.mark.parametrize("language", [None, "fr"])
def test_unsupported_reply_language_fails_closed(ticket_data, draft_data, language):
    draft_data["reply_language"] = language
    client = api_client(tool_sequence() + [[final_message(draft_data)]], [])
    tools = Tools(Ticket.model_validate(ticket_data), load_records(DATA), kb_result)
    result, _ = triage_ticket(tools.ticket, client, tools)
    assert result.run_status == "error"
    assert result.decision is None


def test_loop_limit_returns_failure_not_a_fake_classification(ticket_data):
    requests = []
    client = api_client(tool_sequence(), requests)
    tools = Tools(Ticket.model_validate(ticket_data), load_records(DATA), kb_result)
    result, trace = triage_ticket(tools.ticket, client, tools, max_requests=2)
    assert result.run_status == "error"
    assert result.decision is None
    assert result.fallback.destination == "human_support"
    assert len(requests) == 2


def test_refusal_is_not_a_successful_decision(ticket_data):
    refusal = {"id": "msg_refusal", "type": "message", "role": "assistant", "status": "completed",
               "content": [{"type": "refusal", "refusal": "Cannot comply."}]}
    client = api_client([[refusal]], [])
    tools = Tools(Ticket.model_validate(ticket_data), load_records(DATA), kb_result)
    result, _ = triage_ticket(tools.ticket, client, tools)
    assert result.run_status == "error"
    assert result.error == "model_refusal"


def test_incomplete_response_and_tool_budget_fail_honestly(ticket_data, draft_data):
    tools = Tools(Ticket.model_validate(ticket_data), load_records(DATA), kb_result)
    incomplete = api_client([[final_message(draft_data)]], [], response_status="incomplete")
    result, _ = triage_ticket(tools.ticket, incomplete, tools)
    assert result.run_status == "error"
    limited = api_client(tool_sequence(), [])
    result, trace = triage_ticket(tools.ticket, limited, tools, max_tool_calls=1)
    assert result.run_status == "error"
    assert result.error == "tool_call_limit"
    assert len(trace["tool_calls"]) == 1


def test_repeated_invalid_evidence_returns_fallback(ticket_data, draft_data):
    draft_data["evidence_ids"] = ["invented"]
    client = api_client(tool_sequence() + [[final_message(draft_data)], [final_message(draft_data)]], [])
    tools = Tools(Ticket.model_validate(ticket_data), load_records(DATA), kb_result)
    result, trace = triage_ticket(tools.ticket, client, tools)
    assert result.run_status == "error"
    assert result.decision is None
    assert len(trace["validation_errors"]) == 2


def test_tool_failure_can_produce_an_honest_human_handoff(ticket_data, draft_data):
    def unavailable(query):
        raise OSError("simulated backend outage")

    draft_data.update(primary_action="escalate_to_human", specialist=None,
                      rationale="KB lookup failed; human review is needed.")
    requests = []
    client = api_client(tool_sequence() + [[final_message(draft_data)]], requests)
    tools = Tools(Ticket.model_validate(ticket_data), load_records(DATA), unavailable)
    result, trace = triage_ticket(tools.ticket, client, tools)
    assert result.run_status == "ok"
    assert result.decision.destination == "human_support"
    assert trace["tool_calls"][-1]["result"]["status"] == "error"
    assert "kb:credit-missing" not in tools.available_ids


def test_api_errors_do_not_expose_credentials(ticket_data):
    def reject(request):
        return httpx2.Response(401, json={"error": {
            "message": "Invalid key: secret-do-not-log", "type": "invalid_request_error",
            "param": None, "code": "invalid_api_key",
        }})

    client = OpenAI(api_key="secret-do-not-log", max_retries=0,
                    http_client=httpx2.Client(transport=httpx2.MockTransport(reject)))
    tools = Tools(Ticket.model_validate(ticket_data), load_records(DATA), kb_result)
    result, trace = triage_ticket(tools.ticket, client, tools)
    assert result.run_status == "error"
    assert "secret-do-not-log" not in result.model_dump_json() + json.dumps(trace)
