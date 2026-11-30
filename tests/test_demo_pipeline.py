"""Exercise the three sample tickets through the real SDK, handlers, retriever and artifact writer.

Only remote model/embedding responses are scripted. This is not a semantic GPT benchmark.
"""

import json

import pytest

from tests.api_stub import api_client, final_message, function_call
from triage.__main__ import ROOT, run_one
from triage.agent import DEFAULT_MODEL, HUMAN_REVIEW_RESPONSES, SPECIALIST_REVIEW_RESPONSES
from triage.retrieval import Retriever
from triage.tools import load_records

CASES = [
    {"id": "T001", "customer": "C101", "urgency": "high", "action": "route_to_specialist",
     "specialist": "billing", "types": ["payment", "credit_balance"], "sentiment": "frustrated",
     "queries": [("credit did not arrive", 0), ("paid twice", 1)], "reply": "Billing review is needed before the 14:00 pickup.",
     "context_call": ("get_payments", {"customer_id": "C101", "since": None})},
    {"id": "T002", "customer": "C102", "urgency": "critical", "action": "escalate_to_human",
     "specialist": None, "types": ["locker_access"], "sentiment": "frustrated",
     "queries": [("ไรเดอร์หลายคนเปิดประตูไม่ได้", 2)], "reply": "เคสนี้ต้องให้คนตรวจเร่งด่วน โดยยังไม่ยืนยันสาเหตุ",
     "context_call": ("get_site_status", {"site_code": "BKK-ARI"})},
    {"id": "T003", "customer": "C103", "urgency": "medium", "action": "auto_respond",
     "specialist": None, "types": ["label_printing", "feature_request"], "sentiment": "neutral",
     "queries": [("thermal label too small", 3), ("print on a schedule", 4)],
     "reply": "If you haven't tried it, choose Actual size. Printing on a schedule is not available.",
     "context_call": None},
]


@pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
def test_full_demo_pipeline(case, tmp_path):
    documents = json.loads((ROOT / "data/kb.json").read_text(encoding="utf-8"))
    basis = [[float(row == column) for column in range(len(documents))] for row in range(len(documents))]
    outputs = [[function_call("get_account", {"customer_id": case["customer"]}, "history")]]
    if case["context_call"]:
        name, arguments = case["context_call"]
        outputs.append([function_call(name, arguments, "context")])
    for index, (query, _) in enumerate(case["queries"]):
        outputs.append([function_call("search_kb", {"query": query}, f"kb_{index}")])
    kb_ids = [f"kb:{documents[index]['id']}" for _, index in case["queries"]]
    draft = {
        "urgency": case["urgency"], "product": None, "sentiment": case["sentiment"],
        "issues": [{"id": f"I{index}", "type": kind, "summary": kind, "status": "unresolved",
                    "evidence_ids": ["M1"]} for index, kind in enumerate(case["types"], 1)],
        "rationale": "Scripted API-boundary result, not a verified GPT prediction.",
        "evidence_ids": ["M1", f"account:{case['customer']}"] + kb_ids,
        "missing_information": [], "primary_action": case["action"], "specialist": case["specialist"],
        "response_draft": case["reply"],
        "reply_language": "th" if case["id"] == "T002" else "en",
        "handoff_summary": None if case["action"] == "auto_respond" else "Impact and evidence need review.",
    }
    outputs.append([final_message(draft)])
    requests = []
    client = api_client(outputs, requests, embedding_batches=[basis] + [[basis[index]] for _, index in case["queries"]])
    retriever = Retriever(client, documents, tmp_path / "cache.json")
    result = run_one(ROOT / f"data/tickets/{case['id']}.json", tmp_path / "out", client,
                     retriever, load_records(ROOT / "data"), DEFAULT_MODEL)
    assert result.run_status == "ok"
    assert result.decision.primary_action == case["action"]
    saved = json.loads((tmp_path / "out/result.json").read_text(encoding="utf-8"))
    trace = json.loads((tmp_path / "out/trace.json").read_text(encoding="utf-8"))
    expected_reply = HUMAN_REVIEW_RESPONSES[draft["reply_language"]] if case["action"] == "escalate_to_human" else case["reply"]
    if case["action"] == "route_to_specialist":
        expected_reply = SPECIALIST_REVIEW_RESPONSES[draft["reply_language"]].format(team="Billing")
    assert saved["decision"]["response_draft"] == expected_reply
    assert len({call["name"] for call in trace["tool_calls"]}) >= 2
    assert all("required_issue_types" not in json.dumps(request) for request in requests)
