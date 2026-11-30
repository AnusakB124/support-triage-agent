"""One bounded GPT/tool loop. A failed run never becomes a fake prediction."""

import json
from pathlib import Path
from time import perf_counter

from openai import OpenAI, OpenAIError
from pydantic import ValidationError

from triage.policy import validate_decision
from triage.schemas import DraftDecision, Fallback, RunResult, Ticket
from triage.tools import Tools, tool_definitions

DEFAULT_MODEL = "gpt-6-luna"
PROMPT = Path(__file__).with_name("system_prompt.md")
HUMAN_REVIEW_RESPONSES = {"th": (
    "เรื่องนี้จำเป็นต้องให้เจ้าหน้าที่ตรวจสอบและพิจารณาขั้นตอนถัดไป "
    "ขณะนี้ยังไม่สามารถยืนยันผลการดำเนินการหรือระยะเวลาแก้ไขได้"
), "en": (
    "This issue requires a support agent’s review to determine the next steps. "
    "We cannot yet confirm the outcome or resolution time."
)}
SPECIALIST_REVIEW_RESPONSES = {"th": (
    "เรื่องนี้จำเป็นต้องให้ทีม {team} ตรวจสอบและพิจารณาขั้นตอนถัดไป "
    "ขณะนี้ยังไม่ได้ส่งเรื่องต่อ และยังไม่สามารถยืนยันผลหรือระยะเวลาแก้ไขได้"
), "en": (
    "This issue requires {team} review to determine the next steps. "
    "The handoff has not been sent, and we cannot yet confirm the outcome or resolution time."
)}


def failure_result(ticket_id: str, reason: str) -> RunResult:
    return RunResult(ticket_id=ticket_id, run_status="error", decision=None,
                     error=reason, fallback=Fallback(reason=reason))


def triage_ticket(ticket: Ticket, client: OpenAI, tools: Tools,
                  model: str = DEFAULT_MODEL, max_requests: int = 8,
                  max_tool_calls: int = 12) -> tuple[RunResult, dict]:
    history = [{"role": "user", "content": ticket.model_dump_json()}]
    trace = {"ticket_id": ticket.ticket_id, "model": model, "execution": "openai_api",
             "tool_calls": [], "model_calls": [], "validation_errors": []}
    request_options = {"reasoning": {"effort": "low"}} if model == DEFAULT_MODEL else {}
    trace["reasoning_effort"] = "low" if model == DEFAULT_MODEL else None
    started = perf_counter()
    repair_used = False

    try:
        instructions = PROMPT.read_text(encoding="utf-8")
        for _ in range(max_requests):
            response = client.responses.parse(
                model=model, instructions=instructions, input=history,
                tools=tool_definitions(), text_format=DraftDecision,
                parallel_tool_calls=False, store=False,
                **request_options,
            )
            trace["model_calls"].append({
                "id": response.id, "model": response.model, "status": response.status,
                "usage": response.usage.model_dump() if response.usage else None,
            })
            if response.status != "completed":
                raise ValueError("model_response_incomplete")
            for item in response.output:
                if item.type == "message" and any(part.type == "refusal" for part in item.content):
                    raise ValueError("model_refusal")
                # Replay API field names, without absent values or SDK parsing metadata.
                history.append(item.model_dump(by_alias=True, exclude_none=True, exclude={
                    "parsed_arguments": True, "content": {"__all__": {"parsed"}},
                }))

            calls = [item for item in response.output if item.type == "function_call"]
            if calls:
                if len(trace["tool_calls"]) + len(calls) > max_tool_calls:
                    raise ValueError("tool_call_limit")
                for call in calls:
                    result = tools.execute(call.name, call.arguments)
                    trace["tool_calls"].append({"call_id": call.call_id, "name": call.name,
                                                "arguments": call.arguments, "result": result})
                    history.append({"type": "function_call_output", "call_id": call.call_id,
                                    "output": json.dumps(result, ensure_ascii=False)})
                continue

            try:
                if response.output_parsed is None:
                    raise ValueError("model_returned_no_decision")
                required_tools = {"get_account", "search_kb"}
                if not required_tools <= tools.attempted:
                    raise ValueError("call get_account and search_kb before deciding")
                draft = response.output_parsed
                if draft.primary_action != "route_to_specialist" and draft.specialist is not None:
                    trace.setdefault("normalizations", []).append({
                        "model_call": len(trace["model_calls"]), "field": "specialist",
                        "before": draft.specialist, "after": None,
                    })
                    draft = draft.model_copy(update={"specialist": None})
                reply = None
                if draft.primary_action == "escalate_to_human":
                    reply = HUMAN_REVIEW_RESPONSES[draft.reply_language]
                elif draft.primary_action == "route_to_specialist" and draft.specialist is not None:
                    team = {"billing": "Billing", "device_support": "Device Support"}[draft.specialist]
                    reply = SPECIALIST_REVIEW_RESPONSES[draft.reply_language].format(team=team)
                if reply is not None:
                    trace.setdefault("normalizations", []).append({
                        "model_call": len(trace["model_calls"]), "field": "response_draft",
                        "before": draft.response_draft, "after": reply,
                    })
                    draft = draft.model_copy(update={"response_draft": reply})
                decision = validate_decision(draft, tools.available_ids)
                if decision.primary_action == "auto_respond":
                    if not required_tools <= tools.succeeded:
                        raise ValueError("auto-response requires successful context tools")
                    if not any(ref.startswith("kb:") for ref in decision.evidence_ids):
                        raise ValueError("auto-response requires received KB evidence")
                result = RunResult(ticket_id=ticket.ticket_id, run_status="ok", decision=decision,
                                   error=None, fallback=None)
                trace["elapsed_seconds"] = round(perf_counter() - started, 3)
                return result, trace
            except ValueError as error:
                trace["validation_errors"].append(str(error))
                if repair_used:
                    raise ValueError("decision_validation_failed") from error
                repair_used = True
                history.append({"role": "user", "content": (
                    "Application validation rejected your decision: " + str(error)
                    + ". Return a complete corrected decision, including consistent rationale and response."
                    + " Use tools if evidence is missing. Do not claim an external action was executed."
                )})
        reason = "model_request_limit"
    except (OpenAIError, ValidationError, OSError) as error:
        reason = f"execution_failed:{type(error).__name__}"
    except ValueError as error:
        reason = str(error)

    trace["error"] = reason
    trace["elapsed_seconds"] = round(perf_counter() - started, 3)
    return failure_result(ticket.ticket_id, reason), trace
