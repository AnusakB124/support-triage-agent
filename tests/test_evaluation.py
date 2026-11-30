import json
from pathlib import Path

from triage.evaluation import check_decision, classification_metrics, load_case
from triage.policy import validate_decision
from triage.schemas import DraftDecision


def test_failed_predictions_are_not_counted_as_successful_critical_detection():
    metrics = classification_metrics([("critical", "critical"), ("critical", None), ("high", "high")],
                                     ["critical", "high", "medium", "low"])
    assert metrics["per_class"]["critical"]["recall"] == 0.5
    assert metrics["failed_predictions"] == 1
    assert sum(sum(row) for row in metrics["confusion_matrix"]) == 2
    assert metrics["per_class"]["low"]["f1"] is None


def test_extraction_is_checked_not_only_urgency_and_action(draft_data):
    decision = validate_decision(DraftDecision.model_validate(draft_data), {"M1"})
    reference = {"urgency": "high", "primary_action": "route_to_specialist", "destination": "billing",
                 "product": None, "reply_language": "en", "required_issue_types": ["payment", "credit_balance"],
                 "required_unresolved_types": ["credit_balance"], "allowed_sentiments": ["frustrated"]}
    checks = check_decision(decision, reference)
    assert checks["urgency"] is True
    assert checks["primary_action"] is True
    assert checks["issue_types"] is False
    assert checks["unresolved_issues"] is False


def test_case_overrides_do_not_leak_into_other_cases_or_model_input():
    root = Path(__file__).resolve().parents[1]
    cases = json.loads((root / "eval/cases.json").read_text(encoding="utf-8"))
    base = {"accounts": [], "payments": [], "sites": []}
    failed = next(case for case in cases if case["id"] == "F001")
    ticket, records = load_case(root, failed, base)
    assert records["fail_tools"]
    assert "fail_tools" not in base
    assert "fail_tools" not in ticket.model_dump_json()
    for case in cases:
        loaded, _ = load_case(root, case, base)
        assert loaded.ticket_id == case["id"]
