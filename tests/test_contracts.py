from copy import deepcopy

import pytest
from pydantic import ValidationError

from triage.policy import validate_decision
from triage.schemas import DraftDecision, Ticket


def test_ticket_rejects_future_message(ticket_data):
    ticket_data["messages"][0]["sent_at"] = "2026-11-30T13:00:00+07:00"
    with pytest.raises(ValidationError, match="reference_time"):
        Ticket.model_validate(ticket_data)


def test_ticket_rejects_naive_timestamps(ticket_data):
    ticket_data["reference_time"] = "2026-11-30T12:30:00"
    with pytest.raises(ValidationError):
        Ticket.model_validate(ticket_data)


def test_ticket_rejects_duplicate_or_unordered_messages(ticket_data):
    duplicate = deepcopy(ticket_data["messages"][0])
    ticket_data["messages"].append(duplicate)
    with pytest.raises(ValidationError, match="unique"):
        Ticket.model_validate(ticket_data)
    duplicate["id"] = "M2"
    duplicate["sent_at"] = "2026-11-30T08:00:00+07:00"
    with pytest.raises(ValidationError, match="chronological"):
        Ticket.model_validate(ticket_data)


def test_unknown_product_is_allowed_and_destination_is_derived(draft_data):
    decision = validate_decision(DraftDecision.model_validate(draft_data), {"M1"})
    assert decision.product is None
    assert decision.destination == "billing"
    assert "specialist" not in decision.model_dump()


@pytest.mark.parametrize("plan", ["Shop", " starter ", "FLEET"])
def test_plan_names_are_not_products(draft_data, plan):
    draft_data["product"] = plan
    with pytest.raises(ValueError, match="plan"):
        validate_decision(DraftDecision.model_validate(draft_data), {"M1"})


def test_named_product_is_not_forced_to_null(draft_data):
    draft_data["product"] = "Klongbox Counter"
    decision = validate_decision(DraftDecision.model_validate(draft_data), {"M1"})
    assert decision.product == "Klongbox Counter"


@pytest.mark.parametrize("label", ["the locker", "The App", " app "])
def test_generic_product_descriptions_are_not_names(draft_data, label):
    draft_data["product"] = label
    with pytest.raises(ValueError, match="generic"):
        validate_decision(DraftDecision.model_validate(draft_data), {"M1"})


def test_human_always_goes_to_human_support(draft_data):
    draft_data.update(primary_action="escalate_to_human", specialist=None)
    decision = validate_decision(DraftDecision.model_validate(draft_data), {"M1"})
    assert decision.destination == "human_support"


def test_critical_cannot_auto_respond(draft_data):
    draft_data.update(urgency="critical", primary_action="auto_respond", specialist=None,
                      handoff_summary=None)
    with pytest.raises(ValueError, match="critical"):
        validate_decision(DraftDecision.model_validate(draft_data), {"M1"})


def test_specialist_and_evidence_must_be_valid(draft_data):
    draft_data["specialist"] = None
    with pytest.raises(ValueError, match="specialist"):
        validate_decision(DraftDecision.model_validate(draft_data), {"M1"})
    draft_data["specialist"] = "billing"
    draft_data["issues"][0]["evidence_ids"] = ["invented-record"]
    with pytest.raises(ValueError, match="evidence"):
        validate_decision(DraftDecision.model_validate(draft_data), {"M1"})
