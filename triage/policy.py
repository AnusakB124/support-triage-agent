"""Small, deterministic constraints. Semantic correctness is evaluated separately."""

from triage.schemas import Decision, DraftDecision


def destination_for(action: str, specialist: str | None) -> str | None:
    if action == "auto_respond":
        return None
    if action == "escalate_to_human":
        return "human_support"
    if action == "route_to_specialist" and specialist in {"billing", "device_support"}:
        return specialist
    raise ValueError("routing requires a valid specialist")


def validate_decision(draft: DraftDecision, available_ids: set[str]) -> Decision:
    if draft.product is not None and draft.product.strip().casefold() in {"starter", "shop", "fleet"}:
        raise ValueError("Starter, Shop and Fleet are plans, not products; use an evidenced product name or null")
    if draft.product is not None and draft.product.strip().casefold() in {
        "app", "the app", "application", "product", "locker", "the locker", "label",
    }:
        raise ValueError("generic product descriptions are not names; use an evidenced product name or null")
    if draft.urgency == "critical" and draft.primary_action != "escalate_to_human":
        raise ValueError("critical tickets require human escalation")
    if draft.primary_action != "route_to_specialist" and draft.specialist is not None:
        raise ValueError("specialist must be null unless routing")
    if draft.primary_action == "auto_respond" and draft.handoff_summary is not None:
        raise ValueError("auto-response must not claim a handoff")
    if draft.primary_action != "auto_respond" and not draft.handoff_summary:
        raise ValueError("handoff summary is required for routing or escalation")
    if not draft.issues or not draft.rationale.strip() or not draft.response_draft.strip():
        raise ValueError("issues, rationale and response draft are required")
    if len({issue.id for issue in draft.issues}) != len(draft.issues):
        raise ValueError("issue IDs must be unique")
    references = set(draft.evidence_ids)
    for issue in draft.issues:
        if not issue.evidence_ids:
            raise ValueError("every issue needs evidence")
        references.update(issue.evidence_ids)
    if not draft.evidence_ids or not references <= available_ids:
        raise ValueError("evidence IDs must refer to received messages, records or KB results")

    fields = draft.model_dump(exclude={"specialist"})
    return Decision(**fields, destination=destination_for(draft.primary_action, draft.specialist))
