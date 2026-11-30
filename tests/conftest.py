import pytest


@pytest.fixture
def ticket_data():
    return {
        "ticket_id": "TEST",
        "customer_id": "C101",
        "reference_time": "2026-11-30T12:30:00+07:00",
        "customer": {
            "plan": "Shop", "tenure_months": 11, "site_code": None,
            "locker_count": None, "previous_contact_count": 0,
        },
        "messages": [{
            "id": "M1", "sent_at": "2026-11-30T09:40:00+07:00",
            "text": "My top-up did not arrive.",
        }],
    }


@pytest.fixture
def draft_data():
    return {
        "urgency": "high", "product": None, "sentiment": "frustrated",
        "issues": [{
            "id": "I1", "type": "payment", "summary": "Top-up missing",
            "status": "unresolved", "evidence_ids": ["M1"],
        }],
        "rationale": "The missing top-up needs Billing review.",
        "evidence_ids": ["M1"], "missing_information": [],
        "primary_action": "route_to_specialist", "specialist": "billing",
        "response_draft": "This needs Billing review.",
        "reply_language": "en",
        "handoff_summary": "Top-up missing; check the payment record.",
    }
