from pathlib import Path

from triage.schemas import Ticket
from triage.tools import Tools, load_records

DATA = Path(__file__).resolve().parents[1] / "data"


def test_history_reads_real_fixture_and_rejects_other_customer(ticket_data):
    tools = Tools(Ticket.model_validate(ticket_data), load_records(DATA), lambda query: [])
    result = tools.execute("get_account", '{"customer_id":"C101"}')
    assert result["data"]["plan"] == "Shop"
    assert result["evidence_ids"] == ["account:C101"]
    forbidden = tools.execute("get_account", '{"customer_id":"C103"}')
    assert forbidden["status"] == "error"
    assert forbidden["evidence_ids"] == []


def test_future_history_is_not_exposed(ticket_data):
    ticket_data["reference_time"] = "2026-11-30T10:00:00+07:00"
    tools = Tools(Ticket.model_validate(ticket_data), load_records(DATA), lambda query: [])
    result = tools.execute("get_account", '{"customer_id":"C101"}')
    assert result["status"] == "not_found"
    assert result["data"] is None


def test_invalid_tool_arguments_return_an_explicit_error(ticket_data):
    tools = Tools(Ticket.model_validate(ticket_data), load_records(DATA), lambda query: [])
    for arguments in ('not json', '{"customer_id":"C101","refund":true}'):
        result = tools.execute("get_account", arguments)
        assert result["status"] == "error"
        assert not result["evidence_ids"]


def test_transactions_filter_customer_event_time_and_snapshot_time(ticket_data):
    records = load_records(DATA)
    future = {**records["payments"][0], "id": "future", "observed_at": "2026-12-01T10:00:00+07:00"}
    other = {**records["payments"][0], "id": "other", "customer_id": "C103"}
    records["payments"] += [future, other]
    tools = Tools(Ticket.model_validate(ticket_data), records, lambda query: [])
    result = tools.execute("get_payments", '{"customer_id":"C101","since":"2026-11-30T10:00:00+07:00"}')
    assert result["evidence_ids"] == ["payment:P502"]
    assert result["data"][0]["status"] == "settled"


def test_site_snapshot_does_not_invent_a_confirmed_fault(ticket_data):
    tools = Tools(Ticket.model_validate(ticket_data), load_records(DATA), lambda query: [])
    result = tools.execute("get_site_status", '{"site_code":"bkk-ari"}')
    assert {row["status"] for row in result["data"]} == {"online", "no_known_fault"}
    assert "confirmed_fault" not in {row["status"] for row in result["data"]}
    missing = tools.execute("get_site_status", '{"site_code":"unlisted"}')
    assert missing["status"] == "not_found"


def test_simulated_failure_and_no_kb_are_explicit(ticket_data):
    records = load_records(DATA)
    records["fail_tools"] = ["get_account"]
    tools = Tools(Ticket.model_validate(ticket_data), records, lambda query: [])
    assert tools.execute("get_account", '{"customer_id":"C101"}')["status"] == "error"
    assert tools.execute("search_kb", '{"query":"unsupported"}')["status"] == "not_found"
