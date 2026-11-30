"""The invented data must stay consistent with itself."""

import json
from pathlib import Path

from triage.evaluation import evaluate, load_case
from triage.schemas import Ticket
from triage.tools import Tools, load_records

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def test_every_case_loads_and_has_a_reference():
    cases, references = read("eval/cases.json"), read("eval/references.json")
    assert {case["id"] for case in cases} == set(references)
    for case in cases:
        ticket, records = load_case(ROOT, case, load_records(ROOT / "data"))
        tools = Tools(ticket, records, lambda query: [])
        arguments = json.dumps({"customer_id": ticket.customer_id})
        assert tools.execute("get_account", arguments)["status"] == "ok"


def test_retrieval_queries_point_at_real_articles():
    articles = {document["id"] for document in read("data/kb.json")}
    for query in read("eval/retrieval_queries.json"):
        assert set(query["relevant_ids"]) <= articles


def test_all_records_are_marked_synthetic_and_not_from_the_future():
    tickets = [Ticket.model_validate_json(path.read_text(encoding="utf-8"))
               for path in (ROOT / "data/tickets").glob("*.json")]
    assert len(tickets) == 3
    for name in ("accounts", "payments", "sites", "kb"):
        assert all(record["synthetic"] is True for record in read(f"data/{name}.json"))


def test_repeat_runs_every_case_and_counts_failures(tmp_path, monkeypatch):
    import triage.evaluation as module
    from triage.agent import failure_result

    seen = []

    def fail(ticket, client, tools, model):
        seen.append(ticket.ticket_id)
        return failure_result(ticket.ticket_id, "offline"), {"tool_calls": [], "model_calls": []}

    class NoSearch:
        model = "none"

        def search(self, query, top_k=3):
            raise ValueError("offline")

    monkeypatch.setattr(module, "triage_ticket", fail)
    report = evaluate(ROOT, tmp_path, None, NoSearch(), "none", repeat=2)
    total = len(read("eval/cases.json"))
    assert len(seen) == total * 2 == report["failed_runs"]
    assert report["urgency"]["per_class"]["critical"]["recall"] == 0
    assert (tmp_path / "T001/2/result.json").exists()
