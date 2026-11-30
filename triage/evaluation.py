"""Reference-based checks. Gold labels stay outside the agent's input."""

import json
from copy import deepcopy
from pathlib import Path

from openai import OpenAIError

from triage.agent import triage_ticket
from triage.files import write_json, write_outputs
from triage.schemas import Decision, Ticket
from triage.tools import Tools, load_records

URGENCIES = ["critical", "high", "medium", "low"]
ACTIONS = ["auto_respond", "route_to_specialist", "escalate_to_human"]


def format_summary(report: dict, report_path: Path) -> str:
    """Render existing metrics; do not change scoring or the saved JSON report."""
    def score(value):
        return "N/A" if value is None else f"{value:.4f}"

    def percent(value):
        return "N/A" if value is None else f"{value:.2%}"

    cases = report["cases"]
    passed = sum(row["run_status"] == "ok" and bool(row["checks"])
                 and all(row["checks"].values()) for row in cases)
    retrieval = report["retrieval"]
    critical = report["urgency"]["per_class"]["critical"]
    critical_index = report["urgency"]["labels"].index("critical")
    caught = report["urgency"]["confusion_matrix"][critical_index][critical_index]
    lines = ["=== Evaluation summary ===", f"Model: {report['model']}",
             f"Cases passing all checks : {passed}/{len(cases)}",
             f"Run errors               : {report['failed_runs']}",
             f"Cases with wrong fields  : {report['failed_case_checks']}",
             f"Urgency Macro-F1         : {score(report['urgency']['macro_f1'])}",
             f"Action Macro-F1          : {score(report['action']['macro_f1'])}",
             f"Critical Recall          : {percent(critical['recall'])} ({caught}/{critical['support']})",
             f"Wrong auto-response rate : {percent(report['policy_inappropriate_auto_response_rate'])}"
             f" ({report['auto_responses']} auto-responses)",
             f"Mean Retrieval Recall@3  : {score(retrieval['mean_recall_at_3'])}"
             f" ({retrieval['scored_queries']} answerable queries)",
             f"Retrieval errors         : {retrieval['failed_queries']}", "",
             "Field checks (run errors count as not passing):"]
    fields = dict.fromkeys(field for row in cases for field in (row["checks"] or {}))
    for field in fields:
        count = sum(row["run_status"] == "ok" and (row["checks"] or {}).get(field, False)
                    for row in cases)
        lines.append(f"  {field:<22} {count}/{len(cases)}")
    for row in cases:
        if row["run_status"] != "ok":
            lines.append(f"  ERROR {row['id']} (attempt {row['attempt']}): {row['error']}")
        elif row["checks"] and not all(row["checks"].values()):
            failed = ", ".join(field for field, ok in row["checks"].items() if not ok)
            lines.append(f"  FAIL {row['id']} (attempt {row['attempt']}): {failed}")
    for kind in ("urgency", "action"):
        metric = report[kind]
        labels = metric["labels"]
        width = max(len(label) for label in labels) + 2
        lines += ["", f"{kind.title()} confusion matrix (rows=expected, columns=predicted):",
                  " " * width + "".join(f"{label:>{width}}" for label in labels)]
        lines.extend(f"{label:<{width}}" + "".join(f"{count:>{width}}" for count in counts)
                     for label, counts in zip(labels, metric["confusion_matrix"]))
    lines += ["", "Matrices show completed predictions; recall/F1 also count run errors as misses.",
              "Reply meaning/language still needs manual review. Auto-response rate checks routing only.",
              "No-answer queries are excluded from mean Recall@3; inspect them in the report.",
              f"Full report: {report_path}",
              f"SUMMARY: cases {passed}/{len(cases)} | urgency F1 {score(report['urgency']['macro_f1'])}"
              f" | action F1 {score(report['action']['macro_f1'])}"
              f" | critical recall {percent(critical['recall'])}"
              f" | wrong auto {percent(report['policy_inappropriate_auto_response_rate'])}"
              f" | retrieval R@3 {score(retrieval['mean_recall_at_3'])}"
              f" | errors: runs {report['failed_runs']}, retrieval {retrieval['failed_queries']}"]
    return "\n".join(lines)


def classification_metrics(rows: list[tuple[str, str | None]], labels: list[str]) -> dict:
    matrix = [[0 for _ in labels] for _ in labels]
    for expected, predicted in rows:
        if predicted is not None:
            matrix[labels.index(expected)][labels.index(predicted)] += 1
    per_class = {}
    for index, label in enumerate(labels):
        support = sum(expected == label for expected, _ in rows)
        predictions = sum(predicted == label for _, predicted in rows)
        correct = matrix[index][index]
        per_class[label] = {
            "support": support, "predictions": predictions,
            "precision": correct / predictions if predictions else None,
            "recall": correct / support if support else None,
            "f1": 2 * correct / (support + predictions) if support + predictions else None,
        }
    scores = [values["f1"] for values in per_class.values() if values["f1"] is not None]
    return {"labels": labels, "confusion_matrix": matrix, "per_class": per_class,
            "macro_f1": sum(scores) / len(scores) if scores else None,
            "failed_predictions": sum(predicted is None for _, predicted in rows),
            "matrix_scope": "completed predictions only; support/recall/F1 include failed runs as misses"}


def check_decision(decision: Decision, reference: dict) -> dict[str, bool]:
    checks = {field: getattr(decision, field) == reference[field]
              for field in ("urgency", "primary_action", "destination", "reply_language", "product")}
    types = {issue.type for issue in decision.issues}
    unresolved = {issue.type for issue in decision.issues if issue.status == "unresolved"}
    checks["issue_types"] = set(reference["required_issue_types"]) <= types
    checks["unresolved_issues"] = set(reference["required_unresolved_types"]) <= unresolved
    checks["sentiment"] = decision.sentiment in reference["allowed_sentiments"]
    return checks


def load_case(root: Path, case: dict, base_records: dict) -> tuple[Ticket, dict]:
    data = json.loads((root / case["ticket"]).read_text(encoding="utf-8"))
    data["ticket_id"] = case["id"]
    data["messages"].extend(case.get("append_messages", []))
    records = deepcopy(base_records)
    records.update(deepcopy(case.get("record_overrides", {})))
    return Ticket.model_validate(data), records


def evaluate_retrieval(queries: list[dict], retriever) -> dict:
    results = []
    for query in queries:
        try:
            documents = retriever.search(query["query"])
            retrieved = [document["id"] for document in documents]
            error = None
        except (OpenAIError, OSError, ValueError) as failure:
            retrieved = []
            error = type(failure).__name__
        relevant = set(query["relevant_ids"])
        recall = len(relevant & set(retrieved)) / len(relevant) if relevant else None
        results.append({**query, "retrieved_ids": retrieved, "recall_at_3": recall, "error": error,
                        "no_answer_review": "pending" if not relevant else None})
    scored = [row["recall_at_3"] for row in results if row["recall_at_3"] is not None]
    by_language = {}
    for language in sorted({row["language"] for row in results}):
        scores = [row["recall_at_3"] for row in results
                  if row["language"] == language and row["recall_at_3"] is not None]
        by_language[language] = {"scored_queries": len(scores),
                                 "mean_recall_at_3": sum(scores) / len(scores) if scores else None}
    return {"queries": results, "scored_queries": len(scored), "by_language": by_language,
            "mean_recall_at_3": sum(scored) / len(scored) if scored else None,
            "failed_queries": sum(row["error"] is not None for row in results),
            "limits": "Answered-query API failures count as zero recall; no-answer queries require manual review."}


def evaluate(root: Path, output: Path, client, retriever, model: str, repeat: int = 1) -> dict:
    cases = json.loads((root / "eval/cases.json").read_text(encoding="utf-8"))
    references = json.loads((root / "eval/references.json").read_text(encoding="utf-8"))
    base_records = load_records(root / "data")
    results, urgency_rows, action_rows = [], [], []
    for case, attempt in [(case, n) for n in range(1, repeat + 1) for case in cases]:
        ticket, records = load_case(root, case, base_records)
        result, trace = triage_ticket(ticket, client, Tools(ticket, records, retriever.search), model=model)
        trace["embedding_model"] = retriever.model
        target = output / case["id"]
        write_outputs(target / str(attempt) if repeat > 1 else target, result, trace)
        reference = references[case["id"]]
        decision = result.decision
        checks = check_decision(decision, reference) if decision else None
        urgency_rows.append((reference["urgency"], decision.urgency if decision else None))
        action_rows.append((reference["primary_action"], decision.primary_action if decision else None))
        results.append({"id": case["id"], "family": case["family"], "attempt": attempt,
                        "run_status": result.run_status, "error": result.error, "checks": checks,
                        "semantic_review": {"status": "pending", "checklist": reference["semantic_checks"]}})

    auto = [pair for pair in action_rows if pair[1] == "auto_respond"]
    queries = json.loads((root / "eval/retrieval_queries.json").read_text(encoding="utf-8"))
    report = {
        "model": model, "embedding_model": retriever.model, "repeat": repeat, "cases": results,
        "failed_runs": sum(row["run_status"] == "error" for row in results),
        "failed_case_checks": sum(row["checks"] is not None and not all(row["checks"].values()) for row in results),
        "urgency": classification_metrics(urgency_rows, URGENCIES),
        "action": classification_metrics(action_rows, ACTIONS),
        "auto_responses": len(auto),
        "policy_inappropriate_auto_response_rate": sum(expected != predicted for expected, predicted in auto) / len(auto) if auto else None,
        "retrieval": evaluate_retrieval(queries, retriever),
        "limitations": [
            "Synthetic developer labels measure agreement with our policy, not expert ground truth.",
            "The cases were written by the developer; they are not a holdout or a production accuracy estimate.",
            "Auto-response rate checks reference actions only, not factual correctness of every sentence.",
            "Semantic evidence support, deadlines, language and unsupported claims require manual review.",
        ],
    }
    write_json(output / "report.json", report)
    return report
