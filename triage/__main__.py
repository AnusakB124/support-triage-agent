"""Command-line entry point. Run `python -m triage --help`."""

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError
from pydantic import ValidationError

from triage.agent import DEFAULT_MODEL, failure_result, triage_ticket
from triage.evaluation import evaluate, format_summary
from triage.files import write_outputs
from triage.retrieval import DEFAULT_EMBEDDING_MODEL, Retriever
from triage.schemas import RunResult, Ticket
from triage.tools import Tools, load_records

ROOT = Path(__file__).resolve().parents[1]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Triage support tickets using GPT and read-only tools.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index-kb", help="Create the KB embedding cache.")
    run = commands.add_parser("run", help="Triage one full ticket snapshot.")
    run.add_argument("ticket", help="Path to a ticket JSON file.")
    run.add_argument("--out", default="outputs/run", help="Directory for result.json and trace.json.")
    for name in ("demo", "evaluate"):
        command = commands.add_parser(name, help=f"Run the bundled {name} cases.")
        command.add_argument("--out", default=f"outputs/{name}")
        if name == "evaluate":
            command.add_argument("--json", action="store_true", help="Print the full JSON report instead of the readable summary.")
            command.add_argument("--repeat", type=int, default=1, choices=range(1, 6), help="Run every case this many times to check consistency.")
    return parser


def run_one(path: Path, directory: Path, client: OpenAI, retriever: Retriever,
            records: dict, model: str) -> RunResult:
    try:
        ticket = Ticket.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError) as error:
        result = failure_result(path.stem, f"invalid_input:{type(error).__name__}")
        trace = {"error": result.error, "tool_calls": []}
        if isinstance(error, ValidationError):
            trace["input_errors"] = [{"field": list(item["loc"]), "type": item["type"]}
                                     for item in error.errors(include_input=False)]
    else:
        tools = Tools(ticket, records, retriever.search)
        result, trace = triage_ticket(ticket, client, tools, model=model)
        trace["embedding_model"] = retriever.model
    write_outputs(directory, result, trace)
    return result


def main() -> int:
    args = build_parser().parse_args()
    load_dotenv(ROOT / ".env", override=False, encoding="utf-8-sig")
    if not os.environ.get("OPENAI_API_KEY"):
        print("Set OPENAI_API_KEY in .env or your environment. Offline tests do not need a key.", file=sys.stderr)
        return 2
    try:
        with OpenAI(timeout=30.0, max_retries=1) as client:
            documents = json.loads((ROOT / "data/kb.json").read_text(encoding="utf-8"))
            embedding_model = os.getenv("OPENAI_EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL
            retriever = Retriever(client, documents, ROOT / ".cache/kb.json", model=embedding_model)
            model = os.getenv("OPENAI_MODEL") or DEFAULT_MODEL
            if args.command == "index-kb":
                index = retriever.index()
                summary = {"model": index["model"], "documents": len(index["documents"]),
                           "fingerprint": index["fingerprint"]}
                print(json.dumps(summary, indent=2))
                return 0
            if args.command == "evaluate":
                report = evaluate(ROOT, Path(args.out), client, retriever, model, args.repeat)
                print(json.dumps(report, ensure_ascii=False, indent=2) if args.json
                      else format_summary(report, Path(args.out) / "report.json"))
                failed = report["failed_runs"] or report["failed_case_checks"] or report["retrieval"]["failed_queries"]
                return 1 if failed else 0

            records = load_records(ROOT / "data")
            if args.command == "run":
                result = run_one(Path(args.ticket), Path(args.out), client, retriever, records, model)
                print(result.model_dump_json(indent=2))
                return 0 if result.run_status == "ok" else 1
            results = [run_one(path, Path(args.out) / path.stem, client, retriever, records, model)
                       for path in sorted((ROOT / "data/tickets").glob("*.json"))]
            print(json.dumps([result.model_dump(mode="json") for result in results], ensure_ascii=False, indent=2))
            return 1 if any(result.run_status == "error" for result in results) else 0
    except (OSError, ValueError, OpenAIError) as error:
        print(f"Command failed ({type(error).__name__}). Check configuration and input files.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
