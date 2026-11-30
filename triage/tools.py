"""Read-only tools. Every lookup is scoped to this ticket and its reference time."""

import json
from datetime import datetime
from pathlib import Path
from typing import Callable

from openai import OpenAIError, pydantic_function_tool
from pydantic import AwareDatetime, Field, ValidationError

from triage.schemas import StrictModel, Ticket


class AccountArguments(StrictModel):
    customer_id: str


class PaymentArguments(AccountArguments):
    since: AwareDatetime | None


class SiteArguments(StrictModel):
    site_code: str


class SearchArguments(StrictModel):
    query: str = Field(min_length=1, max_length=1000)


TOOL_ARGUMENTS = {
    "get_account": (AccountArguments, "Read the current customer's account and support history."),
    "get_payments": (PaymentArguments, "Read this customer's top-up and refund records; since can be null."),
    "get_site_status": (SiteArguments, "Read dashboard and fault-register snapshots for a locker site, e.g. BKK-ARI."),
    "search_kb": (SearchArguments, "Search product documentation for one issue. Returns ranked evidence, not a guaranteed answer."),
}


def tool_definitions() -> list[dict]:
    definitions = []
    for name, (arguments, description) in TOOL_ARGUMENTS.items():
        # The SDK generates a strict JSON schema from the same model used by the handler.
        function = pydantic_function_tool(arguments, name=name, description=description)["function"]
        definitions.append({"type": "function", **function})
    return definitions


def load_records(directory: Path) -> dict:
    return {
        name: json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))
        for name in ("accounts", "payments", "sites")
    }


class Tools:
    def __init__(self, ticket: Ticket, records: dict, search_kb: Callable[[str], list[dict]]):
        self.ticket = ticket
        self.records = records
        self.search = search_kb
        self.available_ids = {message.id for message in ticket.messages} | {"ticket:customer"}
        self.attempted = set()
        self.succeeded = set()

    def execute(self, name: str, arguments_json: str) -> dict:
        if name not in TOOL_ARGUMENTS:
            return {"status": "error", "error": "unknown_tool", "evidence_ids": []}
        self.attempted.add(name)
        if name in self.records.get("fail_tools", []):
            return {"status": "error", "error": "simulated_tool_failure", "evidence_ids": []}
        arguments_model = TOOL_ARGUMENTS[name][0]
        try:
            arguments = arguments_model.model_validate_json(arguments_json)
            if isinstance(arguments, AccountArguments):
                if arguments.customer_id != self.ticket.customer_id:
                    raise ValueError("customer_id must match the current ticket")
            handlers = {
                "get_account": self.get_account,
                "get_payments": self.get_payments,
                "get_site_status": self.get_site_status,
                "search_kb": self.search_kb,
            }
            result = handlers[name](arguments)
        except ValidationError:
            return {"status": "error", "error": "invalid_arguments", "evidence_ids": []}
        except (ValueError, OSError, OpenAIError) as error:
            # Do not expose exception text: an API exception may contain credentials.
            return {"status": "error", "error": f"tool_failure:{type(error).__name__}", "evidence_ids": []}

        self.available_ids.update(result["evidence_ids"])
        if result["status"] == "ok":
            self.succeeded.add(name)
        return result

    def get_account(self, arguments: AccountArguments) -> dict:
        matches = [record for record in self.records["accounts"]
                   if record["customer_id"] == arguments.customer_id and self._visible(record)]
        if not matches:
            return {"status": "not_found", "data": None,
                    "evidence_ids": [f"lookup:account:{arguments.customer_id}"]}
        latest = max(matches, key=lambda record: datetime.fromisoformat(record["observed_at"]))
        return {"status": "ok", "data": latest, "evidence_ids": [latest["id"]]}

    def get_payments(self, arguments: PaymentArguments) -> dict:
        if arguments.since and arguments.since > self.ticket.reference_time:
            raise ValueError("since cannot be in the future")
        records = [record for record in self.records["payments"]
                   if record["customer_id"] == arguments.customer_id and self._visible(record)
                   and (arguments.since is None or datetime.fromisoformat(record["created_at"]) >= arguments.since)]
        return {"status": "ok" if records else "not_found", "data": records,
                "evidence_ids": [record["id"] for record in records]
                or [f"lookup:payments:{arguments.customer_id}"]}

    def get_site_status(self, arguments: SiteArguments) -> dict:
        records = [record for record in self.records["sites"]
                   if arguments.site_code.casefold() in [code.casefold() for code in record["site_codes"]]
                   and self._visible(record)]
        return {"status": "ok" if records else "not_found", "data": records,
                "evidence_ids": [record["id"] for record in records]
                or [f"lookup:sites:{arguments.site_code}"]}

    def search_kb(self, arguments: SearchArguments) -> dict:
        documents = self.search(arguments.query)
        return {"status": "ok" if documents else "not_found", "data": documents,
                "evidence_ids": [document["evidence_id"] for document in documents]}

    def _visible(self, record: dict) -> bool:
        return datetime.fromisoformat(record["observed_at"]) <= self.ticket.reference_time
