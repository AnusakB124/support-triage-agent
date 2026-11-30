"""The input and output contracts, shared by the CLI, tools and tests."""

from typing import Literal, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Customer(StrictModel):
    plan: str | None
    tenure_months: int | None
    site_code: str | None
    locker_count: int | None
    previous_contact_count: int | None


class Message(StrictModel):
    id: str = Field(min_length=1)
    sent_at: AwareDatetime
    text: str = Field(min_length=1)


class Ticket(StrictModel):
    ticket_id: str = Field(min_length=1)
    customer_id: str = Field(min_length=1)
    reference_time: AwareDatetime
    customer: Customer
    messages: list[Message] = Field(min_length=1)

    @model_validator(mode="after")
    def check_timeline(self) -> Self:
        ids = [message.id for message in self.messages]
        times = [message.sent_at for message in self.messages]
        if len(ids) != len(set(ids)):
            raise ValueError("message IDs must be unique")
        if times != sorted(times):
            raise ValueError("messages must be chronological")
        if times[-1] > self.reference_time:
            raise ValueError("messages cannot be later than reference_time")
        return self


Urgency = Literal["critical", "high", "medium", "low"]
Action = Literal["auto_respond", "route_to_specialist", "escalate_to_human"]
Specialist = Literal["billing", "device_support"]


class Issue(StrictModel):
    id: str
    type: Literal["payment", "credit_balance", "locker_access", "label_printing",
                  "feature_request", "other"] = Field(description=(
        "Topic, not failure state: label_printing includes how-to and malfunctions; "
        "feature_request includes feature-availability inquiries."
    ))
    summary: str
    status: Literal["unresolved", "resolved"]
    evidence_ids: list[str]


class DecisionFields(StrictModel):
    urgency: Urgency
    product: str | None = Field(description=(
        "Explicit product name supported by received evidence, otherwise null. "
        "Starter, Shop and Fleet are plans, not product names."
        " Generic descriptions such as 'the app' or 'the locker' are not names."
    ))
    sentiment: Literal["positive", "neutral", "frustrated", "angry", "unknown"]
    issues: list[Issue]
    rationale: str
    evidence_ids: list[str]
    missing_information: list[str]
    primary_action: Action
    reply_language: Literal["th", "en"]
    response_draft: str
    handoff_summary: str | None


class DraftDecision(DecisionFields):
    """The model picks an action and, only for routing, a specialist."""

    specialist: Specialist | None


class Decision(DecisionFields):
    """Public output: the application supplies the destination."""

    destination: Literal["billing", "device_support", "human_support"] | None


class Fallback(StrictModel):
    primary_action: Literal["escalate_to_human"] = "escalate_to_human"
    destination: Literal["human_support"] = "human_support"
    reason: str


class RunResult(StrictModel):
    ticket_id: str
    run_status: Literal["ok", "error"]
    decision: Decision | None
    error: str | None
    fallback: Fallback | None
