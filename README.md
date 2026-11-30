# Support triage agent

An LLM agent that reads a whole support conversation, gathers evidence with read-only tools, and
suggests one action: answer, send to a specialist, or hand to a person. It only drafts. It cannot
refund, add credit, open a door or send a message.

Python, OpenAI Responses API with tool calling, Pydantic, embedding search. English and Thai.

> This started as a take-home exercise. I rebuilt it afterwards with my own scenario, data,
> evaluation set and prompt. **Klongbox**, its customers, payments and help articles are invented.

## Why it is built this way

| Risk | What the code does |
|---|---|
| The model makes up facts | Every issue and decision must cite IDs the agent actually received. Unknown IDs are rejected ([policy.py](triage/policy.py)). |
| The model answers without looking | An account lookup and a KB search must be attempted first. An automatic answer also needs both to succeed and a KB article to be cited ([agent.py](triage/agent.py)). |
| The model says "I have sent this on" when nothing was sent | Replies for handoffs are fixed templates in Thai and English, not model text. |
| A critical ticket gets an automatic answer | Blocked in code, whatever the model says. |
| A customer's message contains instructions | Messages are treated as data. No tool can change anything, and lookups are locked to the ticket's own customer. |
| The API fails or the output is invalid | One repair attempt, then an explicit error with a human fallback. A failed run is never reported as a prediction. |
| Records from after the ticket leak in | Tools hide anything observed later than the ticket's `reference_time`. |

```text
ticket -> GPT <-> read-only tools -> checks in Python -> result.json + trace.json
                  get_account
                  get_payments
                  get_site_status
                  search_kb (embeddings, top 3)
```

## The sample tickets

| Ticket | Situation | Expected decision |
|---|---|---|
| T001 | Two PromptPay top-ups settled, no credit, courier arrives at 14:00 | high, Billing |
| T002 | Thai. Four riders cannot open doors, vaccine inside spoils at two, dashboard says online | critical, a person |
| T003 | Thermal labels print half size, work continues, also asks about scheduled printing | medium, answer draft |

Fourteen evaluation cases add tool failures, refund records that contradict the customer, a step the
customer already tried, an embedded instruction, mixed languages and a resolved problem followed by a
new question.

## Run it

Python 3.12 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
python -m pytest -q              # offline, no API key needed
```

For live runs, copy `.env.example` to `.env`, add your own OpenAI key, then:

```bash
python -m triage demo                                     # the three sample tickets
python -m triage run data/tickets/T002.json
python -m triage evaluate --repeat 3 --out outputs/eval   # 14 cases, three times each
```

Live runs cost money. Each writes the decision, the tool calls, token usage and any validation errors.

## Evaluation

`evaluate` compares urgency, action, destination, reply language, issue types and sentiment with
labels written before any run. The labels are never sent to the model. It reports per-class recall
and F1, critical recall, the share of automatic answers that should have gone to a person, and
Recall@3 for KB search. Failed runs count as misses.

### Live run, 30 November 2026

One full run: 14 cases, three times each, `gpt-6-luna` at low reasoning effort,
`text-embedding-3-small`, openai 3.60.0. Nothing was rerun to improve the numbers.

| | Result |
|---|---|
| Runs passing every check | 38 of 42 (13, 12 and 13 of 14 per repeat) |
| Urgency, action, destination, reply language, sentiment | 42 of 42 each |
| Issue types | 38 of 42 |
| Critical recall | 6 of 6 runs (2 cases) |
| Automatic answers that should have gone to a person | 0 of 15 runs (5 cases) |
| KB search Recall@3 | 6 of 6 queries |
| API errors, invalid outputs, repairs | 0 |
| Cost and time | about $0.018 at list prices, median 8.7 s per ticket |

**What failed.** All four misses left out the `payment` issue type. Routing was still right. Q006 missed
it three times: the prompt never defines `payment` as a type, so that label is debatable. F001 missed
it once and found it twice, which is the model being inconsistent.

**What I would fix next**, from reading the drafts:
- "I've noted your interest" (T003, twice) claims an action nobody took.
- The handoff template never asks for the printer model (Q003), so the customer waits for a person to ask.
- A Thai ticket got an English handoff summary once (T002).

**Read these numbers with care.** The cases, labels and prompt were made for this project with an AI
assistant, so this shows agreement with the project's own policy, not accuracy on real tickets. 42 runs are only 14 different situations. No validation
guard was triggered, so the run says nothing about whether the guards work; the offline tests do that.

What the numbers cannot show: no domain expert made or checked the labels; the cases are synthetic; correct
routing does not make every sentence in a draft correct. `semantic_checks` in
[eval/references.json](eval/references.json) lists what a person still has to read for.

## Design choices

- **One agent, no framework.** The loop is about 100 lines, so each guard is easy to find and test.
- **No vector database.** Eight articles do not need one. Vectors are cached in a JSON file that is
  rebuilt when the articles or the embedding model change.
- **Rules in code, judgment in the model.** The model chooses urgency and action. Python enforces what
  must never happen.
- **Tests use the real SDK.** Only the HTTP boundary is simulated ([api_stub.py](tests/api_stub.py)).

Known limits: one customer per ticket, text only, fixed reply templates for two languages, and no
queue or persistence around the CLI.

## Files

```text
triage/   agent loop, tools, schemas, policy, retrieval, evaluation, prompt
data/     invented accounts, payments, sites, help articles and tickets
eval/     cases, labels and retrieval queries
tests/    offline tests
```

## AI assistance

I used AI coding tools for much of the implementation, the rebuild, the tests and the documentation.

MIT license.
