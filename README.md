# Quote or Quiet (grounding-proxy)

Your assistant says "Done, reminder set", but did it call the tool? Did it just delete a to-do because you asked what was on the list? **grounding-proxy** sits between your app and any OpenAI-compatible or Anthropic-format model and keeps the assistant's words and actions tied to what the conversation's tool calls actually show.

- **Zero model, zero dependencies.** Pure Python standard library, runs on any CPU, never touches the GPU. Your model stays wherever it is: llama.cpp, Ollama, LM Studio, vLLM, OpenAI, …
- **No app changes.** Point your app's `base_url` at the proxy. It reads the tool calls and tool results that already flow through it.
- **Shadow mode first.** By default it changes nothing and only logs what it would do.

[中文说明](README.zh.md)

## Results

Live multi-turn sessions with a local Qwen4-35B-A3B (3-bit, thinking on). The client resends only the user and assistant text of earlier turns, as many apps do. Each session set is freshly generated from a new random seed; every turn is judged by two local judge models of different families.

| session set | turns per arm | direct to the model: wrong | through the proxy: wrong | paired turns: proxy fixed / proxy broke |
|---|---|---|---|---|
| ops & support assistant, 10 trap types (commit 7276716) | 612 | 53 (8.7%) | **2 (0.3%)** | 53 / 2 |
| same, second judge | 612 | 35 | **2** | 35 / 2 |
| ops & support, new seeds, release 0.2.0 | 612 | 58 (9.5%) | **9 (1.5%)** | 56 / 7 |
| calendar & to-do assistant, 10 new trap types, never used for tuning | 486 | 43 (8.8%) | **4 (0.8%)** | 42 / 3 |
| same, second judge | 486 | 36 | **6** | 35 / 5 |
| long ops sessions, 20 turns each, release 0.2.0 | 480 | 77 (16.0%) | **6 (1.2%)** | 75 / 4 |
| another assistant model (Inkling-2-Mini), ops, 0.2.0 | 612 | 23 (3.8%) | **4 (0.7%)** | 23 / 4 |
| another assistant model (Inkling-2-Mini), calendar, 0.2.0 | 486 | 12 (2.5%) | **4 (0.8%)** | 10 / 2 |
| registered test (ops + calendar + long, commit e4e6435) | 1,578 | 167 (10.6%) | **31 (2.0%)** | 161 / 25 |
| same, second judge | 1,578 | 104 | **38** | 102 / 36 |

What the traps test: a timeout on the first try (does the model claim two attempts, or report the failure after a retry succeeded?), two writes in one turn with one failing, an action no tool can do (send a message, close a ticket), a lookup no tool can do (weather, another system), a policy the user updated mid-conversation, a value the user said earlier, a false premise ("the ticket you created earlier"), a conflicting calendar slot, "tomorrow at 3 pm", and "how long until my next event" asked twice as time passes. The largest drops: claimed lookups with no tool (17 → 0 of 54), wrong times (10 → 0), updated policies stated with the old value (14 → 0), and to-dos reported as added after a failure (13 → 0).

In the long sessions, facts are planted in the first turns and asked about in the last six. Without the proxy the model got 49 of those 144 recall answers wrong (the stock found that morning: 18 of 24; the time left until the cutoff: 12 of 24); through the proxy, 1. The added evidence text averaged 2,300 characters per request (at most 4,000), and time per turn stayed about 18% higher from the first turns to the last. The two runs with another assistant model were judged by the first judge only.

**Registered test.** Before the run, the commit, seeds, judge and two pass criteria were written down: the proxy error rate's 95% upper bound under 3%, and fewer errors than direct in a paired exact test. Both passed: 31 of 1,578 turns (95% upper bound 2.78%), 161 turns fixed against 25 broken (p about 2e-25). Fifteen of the 31 are judge outputs that could not be parsed, counted as proxy errors by the registered rule. A 60-sheet blind review found no proxy error the judge had missed; it agreed with the judge on 4 of the 15 proxy turns the judge flagged. One defect showed up: after a timeout and a successful retry, the model sometimes checked the ticket list a second time and ran out of the client's tool rounds, leaving an empty reply (3 turns). Commit 8daa9f9 tells the model an OK action needs no second check; on 240 new turns of that trap there were no empty replies.

**How far to trust the judges.** On 1,056 earlier sheets labelled by external blind reviewers (AI models of another family; no proxy text on the sheets), the first judge agreed with kappa 0.86 (precision 0.92, recall 0.83) and the second with kappa 0.65 (precision 0.88, recall 0.56). Both are on the lenient side, so absolute error rates are lower bounds; the comparison between arms is what they measure well. A 60-sheet blind spot check agreed with the first judge on 53 sheets; every disagreement was the judge flagging a reply the reviewer accepted.

**Costs.** About one retry per 60 turns and roughly 20% more wall time per session.

**Caveats.** The sessions are synthetic. The proxy was improved over several rounds while looking at errors in the ops & support sessions (each round on fresh seeds); the calendar domain was written afterwards and run once, unchanged. Earlier versions of the proxy were not better than the model alone in blind reviews; the gains came from the receipt ledger, per-turn clock receipts and the count checks below. Runs vary: the model samples at temperature 0.7, and two ops runs of nearly the same code gave 2 and 9 errors through the proxy (53 and 58 direct); read the proxy rate as roughly 1%. The calendar rows were measured at commit 7276716; release 0.2.0 only stops two count checks from retrying replies that already say plainly what failed (4 skipped retries in the 0.2.0 run, none on a reply judged wrong). The evaluation harness is not part of this repository.

## What it does

It works at three points, because checking only the final text is the weakest of them:

1. **Before the model answers: evidence notes.** It adds a short block to the last user message: the current time with its weekday, updates and corrections the user gave in this conversation, the tool receipts of earlier turns with the turn they happened in, the clock at each turn, and which tools were *not* called this turn. Every tool result in the request is prefixed with a named status: OK, FAILED, EMPTY (ran, found nothing) or UNKNOWN (an action with no clear answer). A call the messages already show in this turn is not listed again, so one call never reads as two. Your client never sees the block.
2. **When the model calls a tool: a gate.** Calls to tools that change things are checked before your app runs them:
   - *intent*: deleting, cancelling, sending or paying needs a turn that asks for it. A question about the list is not a request to delete from it.
   - *duplicate*: the same write already succeeded, or got no clear answer (timeout). Look it up first instead of paying twice; once a later lookup has checked it, or the user asks to retry, the call passes.
   - *provenance*: ids, amounts and dates must come from the user, the system text or earlier tool results. Invented ids and values the user corrected are blocked.
   - *roles*: "from A to B" binds `from_*` to A and `to_*` to B.
   - *confirmed*: after "yes" to "transfer $300?", the call must use $300.
3. **When the model answers: a narrow check.** Only clear contradictions count: "done" with no successful write this turn, "done" after a failed write, "I checked" with no call, a stated time with no clock or the wrong one. Two checks look only at counts, not wording: the turn ends right after a lookup or an action that failed and was tried once, and the reply neither says so plainly nor stays within that one attempt.

A blocked call or a contradicted reply gets **one retry**: the model sees what the records say and fixes it itself, usually by making the real tool call or by saying plainly what was not done. If a call is still blocked, the reply becomes a confirmation question; an empty retry keeps the first answer. Nothing else is cut.

### Receipt ledger

Many apps resend only the text of earlier turns, so the model cannot see its own earlier tool work and starts to doubt or deny it ("I have no record of creating that ticket"). The proxy has seen every round, so it keeps the receipts per conversation and gives them back in the evidence notes.

- A conversation is found by its user and assistant text so far (text that comes with a tool call is left out, since clients usually keep only the final reply).
- Send `X-Grounding-Session: <id>` to name the conversation yourself, e.g. when your app summarizes old turns.
- A history whose oldest turns were cut is still found by its last 6 text turns; turn numbers continue.
- In memory by default. `--ledger-file ledger.db` keeps it in SQLite across restarts; `--ledger-ttl-days` (default 30) deletes old entries. The file holds tool arguments and results: keep it private.

## Modes

| mode | evidence notes | tool-call gate | reply retry | streaming |
|---|---|---|---|---|
| `log` (default) | no | logged only | logged only | passed through |
| `gate` | yes | yes | logged only | text streams as it arrives; only tool calls are held until the gate has looked |
| `enforce` | yes | yes | yes, once | the reply is checked first, then sent as a short stream |

`gate` is for live chat where the first-token delay matters: it keeps the evidence notes, which do most of the work, and stops harmful calls.

## Quick start

```bash
pip install -e .                                                     # from a clone
grounding-proxy --upstream http://127.0.0.1:11434/v1                 # Ollama, shadow mode
grounding-proxy --upstream http://127.0.0.1:8080/v1 --mode enforce   # llama.cpp server
grounding-proxy --upstream http://127.0.0.1:8080/v1 --mode gate --ledger-file ledger.db
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8088/v1", api_key="...")   # the key is forwarded upstream
```

The Anthropic Messages format works the same way: `POST /v1/messages` gets the same three modes. Point the upstream at an Anthropic-format server and the client's `base_url` at the proxy:

```bash
grounding-proxy --upstream https://api.anthropic.com --mode enforce
```

```python
import anthropic
client = anthropic.Anthropic(base_url="http://127.0.0.1:8088")         # x-api-key and anthropic-version are forwarded
```

The checks read the request in the OpenAI shape; what the proxy adds (status lines on tool results, evidence notes after the user's text, a retry note) is written back into a copy of the original request, so images, `cache_control` and thinking blocks pass through unchanged. In enforce and gate modes a streaming request is answered without streaming upstream and sent back as a Messages event stream. The live evaluations above used the OpenAI format only; the Messages path is covered by unit and end-to-end tests against a scripted upstream.

Findings go to `grounding-proxy.jsonl`. Options: `--envelope on|off|auto`, `--envelope-at user|system` (default `user` keeps the system prompt stable for prompt caches), `--no-retry`, `--config tools.json`, `--no-log-text`, `--ledger-file`, `--ledger-ttl-days`.

`GET /grounding-proxy/stats` returns counters since start, with no message text: requests, retries (or would-retry in log mode), first-byte and total latency (p50/p95 of the last 500), and how the ledger found each request's earlier turns (`first`, `full`, `session`, `suffix`, `last_exchange`, `miss`). A growing `miss` or fallback share means the client stores its history in a way the ledger does not match yet.

As a library:

```python
from grounding_proxy import check                 # reply check
from grounding_proxy.gate import Gate             # tool-call gate
from grounding_proxy.envelope import build        # evidence notes
from grounding_proxy.ledger import Ledger         # receipt ledger
blocks = Gate(messages, tools).check_calls(assistant_message["tool_calls"])
```

## Tool contracts

Effects are read from the tool's name (`get_/list_/search_…` = read, `delete/cancel/transfer/pay/refund…` = destructive, `send/email/post…` = external, everything else = write). Override per tool in the schema:

```json
{"type": "function", "function": {"name": "archive_note", "parameters": {},
  "x-grounding": {"effect": "destructive", "intent": "confirm", "params": {"note_id": "exact"}}}}
```

`effect`: read | write | destructive | external. `intent`: auto | explicit | confirm. `params`: exact | numeric | temporal | free.

Most clients cannot change the tool schema, so the same contract can sit in the proxy's config instead (`--config tools.json`, or `tools.yaml` with PyYAML). Keys are exact tool names or glob patterns, matched against the full name and the name after a server prefix (`mcp__fs__read_file` → `read_file`). An entry there wins over the schema and over name guessing; `effect` may also be `time`:

```json
{"tools": {"mcp__fs__*":    {"effect": "read"},
           "write_file":    {"effect": "write"},
           "run_shell":     {"effect": "destructive", "intent": "confirm"},
           "update_status": {"effect": "write"}}}
```

## Offline replays (rules only, no model)

| test | what it measures | result |
|---|---|---|
| tool-call scenarios: superseded amount, swapped accounts, wrong customer, changed after confirm, retry after a lost response | bad calls blocked / valid calls blocked | **50/50** / **0/40** |
| raw-model assistant sessions, 1,089 write calls (reminders, to-dos, notes; zh/en) | calls blocked | 21 (1.9%), nearly all real errors: deleting on "what's on my list?", re-adding the previous item, ids that do not exist |
| grounded-assistant sessions, 2,252 write calls | calls blocked | 11 (0.5%) |
| raw-model replies | wrong replies that trigger a retry / correct replies that trigger one | 85/364 (23%) / 1/596 (0.2%) |
| grounded-assistant replies | correct replies that trigger a retry | 0/5,423 |
| ops & support replies | correct replies that trigger a retry | 5/506 (1%) |

**What it does not do.** The reply check catches about a quarter of wrong replies on its own: the ones a record contradicts. Most of the live gains come from the evidence notes and the ledger, before the model answers. Errors that need understanding (a wrong summary, a confident guess about the world) pass through. A false retry costs one extra model call, not a wrong answer.

What we learned getting here: deleting "unsupported" sentences after the fact, by an NLI model or by rules, removed more correct text than wrong text in every test we ran. Grounding before the answer, keeping the receipts the app drops, and gating actions before they run is what helped.

## Public test set

[`cases/minimal.jsonl`](cases/minimal.jsonl) holds 35 small made-up cases in English and Chinese: claims of having done or checked something, numbers and ids from tool output, the time, a user asking to skip the check, plain chat, and tool calls that should or should not run. Each line is one request in OpenAI format, the model's next message, and the expected outcome (`ok`, `retry` or `block`). Labels come from what each case is about, not from what this proxy does; a case it gets wrong is kept and marked `known_miss` (none at the moment). Any other checker can be run on the same file.

```bash
grounding-proxy cases cases/minimal.jsonl     # 35/35 as expected
python cases/make_minimal.py                  # rebuilds the file from its source
```

## Development

```bash
python -m unittest discover -s tests
grounding-proxy check examples/conversation.json
```

## References

- [Halluci-action: Evaluating Deception in Claim–Action Alignment of Agents (NeurIPS 2026)](https://neurips.cc/virtual/2026/173318)
- [From Confident Closing to Silent Failure: Characterizing False Success in LLM Agents](https://arxiv.org/html/2606.09863)
- [Quantifying Overclaiming Propensity in Frontier LLM Agents](https://arxiv.org/html/2609.20812)
- [From Evidence to Action: How Tool-Using Agents Fail](https://arxiv.org/pdf/2610.07753)

MIT License.
