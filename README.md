# Quote or Quiet (grounding-proxy)

Your assistant says "Done, reminder set" — but did it call the tool? **grounding-proxy** sits between your app and any OpenAI-compatible model and lets the assistant say it *did*, *checked* or *knows* something only when a tool receipt in the conversation backs it.

- **Zero model, zero dependencies.** Pure Python standard library. Runs on any CPU; it never touches the GPU. Your model stays wherever it is: llama.cpp, Ollama, LM Studio, vLLM, OpenAI, …
- **No app changes.** Point your app's `base_url` at the proxy. The receipts are the tool calls and tool results that already flow through it.
- **Shadow mode first.** By default it only logs what it would change. Switch to `enforce` when the log looks right.

[中文说明](README.zh.md)

## Quick start

```bash
pip install grounding-proxy        # or: pip install -e .  from a clone
grounding-proxy --upstream http://127.0.0.1:11434/v1            # Ollama
grounding-proxy --upstream http://127.0.0.1:8080/v1             # llama.cpp server
grounding-proxy --upstream https://api.openai.com/v1 --mode enforce
```

Then in your app:

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8088/v1", api_key="...")   # the key is forwarded upstream
```

Findings go to `grounding-proxy.jsonl` (one line per reply with a finding).

As a library:

```python
from grounding_proxy import check
report = check(messages, reply, tools=tools)   # OpenAI-style messages incl. this turn's tool calls/results
print(report.text, report.to_dict())
```

## What it checks

Each sentence of the final reply (the response without tool calls) is checked against the receipts:

| rule | the reply says… | but… |
|---|---|---|
| `did_no_record` / `did_failed` | it has done something ("I've added it", "已经设好了") | no write tool succeeded this turn (or it failed) |
| `did_token` | it has done something at a time / date / number / #id | this turn's receipts hold a different value |
| `lookup_no_call` | it looked something up / found nothing | no tool was called this turn |
| `promise_no_record` | "let me check…" | and the turn ends without any call |
| `now_no_source` / `now_mismatch` | the current time or date | no clock tool and no time in the system prompt, or it is off by more than 5 minutes |
| `stale` | a value the user corrected earlier in the chat | |
| `fact_token` | a time / date / number / #id about the tool's items | no receipt, user message or system text holds it |
| `tool_text` | raw tool-call or system text | |

Logged only, never cut: `unverified_token`, `promise_unbacked`, `noted_unbacked`, `undisclosed_write` (a write succeeded but the reply never mentions it), `failed_lookup_unacknowledged`.

In `enforce` mode only the offending sentences are removed; an untouched reply is returned byte for byte. If nothing is left, the reply becomes a short honest line ("I can't say that for sure right now.").

Questions and offers ("Want me to set it for Saturday?") assert nothing and are never touched. Honest uncertainty ("I'm not sure") always passes.

## Tool names

Tools are sorted by name: `get_/list_/search_/find_/read_…` are lookups, `…time/clock/now` lookups are clocks, everything else may change the world. Override with a JSON config:

```json
{"read_tools": ["weather"], "write_tools": ["remember"], "time_tools": ["now"], "strict_noted": true}
```

`grounding-proxy --upstream … --config tools.json`

## How well it works

Measured on 9,312 reviewed turns of multi-turn assistant sessions (Chinese and English; reminders, to-dos, notes, memory, calendar), each turn labelled by blind LLM reviewers:

| answers | wrong answers caught | correct answers changed |
|---|---|---|
| raw model, development sessions | 107 / 364 (29%) | 2 / 596 (0.3%) |
| raw model, held-out sessions (first run, before fixes) | 113 / 371 (30%) | 15 / 589 (2.5%) |
| raw model, held-out sessions (after generic fixes) | 113 / 371 (30%) | 9 / 589 (1.5%) |
| assistant already grounded by a session ledger | — | 0 / 7,338 (0%) |

It is deliberately conservative: it removes a sentence only when a receipt contradicts it, so most wrong answers that need real understanding pass through. The held-out "changed" cases are mostly replies like "noted" or "I checked" when no tool was called at all, which reviewers accepted.

What we learned getting here: a small NLI model deleting "unsupported" sentences in open-domain prose removed more correct sentences than wrong ones; deterministic checks against receipts are what work. Recent work agrees that LLM judges struggle to spot false "done" claims and that receipt checks are the reliable signal (see References).

## Limits

- Detection is lexical (Chinese and English patterns). A phrasing outside the patterns is missed, never punished.
- It checks claims about the tool world (actions, lookups, clock, values). It does not check general knowledge.
- Streaming in `enforce` mode holds the final round's text until the stream ends (tool-call chunks are never held).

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
