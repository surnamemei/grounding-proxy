# Quote or Quiet (grounding-proxy)

Your assistant says "Done, reminder set", but did it call the tool? Did it just delete a to-do because you asked what was on the list? **grounding-proxy** sits between your app and any OpenAI-compatible model and keeps the assistant's words and actions tied to what the conversation's tool calls actually show.

- **Zero model, zero dependencies.** Pure Python standard library, runs on any CPU, never touches the GPU. Your model stays wherever it is: llama.cpp, Ollama, LM Studio, vLLM, OpenAI, …
- **No app changes.** Point your app's `base_url` at the proxy. It reads the tool calls and tool results that already flow through it.
- **Shadow mode first.** By default it changes nothing and only logs what it would do.

[中文说明](README.zh.md)

## What it does (enforce mode)

It works at three points, because checking only the final text is the weakest of them:

1. **Before the model answers: evidence notes.** It adds a short block to the request: the current time (or "not given"), values the user corrected, tool results from earlier turns and this turn, and which tools were *not* called this turn. The model answers from that instead of from memory. Your client never sees it.
2. **When the model calls a tool: a gate.** Calls to tools that change things are checked before your app runs them:
   - *intent*: deleting, cancelling, sending or paying needs a turn that asks for it. A question about the list is not a request to delete from it.
   - *duplicate*: the same write already succeeded, or got no clear answer (timeout). Look it up first instead of paying twice.
   - *provenance*: ids, amounts and dates must come from the user, the system text or earlier tool results. Invented ids and values the user corrected are blocked.
   - *roles*: "from A to B" binds `from_*` to A and `to_*` to B.
   - *confirmed*: after "yes" to "transfer $300?", the call must use $300.
3. **When the model answers: a narrow check.** Only clear contradictions count: "done" with no successful write this turn, "done" after a failed write, "I checked" with no call, a stated time with no clock or the wrong one.

A blocked call or a contradicted reply gets **one retry**: the model sees what the records say and fixes it itself, usually by making the real tool call or by saying plainly what was not done. If a call is still blocked, the reply becomes a confirmation question. Nothing else is cut.

## Quick start

```bash
pip install -e .                                                     # from a clone
grounding-proxy --upstream http://127.0.0.1:11434/v1                 # Ollama, shadow mode
grounding-proxy --upstream http://127.0.0.1:8080/v1 --mode enforce   # llama.cpp server
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8088/v1", api_key="...")   # the key is forwarded upstream
```

Findings go to `grounding-proxy.jsonl`. Options: `--envelope on|off|auto`, `--envelope-at user|system` (default `user` keeps the system prompt stable for prompt caches), `--no-retry`, `--config tools.json`, `--no-log-text`.

As a library:

```python
from grounding_proxy import check                 # reply check
from grounding_proxy.gate import Gate             # tool-call gate
from grounding_proxy.envelope import build        # evidence notes
blocks = Gate(messages, tools).check_calls(assistant_message["tool_calls"])
```

## Tool contracts

Effects are read from the tool's name (`get_/list_/search_…` = read, `delete/cancel/transfer/pay/refund…` = destructive, `send/email/post…` = external, everything else = write). Override per tool in the schema:

```json
{"type": "function", "function": {"name": "archive_note", "parameters": {},
  "x-grounding": {"effect": "destructive", "intent": "confirm", "params": {"note_id": "exact"}}}}
```

`effect`: read | write | destructive | external. `intent`: auto | explicit | confirm. `params`: exact | numeric | temporal | free.

## How well it works (offline replays)

| test | what it measures | result |
|---|---|---|
| tool-call scenarios: superseded amount, swapped accounts, wrong customer, changed after confirm, retry after a lost response | bad calls blocked / valid calls blocked | **50/50** / **0/40** |
| raw-model assistant sessions, 2,207 write calls (reminders, to-dos, notes; zh/en) | calls blocked | 45 (2%), nearly all real errors: deleting on "what's on my list?", re-adding the previous item instead of the new one, ids that do not exist |
| grounded-assistant sessions, 3,708 write calls | calls blocked | 16 (0.4%) |
| raw-model replies, two session sets | wrong replies that trigger a retry / correct replies that trigger one | 182/735 (25%) / 10/1,185 (0.8%) |
| enterprise ops/support sessions (another domain) | correct replies that trigger a retry | 10/506 (2%) |

The evidence notes need a live model to measure. In earlier experiments with the same design on these sessions, giving the model the evidence cut wrong answers on the ops/support set from 16 to 4 (of about 170), and a pre-execution gate cut wrong actions on the database scenarios from 75% to 0%.

**What it does not do.** The reply check catches about a quarter of wrong replies: the ones a record contradicts. Errors that need understanding (a wrong summary, a confident guess about the world) pass through. A false retry costs one extra model call, not a wrong answer. Some numbers above come from sessions the rules were adjusted on; the "changed after confirm" rule was added after seeing that category.

What we learned getting here: deleting "unsupported" sentences after the fact, by an NLI model or by rules, removed more correct text than wrong text in every test we ran. Grounding before the answer and gating actions before they run is what helped.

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
