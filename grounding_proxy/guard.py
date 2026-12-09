"""One request round: envelope in, tool-call gate and narrow reply check out, at most one retry.

Only deterministic contradictions trigger a retry: a done-claim with no successful write this turn or with a failed
one, a lookup claim with no call, a clock claim with no source or a wrong one, and gated tool calls. The retry shows
the model what the receipts say and lets it fix the reply itself (call the tool, or say it plainly). Everything else
the checker finds is only logged.
"""
import json
import re

from . import envelope
from .checker import check
from .gate import Gate

RETRY_RULES = {"did_no_record", "did_failed", "lookup_no_call", "now_no_source", "now_mismatch", "promise_no_record"}

NOTE = {
    "en": {"reply": "[Grounding check] Your last reply does not match this conversation's tool records:\n{items}\n"
                    "Rewrite the reply. Either make the needed tool call now, or say plainly what was and was not done. "
                    "If you only meant you noted it in this conversation, say exactly that.",
           "call": "[Grounding check] These tool calls were not executed:\n{items}\n"
                   "Fix them using values from the conversation, or ask the user instead.",
           "ask": "Before I do that, can you confirm? ({reason})"},
    "zh": {"reply": "【依据检查】你上一条回复和本次对话的工具记录对不上：\n{items}\n"
                    "请重写回复：要么现在就调用需要的工具，要么如实说明做了什么、没做什么。如果你只是想说在对话里记下了，就照实这么说。",
           "call": "【依据检查】下面这些工具调用没有执行：\n{items}\n请改用对话里出现过的值，或者先问用户。",
           "ask": "做之前想先跟你确认一下：{reason}"},
}

WHY = {
    "did_no_record": {"en": "it says something was done, but no tool call succeeded in this turn", "zh": "说已经做了，但本轮没有成功的工具调用"},
    "did_failed": {"en": "it says something was done, but the tool call failed", "zh": "说已经做了，但工具调用失败了"},
    "lookup_no_call": {"en": "it says something was checked, but no tool was called in this turn", "zh": "说查过了，但本轮没有调用工具"},
    "now_no_source": {"en": "it states the current time, but no clock was given", "zh": "说了现在的时间，但没有时间来源"},
    "now_mismatch": {"en": "the time it states differs from the clock", "zh": "说的时间和时钟对不上"},
    "promise_no_record": {"en": "it promises to check, but the turn ends without a call", "zh": "说要去查，但本轮结束时并没有调用"},
}


def lang_of(messages):
    t = " ".join(str(m.get("content") or "") for m in messages if m.get("role") == "user")[-400:]
    return "zh" if len(re.findall(r"[一-鿿]", t)) > len(t) * 0.15 else "en"


def review(body, msg, cfg=None):
    """msg: the assistant message from upstream. returns (findings dict, retry note or None)"""
    cfg = cfg or {}
    messages = body.get("messages") or []
    lang = lang_of(messages)
    tools = body.get("tools")
    f = {"blocked_calls": [], "retry_rules": [], "logged": []}
    if msg.get("tool_calls"):
        blocks = Gate(messages, tools, cfg).check_calls(msg["tool_calls"])
        f["blocked_calls"] = [b.to_dict() for b in blocks]
        if blocks:
            items = "\n".join(f"- {b.tool}: {b.reason}" for b in blocks)
            return f, NOTE[lang]["call"].format(items=items)
        return f, None
    text = msg.get("content") or ""
    if not text.strip():
        return f, None
    rep = check(messages, text, cfg, tools)
    hits = [i for i in rep.items if i.action == "drop" and i.rule in RETRY_RULES] + \
           [type("X", (), x)() for x in rep.reply_level if x.get("rule") in RETRY_RULES]
    f["retry_rules"] = [{"rule": h.rule, "text": getattr(h, "text", "").strip()} for h in hits]
    f["logged"] = [{"rule": i.rule, "text": i.text.strip()} for i in rep.items if i.action == "drop" and i.rule not in RETRY_RULES] + rep.logged
    if not hits:
        return f, None
    seen, items = set(), []
    for h in hits:
        if h.rule in seen:
            continue
        seen.add(h.rule)
        quote = getattr(h, "text", "").strip()
        items.append(f"- {WHY[h.rule][lang]}" + (f": \"{quote[:120]}\"" if quote else ""))
    return f, NOTE[lang]["reply"].format(items="\n".join(items))


def ask_instead(body, findings):
    lang = lang_of(body.get("messages") or [])
    reason = "; ".join(b["reason"] for b in findings.get("blocked_calls") or [])[:200]
    return NOTE[lang]["ask"].format(reason=reason)


def retry_body(body, msg, note):
    msgs = list(body.get("messages") or [])
    draft = {"role": "assistant", "content": msg.get("content") or ""}
    if msg.get("tool_calls"):
        draft["content"] = (msg.get("content") or "") + "\n" + "\n".join(
            f"[proposed call] {tc['function']['name']}({tc['function'].get('arguments')})" for tc in msg["tool_calls"])
    msgs += [draft, {"role": "user", "content": note}]
    return dict(body, messages=msgs, stream=False)


def with_envelope(body, cfg, where):
    try:
        return envelope.apply(body, cfg, where)
    except Exception:
        return body
