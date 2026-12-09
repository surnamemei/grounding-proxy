"""Request side: a compact evidence block added to the request before it goes upstream.

It restates what the conversation already proves: the current time, values the user corrected, tool results from
earlier turns, tool results in this turn, and which tools were NOT called this turn. Models answer from it instead of
from memory. The client never sees it.
"""
import json
import re
import time

from . import rules as R
from .receipts import Session

MAX_RESULT = 300
MAX_PRIOR = 12

TXT = {
    "en": {"head": "[Grounding notes: the facts this conversation has established so far]",
           "now": "Current time", "noclock": "(not given: do not state the current time unless a tool returns it)",
           "corr": "Values the user corrected (do not use the old ones)",
           "prior": "Tool results from earlier turns", "this": "Tool calls in this turn", "none": "(none)",
           "notcalled": "Tools NOT called in this turn",
           "rules": "Only say you did, changed or checked something if a call above shows it. A failed call did not happen. "
                    "If something is not shown here or in the conversation, say you don't know or offer to look it up."},
    "zh": {"head": "【对话依据：本次对话已经确认的事实】",
           "now": "当前时间", "noclock": "（未提供：除非工具返回了时间，不要说出现在几点）",
           "corr": "用户更正过的值（不要再用旧值）",
           "prior": "之前几轮的工具结果", "this": "本轮的工具调用", "none": "（无）",
           "notcalled": "本轮没有调用的工具",
           "rules": "只有上面的调用能证明，才能说自己做了、改了或查了什么；失败的调用等于没做。"
                    "这里和对话里都没有的信息，就说不知道，或者主动提出去查。"},
}


def _lang(sess):
    t = " ".join(sess.users[-3:])
    return "zh" if len(re.findall(r"[一-鿿]", t)) > len(t) * 0.15 else "en"


def _short(s, n=MAX_RESULT):
    s = re.sub(r"\s+", " ", str(s or "")).strip()
    return s if len(s) <= n else s[: n - 1] + "…"


def _line(r):
    args = json.dumps(r.args, ensure_ascii=False) if r.args else "{}"
    return f"- {r.tool}({_short(args, 120)}) -> {r.outcome}: {_short(r.content)}"


def build(messages, tools=None, cfg=None, now=None):
    cfg = cfg or {}
    s = Session(messages, cfg)
    L = TXT[cfg.get("lang") or _lang(s)]
    out = [L["head"]]
    clock = None
    for r in reversed(s.records):
        if r.kind == "time" and r.ok:
            clock = _short(r.content, 80)
            break
    if not clock:
        m = re.search(r"(20\d\d[-年/]\d{1,2}[-月/]\d{1,2}日?[^\n]{0,30}?\d{1,2}[:：]\d{2})", "\n".join(s.system))
        clock = m.group(1) if m else None
    if not clock and cfg.get("clock") == "local":
        clock = time.strftime("%Y-%m-%d %H:%M %a") if now is None else now
    out.append(f"{L['now']}: {clock or L['noclock']}")
    corr = []
    for u in s.users:
        if R.CORR.search(u):
            corr.append("- " + _short(u, 160))
    if corr:
        out.append(L["corr"] + ":")
        out += corr[-6:]
    prior = [r for r in s.records if not r.current]
    out.append(L["prior"] + ":")
    out += [_line(r) for r in prior[-MAX_PRIOR:]] or [L["none"]]
    out.append(L["this"] + ":")
    out += [_line(r) for r in s.current] or [L["none"]]
    names = []
    for t in tools or []:
        fn = t.get("function") if isinstance(t, dict) and "function" in t else t
        if isinstance(fn, dict) and fn.get("name"):
            names.append(fn["name"])
    called = {r.tool for r in s.current}
    nc = [n for n in names if n not in called]
    if names:
        out.append(f"{L['notcalled']}: {', '.join(nc) if nc else L['none']}")
    out.append(L["rules"])
    return "\n".join(out)


def apply(body, cfg=None, where="user"):
    """returns a copy of the request body with the envelope added.
    where="user": appended to the last user message (keeps the system prefix stable for prompt caches and works with
    chat templates that allow only one leading system message); where="system": appended to the first system message."""
    msgs = [dict(m) for m in (body.get("messages") or [])]
    if not msgs:
        return body
    env = build(msgs, body.get("tools"), cfg)
    idx = None
    if where == "system":
        idx = next((i for i, m in enumerate(msgs) if m.get("role") in ("system", "developer")), None)
        if idx is None:
            msgs.insert(0, {"role": "system", "content": ""})
            idx = 0
    else:
        idx = max((i for i, m in enumerate(msgs) if m.get("role") == "user"), default=None)
        if idx is None:
            return body
    c = msgs[idx].get("content")
    if isinstance(c, list):
        msgs[idx]["content"] = c + [{"type": "text", "text": "\n\n" + env}]
    else:
        msgs[idx]["content"] = ((c or "") + "\n\n" + env).lstrip()
    return dict(body, messages=msgs)
