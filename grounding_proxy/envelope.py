"""Request side: an evidence block added to the request before it goes upstream (the client never sees it).

It lists the conversation's receipts with stable ids and a named status (from the ledger when the proxy has one,
so receipts the client dropped from history come back), values the user corrected, the current time, which tools
were not called this turn, and, in enforce mode, asks the model to start its reply with one line declaring which
receipts back it. Long receipts are cut by JSON item or by line, never by prefix.
"""
import json
import re
import time
from datetime import datetime

from . import rules as R
from .ledger import Receipt, status_of
from .receipts import Session

MAX_RESULT = 800
MAX_RECEIPTS = 40

TXT = {
    "en": {"head": "[Grounding notes from the system, not from the user: the records of this conversation]",
           "now": "Current time", "noclock": "(not given: do not state the current time unless a tool returns it)",
           "corr": "Updates and corrections the user gave in this conversation (they override older tool results and the old values; mention the old value only as old)",
           "gave": "Values the user stated earlier in this conversation (the user's own word is their source: repeat them when asked and say the user gave them; do not say there is no record of them)",
           "rec": "Tool receipts with the turn they happened in (status, call, result; one line per call). Every earlier call is listed; calls of this turn are listed only if the messages above do not show them. These calls really happened; trust them over memory",
           "clocks": "Clock at each turn (given by the app, not tool calls: never count these as calls)",
           "this": "this turn", "none": "(none)", "turn": "turn {n}", "above": "result is in the messages above",
           "notsent": "(earlier tool messages were not sent with this request; earlier calls may have happened: do not deny or doubt earlier replies because of this)",
           "notcalled": "Tools NOT called in this turn",
           "status": "Status: OK = done/returned data (an OK action took effect: do not check it again); FAILED = did not succeed (a failed lookup can simply be retried); EMPTY = ran, found nothing; UNKNOWN = an action with no clear answer: it may or may not have taken effect (check before repeating it).",
           "rules": "Say you did or checked something only if a receipt shows it, and never claim more attempts or retries than there are receipt lines. If something is not here or in the conversation, say you don't know or offer to look it up. The clock lines give the time at each turn: an earlier reply that stated the time of its own turn was right, even though it differs from now. Mention a clock time only if the user asks. Earlier receipts are history: if the user asks about the current state, call the tool again.",
           "declare": "Start your final reply with one line that the user will not see: [[did: <tool names>]] for actions that succeeded (status OK) and that you report as done, "
                      "[[checked: <tool names>]] for lookups whose results you report, both in one line if needed (e.g. [[did: tool_a; checked: tool_b, tool_c]]), "
                      "or [[none]] if you report neither. Use the exact tool names from the receipts. Then write the reply, without mentioning this line."},
    "zh": {"head": "【对话依据：来自系统，不是用户说的。本次对话的记录】",
           "now": "当前时间", "noclock": "（未提供：除非工具返回了时间，不要说出现在几点）",
           "corr": "用户在本次对话里给出的更新和更正（以它们为准，覆盖较早的工具结果和旧值；提到旧值时要说明是旧的）",
           "gave": "用户在本次对话里早先说过的值（来源就是用户本人：被问到时照实复述，并说明是用户告诉的；不要说没有记录）",
           "rec": "工具回执（注明是第几轮；状态、调用、结果；每次调用一行）。之前各轮的调用都列出；本轮的调用只列上面消息里没显示的。这些调用真实发生过，以它们为准，不要凭记忆",
           "clocks": "每一轮当时的时钟（应用直接给出的，不是工具调用：说调用次数时绝不要算进去）",
           "this": "本轮", "none": "（无）", "turn": "第{n}轮", "above": "结果在上面的消息里",
           "notsent": "（这次请求没有附带之前的工具消息：之前可能调用过工具，不要因此否认或怀疑之前的回复）",
           "notcalled": "本轮没有调用的工具",
           "status": "状态：OK = 已完成/返回了数据（OK 的操作已经生效，不用再查一遍）；FAILED = 没有成功（查询失败可以直接重试）；EMPTY = 执行了但没找到；UNKNOWN = 操作没有明确结果，可能生效也可能没有（重复之前先查一下）。",
           "rules": "只有回执能证明，才能说自己做了或查了什么；说尝试或重试了几次，不能多于回执的行数。这里和对话里都没有的信息，就说不知道，或者主动提出去查。clock 行是每一轮当时的时间：之前的回复说的是它那一轮的时间就是对的，和现在不一样不代表说错了。除非用户问，不用提这些时间。之前的回执是历史：用户问现在的情况时，要重新调用工具。",
           "declare": "最终回复的第一行写一行用户看不到的声明：[[did: 工具名]] 列出成功了（状态 OK）、你说已经做成的操作，"
                      "[[checked: 工具名]] 列出你在回复里引用了结果的查询，需要时写在同一行（例如 [[did: tool_a; checked: tool_b, tool_c]]），"
                      "两样都没有就写 [[none]]。工具名照抄回执里的英文名。然后再写回复，正文里不要提这一行。"},
}


def lang_of_users(users):
    t = " ".join(users[-3:])[-400:]
    cjk = len(re.findall(r"[一-鿿]", t))
    return "zh" if cjk and cjk >= len(re.findall(r"[A-Za-z]{2,}", t)) else "en"


def _flat(s):
    return re.sub(r"\s+", " ", str(s or "")).strip()


def cut(content, n=MAX_RESULT):
    """structure-aware cut: whole JSON items or whole lines, with a count of what was left out"""
    s = str(content or "")
    if len(s) <= n:
        return _flat(s)
    try:
        j = json.loads(s)
    except Exception:
        j = None
    if isinstance(j, (list, dict)):
        items = list(j.items()) if isinstance(j, dict) else list(j)
        out, used = [], 2
        for it in items:
            t = json.dumps(dict([it]) if isinstance(j, dict) else it, ensure_ascii=False)
            if used + len(t) > n and out:
                break
            out.append(t)
            used += len(t) + 2
        more = len(items) - len(out)
        return ("{" if isinstance(j, dict) else "[") + ", ".join(x.strip("{}") if isinstance(j, dict) else x for x in out) + \
               ("}" if isinstance(j, dict) else "]") + (f" (+{more} more items)" if more else "")
    lines, out, used = s.splitlines(), [], 0
    for ln in lines:
        if used + len(ln) > n and out:
            break
        out.append(ln.strip())
        used += len(ln) + 1
    more = len(lines) - len(out)
    return _flat(" / ".join(out))[: n + 200] + (f" (+{more} more lines)" if more else "")


def _session_receipts(s):
    out = []
    for i, r in enumerate(s.records):
        out.append(Receipt(f"R{i + 1}", r.tool, r.args, r.content, status_of(r), r.kind, r.turn))
    cur = {out[i].rid for i, r in enumerate(s.records) if r.current}
    return out, cur


def build(messages, tools=None, cfg=None, receipts=None, current=None, declare=False, now=None, present=None):
    cfg = cfg or {}
    s = Session(messages, cfg)
    L = TXT[cfg.get("lang") or lang_of_users(s.users)]
    if receipts is None:
        receipts, current = _session_receipts(s)
        present = {r.rid for r in receipts}
    current = current or set()
    present = present or set()
    out = [L["head"]]
    clock = None
    for r in reversed(receipts):
        if r.kind == "time" and r.status == "OK":
            clock = _flat(r.content)[:80]
            break
    if not clock:
        m = re.search(r"(20\d\d[-年/]\d{1,2}[-月/]\d{1,2}日?[^\n]{0,30}?\d{1,2}[:：]\d{2})", "\n".join(s.system))
        clock = m.group(1) if m else None
    if not clock and cfg.get("clock") == "local":
        clock = time.strftime("%Y-%m-%d %H:%M %a") if now is None else now
    if clock:
        # weekday computed here, not left to the model (live run: a wrong weekday)
        try:
            dt = datetime.strptime(re.sub(r"[年月/]", "-", clock).replace("日", "").replace("：", ":")[:16], "%Y-%m-%d %H:%M")
            clock = clock + " " + dt.strftime("%a")
        except Exception:
            pass
    out.append(f"{L['now']}: {clock or L['noclock']}")
    corr = ["- " + _flat(u)[:160] for u in s.users if R.CORR.search(u)]
    if corr:
        out.append(L["corr"] + ":")
        out += corr[-6:]
    # values the user stated earlier (codes, numbers, ids): live runs showed models denying a code the user gave
    # ("no record of that code") because only tool results counted as records
    gave = ["- " + _flat(u)[:160] for u in s.users[:-1] if R.GIVE.search(u) and not R.CORR.search(u) and not R.ASK.search(u)]
    if gave:
        out.append(L["gave"] + ":")
        out += gave[-8:]
    # list only what the messages do not already show: a call shown twice reads as two calls
    # (live runs: "both attempts returned 503" after one call, "duplicate" after one create)
    # calls of this turn that the messages show are left out (shown twice they read as two calls); earlier calls the
    # messages show get one short line with their turn, so the model can tell when each happened and that it did
    shown = [r for r in receipts if r.kind == "time" or r.rid not in present or r.rid not in current]
    # the app's clock at each turn goes in its own list: shown as "[OK] clock(...)" lines among the calls, the model
    # counted them as calls ("7 calls: 3 lookups + 4 clock reads"; count bench, 2026-12-11)
    clocks = [r for r in shown if r.tool == "clock"]
    shown = [r for r in shown if r.tool != "clock"]
    if clocks:
        out.append(L["clocks"] + ":")
        for r in clocks[-MAX_RECEIPTS:]:
            tag = L["this"] if r.rid in current else (L["turn"].format(n=r.turn) if r.turn else "")
            out.append(f"- {tag}: {_flat(r.content)[:60]}" if tag else f"- {_flat(r.content)[:60]}")
    out.append(L["rec"] + ":")
    if shown:
        for r in shown[-MAX_RECEIPTS:]:
            args = json.dumps(r.args, ensure_ascii=False) if r.args else "{}"
            tag = f" ({L['this']})" if r.rid in current else (f" ({L['turn'].format(n=r.turn)})" if r.turn else "")
            if r.kind != "time" and r.rid in present:
                out.append(f"- [{r.status}]{tag} {r.tool}({_flat(args)[:80]}): {L['above']}")
            else:
                out.append(f"- [{r.status}]{tag} {r.tool}({_flat(args)[:160]}): {cut(r.content)}")
        out.append(L["status"])
    elif s.assistant_texts and not receipts:
        out.append(L["notsent"])
    else:
        out.append(L["none"])
    names = []
    for t in tools or []:
        fn = t.get("function") if isinstance(t, dict) and "function" in t else t
        if isinstance(fn, dict) and fn.get("name"):
            names.append(fn["name"])
    called = {r.tool for r in receipts if r.rid in current}
    if names:
        nc = [n for n in names if n not in called]
        out.append(f"{L['notcalled']}: {', '.join(nc) if nc else L['none']}")
    out.append(L["rules"])
    if declare:
        out.append(L["declare"])
    return "\n".join(out)


STATUS_LINE = {"OK": "[status: OK]", "FAILED": "[status: FAILED - this call did not succeed]", "EMPTY": "[status: EMPTY - ran, found nothing]",
               "UNKNOWN": "[status: UNKNOWN - no clear result; it may or may not have taken effect]"}


def apply(body, cfg=None, where="user", receipts=None, current=None, declare=False, present=None):
    """a copy of the request with the evidence block added and every tool message prefixed with its named status.
    where="user": appended to the last user message (keeps the system prefix stable for prompt caches and works with
    chat templates that allow one leading system message); where="system": appended to the first system message."""
    msgs = [dict(m) for m in (body.get("messages") or [])]
    if not msgs:
        return body
    env = build(msgs, body.get("tools"), cfg, receipts, current, declare, present=present)
    s = Session(msgs, cfg or {})
    recs = iter(s.records)
    for m in msgs:
        if m.get("role") in ("tool", "function"):
            r = next(recs, None)
            if r is not None and isinstance(m.get("content"), str):
                m["content"] = STATUS_LINE[status_of(r)] + "\n" + m["content"]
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
