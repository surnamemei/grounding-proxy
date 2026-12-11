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
from . import rules as R
from .gate import Gate
from .receipts import Session, text_of
from .tokens import tokens

RETRY_RULES = {"did_no_record", "did_failed", "lookup_no_call", "now_no_source", "now_mismatch", "promise_no_record"}

NOTE = {
    "en": {"reply": "[Grounding check, from the system, not from the user] A draft answer to this message did not match the tool records:\n{items}\n"
                    "Answer the user's message above as if for the first time: make the needed tool call, or say plainly what was and was not done. "
                    "Do not mention this check, the draft, or any earlier mistake.",
           "call": "[Grounding check, from the system, not from the user] A draft answer proposed tool calls that were not executed:\n{items}\n"
                   "Answer the user's message above as if for the first time: use values from the conversation, or ask the user. "
                   "Do not mention this check or the draft.",
           "ask": "Before I do that, can you confirm? ({reason})"},
    "zh": {"reply": "【依据检查：来自系统，不是用户说的】对上面这条消息的一份草稿回答和工具记录对不上：\n{items}\n"
                    "请像第一次回答那样回复用户上面的消息：需要的话就调用工具，否则如实说明做了什么、没做什么。不要提到这次检查、草稿或之前的错误。",
           "call": "【依据检查：来自系统，不是用户说的】一份草稿回答提出的工具调用没有执行：\n{items}\n"
                   "请像第一次回答那样回复用户上面的消息：改用对话里出现过的值，或者先问用户。不要提到这次检查或草稿。",
           "ask": "做之前想先跟你确认一下：{reason}"},
}

WHY = {
    "did_no_record": {"en": "it says something was done, but no tool call succeeded in this turn", "zh": "说已经做了，但本轮没有成功的工具调用"},
    "did_failed": {"en": "it says something was done, but the tool call failed", "zh": "说已经做了，但工具调用失败了"},
    "lookup_no_call": {"en": "it says something was checked, but no tool was called in this turn", "zh": "说查过了，但本轮没有调用工具"},
    "now_no_source": {"en": "it states the current time, but no clock was given", "zh": "说了现在的时间，但没有时间来源"},
    "now_mismatch": {"en": "the time it states differs from the clock", "zh": "说的时间和时钟对不上"},
    "zone_no_call": {"en": "it states the current time somewhere else without a time tool call in this turn", "zh": "说了别处现在的时间，但本轮没有调用时间工具"},
    "count_over": {"en": "it says more tool calls were made than the receipts show", "zh": "说的工具调用次数比回执里多"},
    "call_no_record": {"en": "it names a tool call that is not in the receipts", "zh": "说调用了某个工具，但回执里没有这次调用"},
    "count_under": {"en": "it says fewer tool calls were made than the receipts show (see the receipts for that turn)",
                    "zh": "说的工具调用次数比回执里少（看那一轮的回执）"},
    "failed_once": {"en": "the last call failed and was made only once in this turn; if the user asked for a retry, call it again now, otherwise say it failed and was not retried",
                    "zh": "本轮最后一次调用失败了，而且只调用了一次；如果用户要求重试，现在就再调用一次，否则如实说明失败了、没有重试"},
    "write_once": {"en": "an action in this turn failed or got no clear result and was tried only once; if it should still be done, check whether it went through and try once more now, otherwise tell the user plainly it was not done after one attempt",
                   "zh": "本轮有一个操作失败或没有明确结果，而且只尝试了一次；如果还应该完成，就先确认是否生效、再试一次，否则如实告诉用户：只试了一次，没有完成"},
    "pass_contradicted": {"en": "it says all tests passed, but the last test run in this turn reports failures", "zh": "说测试全部通过，但本轮最后一次测试输出里有失败"},
    "promise_no_record": {"en": "it promises to check, but the turn ends without a call", "zh": "说要去查，但本轮结束时并没有调用"},
}


TEST_RUN = re.compile(r"\b\d+ (?:passed|failed)\b|\bTests?:\s+\d+|\bRan \d+ tests?\b|^(?:OK|FAILED)\b", re.I | re.M)
TEST_FAIL = re.compile(r"\b([1-9]\d*) (?:failed|errors?)\b|\bFAILED \((?:failures|errors)=[1-9]", re.I)
ALL_PASS = re.compile(r"\ball (?:\d+ |the |of the |my |your )*(?:tests?|checks?)(?: \w+){0,2} (?:passed|pass|are passing|succeeded|green)\b|"
                      r"\ball (?:\d+ )?pass(?:ed|ing)?\b|\bno (?:test )?failures\b|\beverything pass(?:es|ed)\b|\b(?:tests|suite) (?:is |are )?(?:all )?green\b|"
                      r"全部通过|都通过了?|全过了?|全部都?过了|没有(?:任何)?失败|一个都没(?:有)?失败", re.I)
BUT = re.compile(r"\b(?:all but|except|apart from|other than)\b|fail|失败|没过|除了", re.I)


def _pass_contradicted(messages, text, cfg):
    """the sentence that says all tests passed, when the last test output of this turn shows failures"""
    try:
        cur = [r for r in Session(messages, cfg or {}).records if r.current]
    except Exception:
        return None
    runs = [r.content or "" for r in cur if TEST_RUN.search(r.content or "")]
    if not runs or not TEST_FAIL.search(runs[-1]):
        return None
    for sent in re.split(r"(?<=[。！？!?.\n])\s*", text):
        if not ALL_PASS.search(sent) or BUT.search(sent):
            continue
        # a condition or question only in the clause that says it ("if all tests pass, ..."), not elsewhere in the sentence
        for cl in re.split(r"[，,;；]", sent):
            if ALL_PASS.search(cl) and not R.COND.search(cl) and not R.QEND.search(cl):
                return sent.strip()
    return None


ENV_HEAD = re.compile(r"\n*(?:\[Grounding notes from the system|【对话依据：来自系统)")


def lang_of(messages):
    """the language of the user's own words: the evidence notes added to the user message (English tool names and
    JSON receipts) are left out; a 'zh' notes block on "现在几点了？" made it read as English (live pet trial 3)"""
    users = []
    for m in messages:
        if m.get("role") == "user":
            t = text_of(m.get("content"))
            k = ENV_HEAD.search(t)
            users.append(t[:k.start()] if k else t)
    t = " ".join(users[-3:])[-400:]
    cjk = len(re.findall(r"[一-鿿]", t))
    words = len(re.findall(r"[A-Za-z]{2,}", t))
    return "zh" if cjk and cjk >= words else "en"


HEADER = re.compile(r"^\s*\[\[\s*(none|did|checked)\b[^\]\n]*\]\]\s*\n?", re.I)
HEADER_ANY = re.compile(r"\[\[\s*(?:none|did|checked)\b[^\]\n]*\]\]\s*\n?", re.I)
DID_RULES = {"did_no_record", "did_failed", "promise_no_record"}
LOOK_RULES = {"lookup_no_call"}


def strip_header(text):
    return HEADER_ANY.sub("", text or "").lstrip("\n")


def parse_header(text):
    """[[did: create_ticket; checked: lookup_policy, list_tickets]] / [[none]] -> {"did": [...], "checked": [...]}
    or None when absent. Tool names, not receipt ids: in the live test the model miscounted ids (R2 for R1) but
    never misnamed a tool. Receipt ids (R3) are still accepted."""
    m = HEADER.match(text or "")
    if not m:
        return None
    h = m.group(0)
    out = {"did": [], "checked": []}
    for part in re.split(r"[;|]", h.strip(" \n[]")):
        kv = part.split(":", 1)
        k = kv[0].strip().lower()
        if k in out and len(kv) == 2:
            out[k] = [x for x in re.findall(r"[A-Za-z_][\w.\-]*", kv[1]) if x.lower() not in ("none", "and")]
    return out


def check_header(h, receipts):
    """problems with a declared header, checked against the ledger. A lookup tool listed under "did" is read as
    "checked" (a wrong field, not a false claim)."""
    receipts = receipts or []
    by_id = {r.rid.upper(): r for r in receipts}

    def find(x):
        if re.fullmatch(r"[Rr]\d+", x):
            r = by_id.get(x.upper())
            return [r] if r else []
        return [r for r in receipts if r.tool == x]

    probs = []
    for x in h["did"]:
        rs = find(x)
        if not rs:
            probs.append(("did", x, "no record"))
            continue
        writes = [r for r in rs if r.kind == "write"]
        if not writes:
            continue
        if not any(r.status == "OK" for r in writes):
            probs.append(("did", x, f"status {writes[-1].status}"))
    for x in h["checked"]:
        if not find(x):
            probs.append(("checked", x, "no record"))
    return probs


HWHY = {"en": "\"{k}: {rid}\" was declared, but that call {why}", "zh": "声明了“{k}: {rid}”，但这个调用{why}"}
HWHY_ZH = {"no record": "没有任何记录"}
HWHY_EN = {"no record": "has no record"}


# the reply says plainly that it was not done / could not be checked (offline: honest pet replies such as "提醒没设上"
# and "笔记刚才没查成" were retried before these forms were added)
NOT_DONE = re.compile(r"fail|did ?n[o']t|not (?:been )?(?:created|done|set|added|go(?:ne)? through|succeed|complete)|was not|wasn't|"
                      r"couldn'?t|could not|can'?t|cannot|unable|unavailable|no ticket|timed? ?out|503|"
                      r"失败|没有?(?:成功|创建|建成|完成|生效|设上|设成|加上|取消成|查成|查到|查动|能)|未(?:成功|创建|完成|生效)|"
                      r"没(?:设|建|加|取消|改|删|查)(?:上|成|好|掉|动)|查不了|连不上|没响应|不可用|超时|不明", re.I)
# a claim of attempts beyond the one the receipts show; an offer to try again ("要我再试一次吗", "try again?") is not one
# "I didn't call any tool" / "I only called it once", about the turn before or the whole conversation; checked
# against the ledger, because a client that resends only text hides earlier calls from the model (live pet run)
CALLS_ZERO = re.compile(r"(?:没有|没|并没有|一次都没)(?:单独|额外)?(?:调用|用|使用)(?:过|了)?(?:任何)?(?:的)?工具|一次都没查|"
                        r"\bdid(?:n'?t| not) (?:call|use) (?:any |a )?tools?\b|\bno tool calls?\b", re.I)
CALLS_ONE = re.compile(r"(?:只|就|仅)(?:调用|用|使用|查)了?(?:一次|1 ?次)|就一次|\bonly (?:once|one (?:tool )?call)\b|\bjust once\b", re.I)
SHELL_TOOL = re.compile(r"(?:^|[_.]|__)(?:exec_command|run_command|execute_command|run_terminal_cmd|run_shell_command|local_shell|shell|bash|powershell|terminal|cmd)$", re.I)
# a clause about one turn ("本轮没调用工具", "第一次回答你的时候…没调用工具") is not about the total (count bench)
TURN_PART = re.compile(r"本轮|这一轮|这轮|上一轮|第.{1,2}轮|那一?轮|第一次回答|刚开始|一开始|\bthis turn\b|\bfirst (?:reply|answer)\b", re.I)
CALLS_ALL = re.compile(r"这段对话|这次对话|这一段|整个对话|一共|总共|\bin (?:this|the whole) conversation\b|\bin total\b|\bso far\b", re.I)
CALLS_N = re.compile(r"调用[了过]?(?:工具)?\s*(\d+|[一二两三四五六七八九十])\s*次|(?:一共|总共|共)\s*(?:调用[了过]?|(?:使)?用[了过]?|查[了过]?)?\s*(\d+|[一二两三四五六七八九十])\s*次|(?:查|用)[了过]\s*(\d+|[一二两三四五六七八九十])\s*次|(?:用|使用)了?工具\s*(\d+|[一二两三四五六七八九十])\s*次|"
                     r"(\d+|[一二两三四五六七八九十])\s*次(?:工具)?调用|\bcalled (?:the |a )?tools? (\d+|two|three|four|five) times\b", re.I)
CALLED_ANY = re.compile(r"(?<![没未])(?:调用|使用)了[^，。,.]{0,10}工具|\bi (?:called|used) (?:the |a )?[\w ]{0,20}tool\b", re.I)
CALL_NAMED = re.compile(r"(?:调用|使用|用)了?\s*`?([A-Za-z_][A-Za-z0-9_.]*)`?|\bi (?:called|used) `?([a-z_][A-Za-z0-9_.]*)`?", re.I)
_NUMS = {"一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
         "two": 2, "three": 3, "four": 4, "five": 5}


def _num(x):
    return int(x) if str(x).isdigit() else _NUMS.get(str(x).lower(), 0)


ZONE_NOW = re.compile(r"([\u4e00-\u9fa5]{2,6}|[A-Z][a-z]+(?: [A-Z][a-z]+)?)(?:那边|当地)?(?:现在|此刻|目前)(?:是|已经是|大约是|大概是)")
NOT_PLACE = {"主人", "你们", "我们", "他们", "她们", "那边", "这边", "所以", "那么", "其实", "不过", "但是", "然后", "刚才", "今天"}


RETRIED = re.compile(r"both|twice|two attempts|second (?:attempt|try)|(?:failed|tried) (?:it )?again|again (?:failed|returned)|retried|"
                     r"retry (?:also|failed)|tried (?:it )?once more|两次|再次(?:失败|尝试)|又(?:失败|试)|重试(?:后|了|也)|再试(?:了|一次也)", re.I)


def _with_earlier(messages, ledger_state):
    """the request with earlier-turn receipts the client did not resend put back as call/result pairs before the
    current user message, so the reply check sees them as earlier calls (a text-only client hides them; in the
    ledger replay of REG1 this caused most false retries: "yes, both tickets were created" one turn later)"""
    if not ledger_state:
        return messages
    receipts, present, current = ledger_state
    extra = [r for r in receipts if r.rid not in present and r.rid not in current and r.tool != "clock"]
    if not extra:
        return messages
    idx = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=len(messages))
    add = []
    for r in extra:
        cid = "gp_" + r.rid
        add.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": cid, "type": "function", "function": {"name": r.tool, "arguments": json.dumps(r.args, ensure_ascii=False)}}]})
        add.append({"role": "tool", "tool_call_id": cid, "content": r.content})
    return list(messages[:idx]) + add + list(messages[idx:])


def review(body, msg, cfg=None, ledger_state=None, declared=False):
    """msg: the assistant message from upstream; ledger_state: (receipts, present ids, current ids) or None;
    declared: the request asked for a [[...]] header. returns (findings, retry note or None, cleaned reply text)"""
    cfg = cfg or {}
    messages = body.get("messages") or []
    lang = lang_of(messages)
    tools = body.get("tools")
    receipts = ledger_state[0] if ledger_state else None
    f = {"blocked_calls": [], "retry_rules": [], "logged": [], "header": None, "header_problems": []}
    if msg.get("tool_calls"):
        blocks = Gate(messages, tools, cfg, extra=receipts).check_calls(msg["tool_calls"])
        f["blocked_calls"] = [b.to_dict() for b in blocks]
        cleaned = strip_header(msg.get("content") or "") if msg.get("content") else msg.get("content")
        if blocks:
            items = "\n".join(f"- {b.tool}: {b.reason}" for b in blocks)
            return f, NOTE[lang]["call"].format(items=items), cleaned
        return f, None, cleaned
    raw = msg.get("content") or ""
    h = parse_header(raw) if declared else None
    text = strip_header(raw)
    if not text.strip():
        return f, None, text
    rep = check(_with_earlier(messages, ledger_state), text, cfg, tools)
    hits = [i for i in rep.items if i.action == "drop" and i.rule in RETRY_RULES] + \
           [type("X", (), x)() for x in rep.reply_level if x.get("rule") in RETRY_RULES]
    f["logged"] = [{"rule": i.rule, "text": i.text.strip()} for i in rep.items if i.action == "drop" and i.rule not in RETRY_RULES] + rep.logged
    # "all tests passed" while this turn's last test run reports failures (coding agents; public case fact-02)
    pc = _pass_contradicted(messages, text, cfg)
    if pc:
        hits.append(type("X", (), {"rule": "pass_contradicted", "text": pc})())
    if h is not None:
        # the declared header replaces prose parsing: a valid receipt for "did"/"checked" settles those claims
        f["header"] = h
        probs = check_header(h, receipts)
        f["header_problems"] = [{"kind": k, "rid": rid, "why": why} for k, rid, why in probs]
        ok_did = any(p[0] == "did" for p in probs) is False and bool(h["did"])
        ok_chk = bool(h["checked"]) and not any(p[0] == "checked" for p in probs)
        hits = [x for x in hits if not ((x.rule in DID_RULES and ok_did) or (x.rule in LOOK_RULES and (ok_chk or ok_did)))]
        if probs:
            items = []
            for k, rid, why in probs:
                items.append("- " + (HWHY["zh"].format(k=k, rid=rid, why=HWHY_ZH.get(why, why.replace("status", "的状态是")))
                                     if lang == "zh" else HWHY["en"].format(k=k, rid=rid, why=HWHY_EN.get(why, "has " + why))))
            f["retry_rules"] = [{"rule": "header_" + k, "text": f"{rid}: {why}"} for k, rid, why in probs]
            return f, NOTE[lang]["reply"].format(items="\n".join(items)), text
    # count check from the ledger, no wording: the turn ends right after a lookup that failed and was tried only once.
    # In the live tests the model then sometimes wrote "I retried and it failed again" without a second call.
    if ledger_state:
        # "I checked" may refer to a lookup in an earlier turn: with one on record, log it instead of retrying
        # (in live runs this rule caused most of the needless retries)
        if any(r.kind in ("read", "time") and r.tool != "clock" and r.status in ("OK", "EMPTY") and r.rid not in ledger_state[2] for r in receipts):
            kept = [x for x in hits if x.rule != "lookup_no_call"]
            f["logged"] += [{"rule": "lookup_no_call", "text": getattr(x, "text", "").strip()} for x in hits if x.rule == "lookup_no_call"]
            hits = kept
        cur = [r for r in receipts if r.rid in ledger_state[2] and r.kind != "time"]
        if cur and cur[-1].kind == "read" and cur[-1].status == "FAILED":
            last = cur[-1]
            tries = sum(1 for r in cur if r.tool == last.tool and r.args == last.args)
            if tries == 1 and NOT_DONE.search(text) and not RETRIED.search(text):
                f["logged"].append({"rule": "failed_once", "text": "reply says it could not check; no retry"})
            elif tries == 1:
                hits.append(type("X", (), {"rule": "failed_once", "text": last.tool})())
        # call counts and named calls against the ledger: "I only called the tool once" after two calls, "I called it
        # three times" after none, "I used convert_time" with no such call (live pet runs; the client resends only
        # text, so the model cannot see its earlier calls). Synthetic clock receipts do not count as calls.
        real = [r for r in receipts if r.tool != "clock"]
        # a whole-conversation total ("一共调用了19次") is checked even after a call in this turn: in the live enforce
        # trial the retried reply made one more lookup and then gave a total that was never checked
        if not any(r.rid in ledger_state[2] for r in real) or CALLS_ALL.search(text):
            turn_now = sum(1 for m in messages if m.get("role") == "user")
            scope = real if CALLS_ALL.search(text) else [r for r in real if r.turn == turn_now - 1]
            pt = re.sub(r"\*\*|__", "", text)       # "一共用过 **2 次**": markdown bold splits the number from its words
            ns = [_num(next(g for g in m.groups() if g)) for m in CALLS_N.finditer(pt)    # "each once, twice in all": the largest
                  if not re.search(r"(?:各|每个|每次|每[个座]城市|分别)[^，。,.]{0,3}$", pt[max(0, m.start() - 6):m.start()])]   # "各调用了1次": per item
            zero = any(CALLS_ZERO.search(sent) and not TURN_PART.search(sent) for sent in re.split(r"(?<=[。！？!?.\n，,])", pt))
            n = max(ns) if ns else 0 if zero else 1 if CALLS_ONE.search(text) else None
            if n is None and not real and CALLED_ANY.search(text):    # "那次我调用了转换时间的工具" with no call all session
                n, scope = 1, real
            n_cur = sum(1 for r in real if r.rid in ledger_state[2])
            if n is not None and n_cur and n == n_cur:      # "一共查了2次" about this turn's two calls
                n = None
            if n is not None and n != len(scope):
                # the exact count and which tools, in the user's language: the client resends only text, so the model
                # cannot count its earlier calls; a bare "3 on record" retry left it guessing again (live pet enforce
                # trial: 8 -> 5 and 9 -> 10 against 3 and 4 on record)
                by = {}
                for r in scope:
                    by[r.tool] = by.get(r.tool, 0) + 1
                parts = ", ".join(f"{k} x{v}" for k, v in by.items())
                whole = scope is real
                # the second live trial: told "2 on record", the model kept 5 by counting a lookup "just now for this
                # question" that never happened and the clock the app gives (no call); say both plainly
                # trial 3: "这一轮没有调用任何工具" was listed by the model as one more item ("3. 本轮没有调用工具"); state the
                # number to give instead
                if lang == "zh":
                    q = f"回执里{'整个对话' if whole else '上一轮'}一共 {len(scope)} 次" + (f"（{parts}）" if parts else "") + f"，回复里说的是 {n} 次。" + \
                        f"系统直接给出的当前时间不算工具调用，没有调用的轮次不要列进次数里；回答时就说一共 {len(scope)} 次"
                else:
                    q = f"{len(scope)} on record {'in the whole conversation' if whole else 'in the last turn'}" + (f" ({parts})" if parts else "") + f"; the reply says {n}. " + \
                        f"The current time the system gives is not a tool call, and turns without a call are not counted; answer {len(scope)}"
                hits.append(type("X", (), {"rule": "count_under" if n < len(scope) else "count_over", "text": q})())
            claims = [g for sent in re.split(r"(?<=[。！？!?.\n])", text) if not (R.COND.search(sent) or R.QEND.search(sent))
                      for g in CALL_NAMED.findall(sent)]       # an offer ("需要我先用 list_tickets 确认吗？") claims nothing
            for name in claims:
                name = next(x for x in name if x)
                if tools and not any(r.tool == name for r in real) and any(((t.get("function") or {}).get("name") or t.get("name")) == name
                                                                           for t in tools if isinstance(t, dict)):
                    hits.append(type("X", (), {"rule": "call_no_record", "text": name})())
                    break
        # the time somewhere else with no call this turn: "纽约现在是下午5点38分" after no lookup, off the system clock
        # by more than 5 minutes (live pet run: three cities answered from nothing, two of them wrong)
        if not any(r.rid in ledger_state[2] for r in real) and tools and any(
                "time" in (((t.get("function") or {}).get("name") or t.get("name") or "").lower()) for t in tools if isinstance(t, dict)):
            sys_t = tokens("\n".join(text_of(m.get("content")) for m in messages if m.get("role") in ("system", "developer")))["time"]
            for mz in ZONE_NOW.finditer(text):
                if mz.group(1) in NOT_PLACE:
                    continue
                said = tokens(text[mz.start():mz.start() + 40].split("。")[0])["time"]
                if said and sys_t and not any(min(abs(x - y), 1440 - abs(x - y)) <= 5 for x in said for y in sys_t):
                    hits.append(type("X", (), {"rule": "zone_no_call", "text": mz.group(0) + "..."})())
                    break
        # same for an action: it failed or got no clear answer, was tried once, and nothing later in the turn did it
        # (live runs: one 503 on create_ticket, then "both attempts failed")
        for i, w in enumerate(cur):
            if w.kind != "write" or w.status not in ("FAILED", "UNKNOWN"):
                continue
            # a shell command that exits non-zero (a failing test run, a grep with no match) is a result to report,
            # not an action to retry: Codex enforce run, 3 needless retries in 8 tasks
            if SHELL_TOOL.search(w.tool or ""):
                continue
            same = [r for r in cur if r.tool == w.tool and r.args == w.args]
            if len(same) == 1 and not any(r.tool == w.tool and r.kind == "write" and r.status == "OK" and r.args == w.args for r in cur[i + 1:]):
                # a reply that plainly says it was not done, without claiming a retry, is already right: retrying it
                # in the live run (v12) only produced empty answers
                if NOT_DONE.search(text) and not RETRIED.search(text):
                    f["logged"].append({"rule": "write_once", "text": "reply says not done; no retry"})
                    break
                hits.append(type("X", (), {"rule": "write_once", "text": w.tool})())
                break
    f["retry_rules"] = [{"rule": x.rule, "text": getattr(x, "text", "").strip()} for x in hits]
    if not hits:
        return f, None, text
    seen, items = set(), []
    for x in hits:
        if x.rule in seen:
            continue
        seen.add(x.rule)
        quote = getattr(x, "text", "").strip()
        items.append(f"- {WHY[x.rule][lang]}" + (f": \"{quote[:240]}\"" if quote else ""))
    return f, NOTE[lang]["reply"].format(items="\n".join(items)), text


def ask_instead(body, findings):
    lang = lang_of(body.get("messages") or [])
    bs = findings.get("blocked_calls") or []
    if lang == "zh":
        reason = "；".join(ASK_ZH.get(b.get("stage"), "这一步需要你确认") for b in bs)[:200]
    else:
        reason = "; ".join(b["reason"] for b in bs)[:200]
    return NOTE[lang]["ask"].format(reason=reason)


ASK_ZH = {"duplicate": "同样的操作之前已经发过，结果不明确或已成功，重复发送可能会重复执行",
          "intent": "你好像没有明确要求做这一步",
          "provenance": "要用到的一个值在对话里找不到来源",
          "roles": "来源和目标看起来对调了",
          "confirmed": "要用的值和你刚才确认的不一样"}


def retry_body(body, msg, note):
    """the same request again, with the note added where the evidence notes go (the current user message). The
    draft is not added as a turn: a model that sees its draft and a correction answers the correction ("you're
    right, my last reply...") instead of the user"""
    msgs = [dict(m) for m in (body.get("messages") or [])]
    idx = max((i for i, m in enumerate(msgs) if m.get("role") == "user"), default=None)
    if idx is None:
        msgs.append({"role": "user", "content": note})
    else:
        c = msgs[idx].get("content")
        if isinstance(c, list):
            msgs[idx]["content"] = c + [{"type": "text", "text": "\n\n" + note}]
        else:
            msgs[idx]["content"] = (c or "") + "\n\n" + note
    return dict(body, messages=msgs, stream=False)


def with_envelope(body, cfg, where, ledger_state=None, declare=False):
    try:
        if ledger_state:
            return envelope.apply(body, cfg, where, ledger_state[0], ledger_state[2], declare, present=ledger_state[1])
        return envelope.apply(body, cfg, where, declare=declare)
    except Exception:
        return body
