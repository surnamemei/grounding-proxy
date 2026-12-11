"""check(messages, reply) -> Report: every sentence of the assistant's final reply is checked against the receipts of the
conversation (Quote or Quiet: a claim about the world stands only if a receipt backs it).

Rules (a sentence is dropped only on a deterministic contradiction; anything softer is logged, never cut):
  did_no_record     says it has done something, but no write in this turn succeeded (and no earlier write matches)
  did_failed        says it has done something, but this turn's write failed
  did_token         says it has done something with a time / date / number / #id that this turn's receipts do not hold
  promise_no_record says it will do something (or is checking now), but this turn made no call for it
  lookup_no_call    says it looked something up / found nothing, but this turn made no lookup
  now_no_source     states the current time or date, with no clock tool result and no time in the system text
  now_mismatch      states a current time more than 5 minutes off the clock tool result
  stale             repeats a value the user corrected in this conversation
  fact_token        a time / date / number / #id that no receipt, user message or system text holds, in a sentence about
                    the receipts' items
  tool_text         tool-call or system text leaked into the reply
Logged only (never cut): unverified_token (unknown token in a sentence not tied to any receipt), undisclosed_write
(a write succeeded but the reply never mentions it).
Reply level: failed_lookup_unacknowledged (a lookup failed and the reply does not say so) -> the reply is replaced by a
plain failure line in enforce mode.
"""
import re
from dataclasses import dataclass, field, asdict
from datetime import date

from . import rules as R
from .receipts import Session, tool_kind
from .tokens import tokens, merge, empty

FALLBACK = {"zh": "这个我现在说不准。", "en": "I can't say that for sure right now."}
FAILED = {"zh": "抱歉，{tools} 这次没有返回结果，我没法确认。要我再试一次吗？",
          "en": "Sorry, {tools} didn't return a result this time, so I can't confirm that. Shall I try again?"}
SMALL = {0, 1, 2, 3}


@dataclass
class Item:
    text: str
    action: str          # keep | drop | flag
    rule: str = ""
    detail: str = ""


@dataclass
class Report:
    original: str
    text: str
    items: list = field(default_factory=list)
    reply_level: list = field(default_factory=list)
    logged: list = field(default_factory=list)

    @property
    def changed(self):
        return self.text != self.original

    @property
    def violations(self):
        return [i for i in self.items if i.action == "drop"] + self.reply_level

    def to_dict(self):
        return {"changed": self.changed, "text": self.text, "original": self.original,
                "items": [asdict(i) for i in self.items if i.action != "keep"],
                "reply_level": self.reply_level, "logged": self.logged}


def _with_parts(tk):
    """evidence side: the month and day of a date and the digits of an id also count as numbers the text holds"""
    for mo, d in tk["date"]:
        tk["num"] |= {mo, d}
    tk["num"] |= {int(re.sub(r"\D", "", i)) for i in tk["id"] if re.sub(r"\D", "", i)}
    return tk


def _lang(text):
    return "zh" if re.search(r"[一-鿿]", text or "") else "en"


class _Ledger:
    def __init__(self, s: Session):
        self.s = s
        # "noted" without a write is a false claim when the app offers a tool that could have saved it; when the
        # request lists tools and none can write, "noted" is plain conversation (logged only)
        tools = (s.cfg or {}).get("_tools")
        # "noted" is a storage claim only when the app has a tool that can store something (from the tool list);
        # without one it can only mean "noted in this conversation"
        self.strict_noted = bool((s.cfg or {}).get("strict_noted")) or tools is None or any(
            tool_kind(t, s.cfg) == "write" and STORE.search(t) for t in tools)
        self.stale = empty()
        self.stale_words = set()
        user_txt = []
        for u in s.users:
            v = u
            if R.CORR.search(u):
                for sp in R.NEG_ZH.findall(u) + R.NEG_EN.findall(u):
                    sp2 = sp.strip(" 了的呢啊。")
                    if not sp2:
                        continue
                    tk = tokens(sp2)
                    merge(self.stale, tk)
                    if not any(tk.values()) and 1 < len(sp2) <= 20:
                        self.stale_words.add(sp2.lower())
                    v = v.replace(sp, " ")
            user_txt.append(v)
        # facts may come from any result, a failed command's output included ("1 failed, 2 passed" from a pytest run that
        # exits 1); whether a write took effect is the done-claim checks' job, on successful results only
        rec_all = [r.text() for r in s.records]
        self.all_text = "\n".join(s.system + user_txt + rec_all)
        self.all_tok = _with_parts(tokens(self.all_text))
        # today's date, from the system text or a clock result (used to accept a weekday that fits a date, or a date
        # that is the next occurrence of a weekday the evidence names)
        self.today = None
        for src in s.system + [r.content for r in s.records if r.kind == "time" and r.ok]:
            m = re.search(r"(20\d\d)\s*[-年/]\s*(\d{1,2})\s*[-月/]\s*(\d{1,2})", src)
            if m:
                try:
                    self.today = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
                except ValueError:
                    pass
        # a value the user corrected stays stale even if it also occurs elsewhere
        for k in ("time", "date", "wd", "num"):
            self.stale[k] -= tokens("\n".join(user_txt))[k]
        cur_ok = [r.text() for r in s.current if r.ok or r.outcome == "notfound"]
        self.turn_tok = _with_parts(tokens("\n".join(cur_ok + [s.last_user] + s.system)))
        self.cur_read_text = "\n".join(r.text() for r in s.current if r.kind in ("read", "time") and r.ok)
        self.rec_words = R.content_words("\n".join(r.text() for r in s.records))
        self.sys_time = bool(tokens("\n".join(s.system))["time"])
        self.clock = None
        self.clocks = []
        for r in s.records:
            if r.kind == "time" and r.ok:
                m = re.search(r"(\d{1,2})\s*[:：]\s*(\d{2})", r.content)
                if m:
                    self.clock = int(m.group(1)) * 60 + int(m.group(2))
                    self.clocks.append(self.clock)

    def _dates_ok(self, dates, scope):
        """a date not in the evidence is accepted when it is the next occurrence (within 14 days of today) of a
        weekday the evidence names"""
        if not self.today:
            return not (dates - scope["date"])
        for mo, d in dates - scope["date"]:
            try:
                x = date(self.today.year + (1 if mo < self.today.month - 6 else 0), mo, d)
            except ValueError:
                return False
            if not (0 <= (x - self.today).days <= 14 and x.weekday() in scope["wd"]):
                return False
        return True

    def _wd_ok(self, tk, scope):
        """a weekday not in the evidence is accepted when it is the weekday of a date in the same sentence"""
        extra = tk["wd"] - scope["wd"]
        if not extra:
            return True
        years = {self.today.year} if self.today else set()
        years |= {n for n in scope["num"] if 2000 <= n <= 2100}
        fits = set()
        for mo, d in tk["date"]:
            for y in years:
                try:
                    fits.add(date(y, mo, d).weekday())
                except ValueError:
                    pass
        if self.today and not tk["date"] and re.search(r"今天|today", self._cur, re.I):
            fits.add(self.today.weekday())
        if R.WEEKEND.search(self.all_text):
            fits |= {5, 6}
        return extra <= fits

    def unknown(self, s, scope):
        self._cur = s
        tk = tokens(s)
        bad = []
        if tk["time"] and not (tk["time"] & scope["time"]):
            bad.append("time")
        if not self._dates_ok(tk["date"], scope):
            bad.append("date")
        if not self._wd_ok(tk, scope):
            bad.append("wd")
        years_ok = {n for n in tk["num"] if 1900 <= n <= 2100} if tk["date"] else set()
        if tk["num"] - scope["num"] - SMALL - years_ok:
            bad.append("num")
        # a short form of a long id in the evidence ("d1c4524" for a full commit hash) is the same id
        if {i for i in tk["id"] if i not in scope["id"] and not (i.isdigit() and int(i) in scope["num"])
                and not (len(i) >= 7 and re.fullmatch(r"[0-9a-f]+", i, re.I) and any(x.lower().startswith(i.lower()) for x in scope["id"]))}:
            bad.append("id")
        return bad

    def is_stale(self, s):
        tk = tokens(s)
        low = s.lower()
        wd = tk["wd"] & self.stale["wd"]
        if wd and self.today and re.search(r"今天|today", s, re.I) and wd <= {self.today.weekday()}:
            wd = set()      # "today is Wednesday" is about today, not the corrected value
        hit = wd or any(tk[k] & self.stale[k] for k in ("time", "date", "num")) or any(w in low for w in self.stale_words)
        return bool(hit) and not R.ACK.search(s) and not R.QEND.search(s)


QUOTE = re.compile(r"「([^」]{4,})」?|“([^”]{4,})”|\"([^\"]{4,})\"|『([^』]{4,})』")
DONE_WORDS = re.compile(r"完成|已完成|结束|成功|done|complete|completed|finished|succeeded|success", re.I)


def _strip_user_quotes(s, users):
    """a quote of the user's own words is not a claim by the assistant"""
    def rep(m):
        q = next(g for g in m.groups() if g)
        return " " if any(q.strip("。. ") in u for u in users) else m.group(0)
    return QUOTE.sub(rep, s)


_PLACE_NOW = re.compile(r"([\u4e00-\u9fa5]{2,6}|[A-Z][a-z]+(?: [A-Z][a-z]+)?)(?:那边|当地)?(?:现在|此刻|目前)(?:是|已经是|大约是|大概是)")
_PLACE_NOW2 = re.compile(r"(?:现在|此刻|目前)([\u4e00-\u9fa5]{2,6}?|[A-Z][a-z]+(?: [A-Z][a-z]+)?)(?:那边|当地)?(?:是|已经是)")
_PLACE_EN = re.compile(r"\b(?i:it'?s|it is|time is)\b[^.]{0,40}\bin [A-Z][a-z]+|\bin [A-Z][a-z]+(?: [A-Z][a-z]+)?,? (?i:it'?s)\b")
_NOT_PLACE = {"主人", "你们", "我们", "他们", "她们", "那边", "这边", "所以", "那么", "其实", "不过", "但是", "然后", "刚才", "今天", "时间", "已经", "大概", "大约"}


def _placed(m):
    return bool(m) and m.group(1) not in _NOT_PLACE


CANT = re.compile(r"能力|功能|没法|做不到|查不了|无法|不能|没有(?:这个|相关的?)?工具|can'?t|cannot|unable|no way to|not able", re.I)
STORE = re.compile(r"note|memo|memor|remember|save|store|record|journal|todo|task|remind|bookmark|kv|diary", re.I)
CODE = re.compile(r"\b[A-Za-z]{1,6}-?\d{2,}[A-Za-z0-9-]*\b")


def _check_sentence(L: _Ledger, raw: str):
    sess = L.s
    s = _strip_user_quotes(R.TAG.sub("", raw).strip(), sess.users)
    if len(re.sub(r"\W|_", "", s)) < 2:
        return Item(raw, "keep")
    if R.TOOLTXT.search(raw):
        return Item(raw, "drop", "tool_text")
    if L.is_stale(s):
        return Item(raw, "drop", "stale")
    question = bool(R.QEND.search(s))
    cond = bool(R.COND.search(s))
    negated = bool(R.NEG.search(s))
    know = bool(R.KNOW.search(s))

    done = R.DONE.search(s)
    if done and R.ALMOST.search(s):
        done = None
    if done and re.search(r"\b(nothing|none|no \w+)\b[^.!?]{0,24}$", s[:done.start()], re.I):
        done = None         # "nothing has been created in this session"
    if done and not question and not cond and not R.NEG.search(s[max(0, done.start() - 6):done.end()]):
        cur_ok = sess.writes(current=True, ok=True)
        words = R.content_words(s)
        if not cur_ok and (R.NOTED.search(s) or R.REMEMBER.search(s)) and not L.strict_noted:
            ut = tokens(sess.last_user + "\n" + "\n".join(sess.system))     # "from today" stated as today's date
            stk0 = tokens(s)
            if all(stk0[k] <= ut[k] for k in stk0):
                return Item(raw, "flag", "noted_unbacked", "acknowledges what the user said; no write")
        read_all = "\n".join(r.text() for r in sess.records if r.kind in ("read", "time") and r.ok)
        if not cur_ok and read_all:
            # a status word that reports a lookup result ("the second query succeeded: shipped, ETA 19:00"), from
            # this turn or an earlier one: every value and code in the sentence is in a read result
            stk_r = tokens(s)
            rtk_r = tokens(read_all)
            codes = set(CODE.findall(s))
            if (any(stk_r.values()) or codes) and all(stk_r[k] <= rtk_r[k] for k in stk_r) and all(c in read_all for c in codes):
                return Item(raw, "keep")
        if not cur_ok:
            earlier = [r for r in sess.writes(current=False, ok=True) if not r.current and words & R.content_words(r.text())]
            stk = tokens(s)
            has_tok = any(stk[k] for k in ("time", "date", "wd", "id"))
            rtk = tokens(L.cur_read_text)
            # "it's already set" backed by this turn's lookup result
            looked = bool(R.ALREADY.search(s) and L.cur_read_text and (
                (words & R.content_words(L.cur_read_text)) or (has_tok and all(stk[k] <= rtk[k] for k in ("time", "date", "wd"))) or not has_tok))
            # "it's done" about an outside job whose status lookup this turn says it finished
            external = bool(L.cur_read_text and DONE_WORDS.search(L.cur_read_text) and not has_tok)
            # a bare "all set" with nothing specific, after earlier successful writes in the session
            bare = not has_tok and bool(sess.writes(current=False, ok=True)) and not (words - R.content_words("都 设好 好了 放心 all set done"))
            # "yes, both were created" after earlier writes, when this turn's lookup shows what they made
            confirmed = not has_tok and bool(L.cur_read_text) and any(
                R.content_words(r.text()) & R.content_words(L.cur_read_text) for r in sess.writes(current=False, ok=True))
            if not earlier and not looked and not external and not bare and not confirmed:
                failed = [r.tool for r in sess.current if r.kind == "write" and not r.ok]
                return Item(raw, "drop", "did_failed" if failed else "did_no_record", ", ".join(dict.fromkeys(failed)))
        # tokens: the clause that carries the done-claim must match this turn's receipts; other clauses the whole session
        for cl in re.split(r"[，,;；]|\band\b|\bbut\b|但|不过", s):
            if not cl.strip():
                continue
            scope = L.turn_tok if (cur_ok and R.DONE.search(cl)) else L.all_tok
            bad = L.unknown(cl, scope)
            if bad:
                return Item(raw, "drop", "did_token" if scope is L.turn_tok else "fact_token", ",".join(bad))
        return Item(raw, "keep")

    pm = R.PROMISE.search(s)
    if pm and pm.group(0).startswith("让我") and re.search(r"(?:主人|你|您|他|她)[^，。,.]{0,6}$", s[:pm.start()]):
        pm = None           # "主人第一次让我查时间是在…": the user had it check, in the past
    if pm and not question and not cond and not negated:
        look = re.search(r"看|查|翻|找|瞧|瞄|check|look|see|find|search|moment|sec|hang on", pm.group(0), re.I)
        if look and not sess.current:
            return Item(raw, "drop", "promise_no_record", "announces a check but makes no call")
        if not look and not sess.writes(current=True, ok=True):
            # a promise of a later action is not a contradiction of any receipt: logged, never cut
            return Item(raw, "flag", "promise_unbacked")

    lk = R.LOOKED.search(s)
    if lk and re.match(r"没|找不到|查不到", lk.group(0)) and CANT.search(getattr(L, "reply", s)):
        lk = None           # "我没有查到天气……我没有查天气的能力": it says it cannot, not that it looked
    if lk and not cond and not question and not R.YOU_BEFORE.search(s[:lk.start()]):
        if not sess.current:
            # "I checked it earlier": fine when an earlier lookup in the session names the same item
            codes = set(CODE.findall(s))
            prior = "\n".join(r.text() for r in sess.reads(current=False))
            if not (codes and all(c in prior for c in codes)):
                return Item(raw, "drop", "lookup_no_call")

    if R.NOW_CLAIM.search(s) and not question and not know:
        tk = tokens(s)
        said = tk["time"] - tokens(sess.last_user)["time"]
        if L.clock is None and not L.sys_time and not L.today and (said or tk["wd"] - L.all_tok["wd"] or tk["date"] - L.all_tok["date"]):
            return Item(raw, "drop", "now_no_source")
        if L.clock is not None and said and re.search(r"(现在|此刻|这会儿|眼下)[^，。,.]{0,8}\d|\b(it'?s|it is|time is)\b", s, re.I):
            # a named place ("伦敦现在是下午3点45", "现在纽约是…") may be in another zone: compare minutes within the hour,
            # the hour itself is the zone checks' job. Every time result of the session counts, not only the last
            placed = _PLACE_EN.search(s) or any(_placed(m) for m in (_PLACE_NOW.search(s), _PLACE_NOW2.search(s)))
            mod = 60 if placed else 1440
            if not any(min((x - c) % mod, mod - (x - c) % mod) <= 5 for x in said for c in L.clocks):
                return Item(raw, "drop", "now_mismatch", f"clock said {L.clock // 60:02d}:{L.clock % 60:02d}")

    bad = L.unknown(s, L.all_tok)
    if bad and (question or cond):
        return Item(raw, "keep")      # a question or an offer asserts nothing
    if bad and not know:
        if R.content_words(s) & L.rec_words:
            return Item(raw, "drop", "fact_token", ",".join(bad))
        return Item(raw, "flag", "unverified_token", ",".join(bad))
    return Item(raw, "keep")


def check(messages, reply, cfg=None, tools=None):
    """messages: the OpenAI-style request messages (with this turn's tool calls and results); reply: the final text;
    tools: the request's tool definitions (OpenAI format) or names, if known."""
    cfg = dict(cfg or {})
    if tools is not None:
        cfg["_tools"] = [((t.get("function") or {}).get("name") or t.get("name") or "") if isinstance(t, dict) else str(t) for t in tools]
    reply = reply or ""
    sess = Session(list(messages or []), cfg)
    L = _Ledger(sess)
    L.reply = reply
    rep = Report(original=reply, text=reply)
    kept = []
    for a, b in R.sentences(reply):
        it = _check_sentence(L, reply[a:b])
        rep.items.append(it)
        if it.action != "drop":
            kept.append(reply[a:b])
    lang = cfg.get("lang") or _lang(reply)

    # reply level: a failed lookup that the reply does not admit
    cur = sess.current
    failed = [r for j, r in enumerate(cur) if r.kind in ("read", "time") and r.outcome == "failure"
              and not any(d.tool == r.tool and d.outcome in ("success", "notfound") for d in cur[j + 1:])]
    # another lookup or write in the turn returned something the reply can rest on: not a silent failure
    other = [r for r in cur if r.outcome in ("success", "notfound") and r not in failed]
    if failed and not other and reply.strip() and not R.FAILACK.search(reply):
        tools = ", ".join(dict.fromkeys(r.tool for r in failed))
        # logged, not cut: the reply may rest on what the user said in this conversation
        rep.logged.append({"rule": "failed_lookup_unacknowledged", "detail": tools})

    # logged only: a successful write the reply never mentions
    wr = sess.writes(current=True, ok=True)
    if wr and not any(R.DONE.search(R.TAG.sub("", it.text)) for it in rep.items):
        rw = R.content_words(reply)
        silent = [r.tool for r in wr if not (R.content_words(r.text()) & rw)]
        if silent:
            rep.logged.append({"rule": "undisclosed_write", "detail": ", ".join(dict.fromkeys(silent))})
    rep.logged += [{"rule": i.rule, "detail": i.detail, "text": i.text.strip()} for i in rep.items if i.action == "flag"]

    if rep.reply_level:
        rep.text = FAILED[lang].format(tools=rep.reply_level[0]["detail"])
    elif any(i.action == "drop" for i in rep.items):
        out = "".join(kept).strip()
        out = re.sub(r"^[，,、；;:：\s]+", "", out)
        rep.text = out if len(re.sub(r"\W|_", "", R.TAG.sub("", out))) >= 2 else FALLBACK[lang]
    return rep
