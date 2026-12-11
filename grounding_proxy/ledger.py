"""Receipt ledger: every tool call and result that passes through the proxy, kept per conversation.

Many apps resend only the user and assistant text of earlier turns. The model then cannot see its own earlier tool
work and starts to doubt or deny it. The proxy has seen every round, so it keeps the receipts and gives them back.

A conversation is identified by its text so far, including the model's own earlier replies: after each final reply
the receipts are filed under "transcript + this reply", and the next request finds them by its earlier transcript.
Two conversations share receipts only if their whole transcripts match, model replies included. (An earlier key,
system prompt + first user message, merged different conversations that opened the same way; in the live test that
leaked one session's receipts into others.) A client may also send a conversation id (X-Grounding-Session header),
and a history whose oldest turns were cut is still found by its last SUFFIX text turns. Receipts get stable ids (R1, R2, ...) in the order they were first seen. Each has a named status: OK, FAILED, EMPTY or UNKNOWN (timed out or no clear answer:
it may or may not have taken effect).

Memory only by default. With a file path the ledger is also kept in SQLite (standard library), so receipts survive a
restart; entries older than ttl_days are deleted. The file holds tool arguments and results: keep it private.
"""
import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass

from .receipts import Session, text_of

UNKNOWN_RX = re.compile(r"timeout|timed out|no response|connection (reset|closed|lost)|超时|无响应|未知|unknown", re.I)


@dataclass
class Receipt:
    rid: str
    tool: str
    args: dict
    content: str
    status: str        # OK | FAILED | EMPTY | UNKNOWN
    kind: str          # read | write | time
    turn: int          # index of the user message it followed (1-based)
    nth: int = 0       # 0 for the first identical call in that turn, 1 for a repeat, ...

    def key(self):
        return (self.turn, self.tool, json.dumps(self.args, sort_keys=True, ensure_ascii=False), self.content, self.nth)


def status_of(record):
    if record.outcome in ("success",):
        return "OK"
    if record.outcome == "notfound":
        return "EMPTY"
    if record.outcome in ("pending", "info") or UNKNOWN_RX.search(record.content or ""):
        # only a write can have taken effect without saying so; a lookup that timed out just failed (safe to retry)
        return "UNKNOWN" if record.kind == "write" else "FAILED"
    return "FAILED"


CLOCK_RX = re.compile(r"(20\d\d[-年/]\d{1,2}[-月/]\d{1,2}日?[^\n]{0,30}?\d{1,2}[:：]\d{2})")


def system_clock(messages):
    """the clock an app put in its system prompt for this request, if any"""
    for m in messages:
        if m.get("role") in ("system", "developer"):
            hit = CLOCK_RX.search(text_of(m.get("content")) or "")
            if hit:
                return hit.group(1)
    return None


THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
HDR = re.compile(r"\[\[\s*(?:none|did|checked)\b[^\]\n]*\]\]", re.I)


TAG = re.compile(r"\[[a-z][a-z_]{1,20}\]")      # emotion/expression tags some clients strip before storing ("[neutral]")


def _norm(t):
    t = TAG.sub("", HDR.sub("", THINK.sub("", text_of(t) or "")))
    return " ".join(t.split())


def _chain(messages):
    """user and assistant text turns, in order. Tool messages and every assistant message that carries tool calls are
    left out, text included: that text is a step inside the turn, and a client that keeps only the final reply would
    otherwise give a different chain next turn (live run v11: "said it would create the ticket" text broke the chain,
    the receipts were lost and the model "corrected" a ticket it had really created)"""
    out = []
    for m in messages:
        r = m.get("role")
        if r == "assistant" and m.get("tool_calls"):
            continue
        if r in ("user", "assistant"):
            t = _norm(m.get("content"))
            if not t:
                continue
            if r == "assistant" and out and out[-1].startswith("a:"):
                # consecutive assistant texts are one turn: some clients store the text spoken before a tool call and
                # then the whole spoken text again (a chat client with an added reply guard), others split it. Keep the whole text
                prev = out[-1][2:]
                out[-1] = "a:" + (t if t.startswith(prev) else prev + t)
                continue
            out.append(r[0] + ":" + t)
    return out


def _h(chain):
    return hashlib.sha1("\x00".join(chain).encode("utf-8")).hexdigest()


SUFFIX = 6     # text turns in the fallback key, for clients that cut the oldest turns from the history


def _prior(messages):
    ch = _chain(messages)
    while ch and ch[-1].startswith("u:"):
        ch.pop()
    return ch


def prior_key(messages):
    """key of the transcript before the current user message; None on a first turn (nothing to look up)"""
    ch = _prior(messages)
    return _h(ch) if ch else None


def _keys(ch, session=None, lookup=False):
    """lookup keys, most specific first: the session id the client sent, the whole transcript, and the last SUFFIX
    text turns (filed only for transcripts longer than that: short ones are too alike across conversations; a cut
    history may be looked up with exactly SUFFIX turns)"""
    ks = []
    if session:
        ks.append("s:" + str(session))
    if ch:
        ks.append(_h(ch))
        if len(ch) > SUFFIX or lookup and len(ch) == SUFFIX:
            ks.append("t:" + _h(ch[-SUFFIX:]))
        # last resort: the last exchange alone, when the reply is long enough to be distinctive. For clients that
        # rebuild the history (memory services that trim or summarise it; the live pet run lost receipts this way)
        # keyed on the user text and the END of the reply: a client that stores more text in front of the final reply
        # (pre-call sentences, several tool rounds) still ends the stored reply with it
        if len(ch) >= 2 and ch[-1].startswith("a:") and len(ch[-1]) >= 24:
            ks.append("p:" + _h([ch[-2], ch[-1][-22:]]))
    return ks


class Ledger:
    def __init__(self, max_conversations=2000, max_receipts=400, path=None, ttl_days=30):
        self.lock = threading.Lock()
        # how each request's earlier turns were found: first (nothing to find), session, full, suffix, last_exchange
        # (the fallback keys), miss. A rising miss or fallback share means a client stores history in a new way
        self.stats = {}
        self._tl = threading.local()
        self.convs = OrderedDict()      # key -> ([Receipt], user turns in the transcript it was filed under)
        self.max_conversations = max_conversations
        self.max_receipts = max_receipts
        self.ttl = ttl_days * 86400 if ttl_days else None
        self.db = None
        if path:
            new = not os.path.exists(path)
            self.db = sqlite3.connect(path, check_same_thread=False)
            if new:
                try:
                    os.chmod(path, 0o600)
                except OSError:
                    pass
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("CREATE TABLE IF NOT EXISTS convs (k TEXT PRIMARY KEY, receipts TEXT, n INTEGER, ts REAL)")
            self._purge()

    def _purge(self):
        if self.db is not None and self.ttl:
            self.db.execute("DELETE FROM convs WHERE ts < ?", (time.time() - self.ttl,))
            self.db.commit()

    def _get(self, k):
        if k in self.convs:
            return self.convs[k]
        if self.db is not None:
            row = self.db.execute("SELECT receipts, n FROM convs WHERE k = ?", (k,)).fetchone()
            if row:
                return [Receipt(**d) for d in json.loads(row[0])], row[1]
        return None

    def _put(self, k, receipts, n):
        self.convs.pop(k, None)
        self.convs[k] = (receipts, n)
        while len(self.convs) > self.max_conversations:
            self.convs.popitem(last=False)
        if self.db is not None:
            self.db.execute("INSERT OR REPLACE INTO convs VALUES (?, ?, ?, ?)",
                            (k, json.dumps([asdict(r) for r in receipts], ensure_ascii=False), n, time.time()))

    def observe(self, messages, cfg=None, session=None):
        """receipts of this conversation: those filed for its earlier transcript plus those in this request.
        returns (receipts, ids present in this request, ids from this turn)"""
        s = Session(messages, cfg or {})
        ch = _prior(messages)
        prior, shift = [], 0
        how = "first" if not ch else "miss"
        with self.lock:
            for k in _keys(ch, session, lookup=True):
                hit = self._get(k)
                if hit:
                    got, n_filed = hit
                    prior = list(got)
                    # a client that cut old turns numbers them from 1 again: move this request's turns onto the filed count
                    shift = max(0, n_filed - sum(1 for x in ch if x.startswith("u:")))
                    how = {"s:": "session", "t:": "suffix", "p:": "last_exchange"}.get(k[:2], "full")
                    break
            self.stats[how] = self.stats.get(how, 0) + 1
        self._tl.last = how
        receipts = [Receipt(r.rid, r.tool, r.args, r.content, r.status, r.kind, r.turn, r.nth) for r in prior]
        seen = {r.key(): r for r in receipts}
        present, current, counts = set(), set(), {}
        for r in s.records:
            rc = Receipt("", r.tool, r.args, r.content, status_of(r), r.kind, r.turn + shift)
            base = rc.key()[:4]
            rc.nth = counts.get(base, 0)
            counts[base] = rc.nth + 1
            got = seen.get(rc.key())
            if got is None:
                rc.rid = f"R{len(receipts) + 1}"
                receipts.append(rc)
                seen[rc.key()] = rc
                got = rc
            else:
                got.status = rc.status
            present.add(got.rid)
            if r.current:
                current.add(got.rid)
        # the clock of this turn, as a receipt: earlier replies quoted the clock of their own turn, and without a record
        # of it the model later "corrects" an earlier time that was right
        clk = system_clock(messages)
        if clk:
            n = sum(1 for m in messages if m.get("role") == "user") + shift
            rc = Receipt("", "clock", {}, clk, "OK", "time", n)
            got = seen.get(rc.key())
            if got is None:
                rc.rid = f"R{len(receipts) + 1}"
                receipts.append(rc)
                got = rc
            present.add(got.rid)
            current.add(got.rid)
        return receipts[-self.max_receipts:], present, current

    def last_match(self):
        """how the last observe() on this thread found the earlier turns"""
        return getattr(self._tl, "last", None)

    def commit(self, messages, reply_text, receipts, session=None):
        """file the receipts under transcript + final reply, for the next request to find"""
        t = _norm(reply_text)
        if not t:
            return
        base = _chain(messages)
        ch = base + ["a:" + t]
        n = max([r.turn for r in receipts] + [sum(1 for x in ch if x.startswith("u:"))])
        # some clients keep the text the model wrote before its tool calls in the stored reply ("Let me check." +
        # the answer; a chat client in a live run), so file the receipts under that joined text too
        last_user = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
        pre = [_norm(m.get("content")) for m in messages[last_user + 1:] if m.get("role") == "assistant" and m.get("tool_calls")]
        pre = [x for x in pre if x]
        chains = [ch] + ([base + ["a:" + _norm(sep.join(pre + [t]))] for sep in ("", " ")] if pre else [])
        # a client guard that asks again inside the turn adds a reply and a user note the stored history won't have
        # (seen live): file under the transcript without that pair too
        if len(base) >= 3 and base[-1].startswith("u:") and base[-2].startswith("a:") and base[-3].startswith("u:"):
            chains += [c[:-3] + c[-1:] for c in list(chains)]
        with self.lock:
            for c in chains:
                for k in _keys(c, session):
                    self._put(k, list(receipts), n)
            if self.db is not None:
                self.db.commit()
                self.commits = getattr(self, "commits", 0) + 1
                if self.commits % 200 == 0:
                    self._purge()
