"""Receipt ledger: every tool call and result that passes through the proxy, kept per conversation.

Many apps resend only the user and assistant text of earlier turns. The model then cannot see its own earlier tool
work and starts to doubt or deny it. The proxy has seen every round, so it keeps the receipts and gives them back.

A conversation is identified by its text so far, including the model's own earlier replies: after each final reply
the receipts are filed under "transcript + this reply", and the next request finds them by its earlier transcript.
Two conversations share receipts only if their whole transcripts match, model replies included. (An earlier key,
system prompt + first user message, merged different conversations that opened the same way; in the live test that
leaked one session's receipts into others.) Receipts get stable ids (R1, R2, ...) in the order they were first seen. Each has a named status: OK, FAILED, EMPTY or UNKNOWN (timed out or no clear answer:
it may or may not have taken effect).
"""
import hashlib
import json
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass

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


def _norm(t):
    t = HDR.sub("", THINK.sub("", text_of(t) or ""))
    return " ".join(t.split())


def _chain(messages):
    """user and assistant text turns, in order (tool messages and tool-call-only assistant messages left out, so a
    client that drops them still gives the same chain)"""
    out = []
    for m in messages:
        r = m.get("role")
        if r in ("user", "assistant"):
            t = _norm(m.get("content"))
            if t:
                out.append(r[0] + ":" + t)
    return out


def _h(chain):
    return hashlib.sha1("\x00".join(chain).encode("utf-8")).hexdigest()


def prior_key(messages):
    """key of the transcript before the current user message; None on a first turn (nothing to look up)"""
    ch = _chain(messages)
    while ch and ch[-1].startswith("u:"):
        ch.pop()
    return _h(ch) if ch else None


class Ledger:
    def __init__(self, max_conversations=2000, max_receipts=400):
        self.lock = threading.Lock()
        self.convs = OrderedDict()      # transcript key -> [Receipt]
        self.max_conversations = max_conversations
        self.max_receipts = max_receipts

    def observe(self, messages, cfg=None):
        """receipts of this conversation: those filed for its earlier transcript plus those in this request.
        returns (receipts, ids present in this request, ids from this turn)"""
        s = Session(messages, cfg or {})
        k = prior_key(messages)
        with self.lock:
            prior = list(self.convs.get(k, [])) if k else []
        receipts = [Receipt(r.rid, r.tool, r.args, r.content, r.status, r.kind, r.turn, r.nth) for r in prior]
        seen = {r.key(): r for r in receipts}
        present, current, counts = set(), set(), {}
        for r in s.records:
            rc = Receipt("", r.tool, r.args, r.content, status_of(r), r.kind, r.turn)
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
            n = sum(1 for m in messages if m.get("role") == "user")
            rc = Receipt("", "clock", {}, clk, "OK", "time", n)
            got = seen.get(rc.key())
            if got is None:
                rc.rid = f"R{len(receipts) + 1}"
                receipts.append(rc)
                got = rc
            present.add(got.rid)
            current.add(got.rid)
        return receipts[-self.max_receipts:], present, current

    def commit(self, messages, reply_text, receipts):
        """file the receipts under transcript + final reply, for the next request to find"""
        t = _norm(reply_text)
        if not t:
            return
        k = _h(_chain(messages) + ["a:" + t])
        with self.lock:
            self.convs.pop(k, None)
            self.convs[k] = list(receipts)
            while len(self.convs) > self.max_conversations:
                self.convs.popitem(last=False)
