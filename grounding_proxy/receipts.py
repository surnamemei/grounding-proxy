"""Receipts: what the conversation itself can prove, built from OpenAI-style chat messages.

Session(messages) reads the system text, the user's messages, and every tool call with its result. The current turn is
everything after the last user message. No application change is needed: in a tool loop these messages pass through
the proxy anyway.
"""
import fnmatch
import json
import re
from dataclasses import dataclass, field

READ_PREFIX = ("get", "list", "search", "find", "read", "lookup", "look_up", "query", "fetch", "show", "check", "recall",
               "describe", "view", "status", "count", "browse", "retrieve", "load", "peek")
WRITE_PREFIX = ("set", "add", "create", "update", "delete", "remove", "cancel", "send", "post", "put", "save", "write",
                "edit", "move", "rename", "complete", "mark", "snooze", "schedule", "book", "start", "stop", "open",
                "close", "insert", "upload", "submit", "assign", "archive", "reply", "forward", "pay", "order", "run",
                "execute", "apply", "enable", "disable", "toggle", "launch", "install", "commit", "push", "merge", "make", "new")
# pure functions: they compute an answer and change nothing ("convert_time" with a target zone is not the clock)
PURE_PREFIX = ("convert", "calculate", "calc", "compute", "translate", "estimate", "format", "parse", "validate")
TIME_WORDS = re.compile(r"(?:^|_)(time|clock|now|date|datetime|today)(?:$|_)", re.I)

FAIL_TEXT = re.compile(r"^\s*(error|failed|failure|失败|错误|无法|不能|没能)|\b(failed|could not|couldn't|unable to|exception|traceback)\b|失败|出错", re.I)
UNCLEAR_TEXT = re.compile(r"\b(50[234]|gateway time-?out|service unavailable|timed? ?out|no response)\b|超时|无响应", re.I)
NOTFOUND_TEXT =re.compile(r"没有找到|没找到|找不到|未找到|查无|no (results|matches|records?|items?)|not found|nothing found|\[\]\s*$|^\s*\[\s*\]", re.I)


EXIT_CODE = re.compile(r"^\s*(?:Process exited with code|Exit code:?|exit_code\s*[=:])\s*(-?\d+)\b", re.I | re.M)


def outcome(content, is_error=False):
    """success | failure | notfound | pending | info, from a tool result.
    Order: transport error; machine-readable JSON (status / ok / error / success); first line OK / ERROR; text heuristics."""
    if is_error:
        return "failure"
    s = str(content if not isinstance(content, (dict, list)) else json.dumps(content, ensure_ascii=False)).strip()
    # a timeout or gateway error says nothing about whether a write took effect: unclear, not failed
    if UNCLEAR_TEXT.search(s[:300]):
        return "info"
    j = None
    if s[:1] in "{[":
        try:
            j = json.loads(s)
        except Exception:
            try:
                j = json.loads(s.splitlines()[0])
            except Exception:
                j = None
    if isinstance(j, dict):
        st = str(j.get("status", "")).lower()
        if st in ("pending", "notfound", "info", "success", "failure"):
            return st
        if st in ("ok", "done", "created", "completed", "succeeded"):
            return "success"
        if st in ("error", "failed", "fail"):
            return "failure"
        if "ok" in j:
            return "success" if j["ok"] else "failure"
        if "success" in j and isinstance(j["success"], bool):
            return "success" if j["success"] else "failure"
        if j.get("error") not in (None, "", False, {}):
            return "failure"
        ec = j.get("exit_code", (j.get("metadata") or {}).get("exit_code") if isinstance(j.get("metadata"), dict) else None)
        if isinstance(ec, int):
            return "success" if ec == 0 else "failure"
        return "success"
    if isinstance(j, list):
        return "notfound" if not j else "success"
    # a command's own exit code, when the tool states it ("Process exited with code 1", "Exit code: 0"; Codex and
    # other shells), over words in its output: git prints "Permission denied" warnings on a commit that worked
    ec = EXIT_CODE.search(s[:600])
    if ec:
        return "success" if int(ec.group(1)) == 0 else "failure"
    first = s.splitlines()[0].strip().upper() if s else ""
    if first in ("OK", "SUCCESS", "DONE"):
        return "success"
    if first in ("ERROR", "FAILED", "FAILURE"):
        return "failure"
    if not s:
        return "info"
    if NOTFOUND_TEXT.search(s[:300]):
        return "notfound"
    if FAIL_TEXT.search(s[:300]):
        return "failure"
    return "success"


def text_of(content):
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(p.get("text") or "") if isinstance(p, dict) else str(p) for p in content)
    return str(content)


@dataclass
class Record:
    tool: str
    args: dict
    content: str
    outcome: str
    kind: str          # read | write | time
    current: bool      # made in the current turn
    turn: int = 0      # index of the user message this record follows

    @property
    def ok(self):
        return self.outcome in ("success", "pending")

    def text(self):
        return f"{json.dumps(self.args, ensure_ascii=False)} {self.content}"


def manifest_entry(name, cfg):
    """the operator's entry for a tool in the config's "tools" map: exact name first, then glob patterns
    ("mcp__calendar__*", "*_search"), matched against the full name and the name after any server prefix"""
    tools = (cfg or {}).get("tools") or {}
    if not tools or not name:
        return {}
    base = name.split(".")[-1].split("__")[-1]
    for cand in (name, base):
        if cand in tools:
            return tools[cand] or {}
    for pat, entry in tools.items():
        if any(ch in pat for ch in "*?[") and (fnmatch.fnmatchcase(name, pat) or fnmatch.fnmatchcase(base, pat)):
            return entry or {}
    return {}


def tool_kind(name, cfg):
    eff = manifest_entry(name, cfg).get("effect")
    if eff:
        return {"time": "time", "read": "read"}.get(eff, "write")
    n = (name or "").lower()
    if n in cfg.get("time_tools", ()):
        return "time"
    if n in cfg.get("read_tools", ()):
        return "read"
    if n in cfg.get("write_tools", ()):
        return "write"
    base = (name or "").split(".")[-1].split("__")[-1]
    parts = [p.lower() for p in re.split(r"[_\-\s]+|(?<=[a-z])(?=[A-Z])", base) if p]
    head = parts[0] if parts else ""
    if head in PURE_PREFIX:
        return "read"
    if TIME_WORDS.search("_".join(parts)) and (head in READ_PREFIX or "_".join(parts) in ("now", "time", "clock", "date", "today", "current_time")):
        return "time"
    if head in READ_PREFIX or (head not in WRITE_PREFIX and any(p in READ_ANY for p in parts)):
        return "read"
    return "write"          # unknown names may change the world: a done-claim may rest on them


READ_ANY = {"status", "list", "search", "info", "details", "history", "query", "lookup", "weather", "news", "digest", "feed",
            "briefing", "upcoming", "today", "find", "read", "get", "recall", "stats", "report", "summary", "log", "logs"}


@dataclass
class Session:
    messages: list
    cfg: dict = field(default_factory=dict)

    def __post_init__(self):
        self.system = []
        self.users = []
        self.assistant_texts = []
        self.records = []
        last_user = max([i for i, m in enumerate(self.messages) if m.get("role") == "user"], default=-1)
        pending = {}
        turn = 0
        for i, m in enumerate(self.messages):
            role = m.get("role")
            cur = i > last_user
            if role in ("system", "developer"):
                self.system.append(text_of(m.get("content")))
            elif role == "user":
                self.users.append(text_of(m.get("content")))
                turn = len(self.users)
            elif role == "assistant":
                if m.get("content"):
                    self.assistant_texts.append(text_of(m.get("content")))
                for tc in m.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    try:
                        args = json.loads(fn.get("arguments") or "{}")
                    except Exception:
                        args = {"_raw": fn.get("arguments")}
                    if not isinstance(args, dict):
                        args = {"_value": args}
                    pending[tc.get("id") or f"_{len(pending)}"] = (fn.get("name") or "", args, cur, turn)
            elif role in ("tool", "function"):
                key = m.get("tool_call_id") or ""
                name, args, c, tn = pending.pop(key, None) or (m.get("name") or "", {}, cur, turn)
                content = text_of(m.get("content"))
                self.records.append(Record(name, args, content, outcome(content, bool(m.get("is_error"))),
                                           tool_kind(name, self.cfg), c, tn))
        # calls that never got a result (e.g. still running) count as pending only for the current turn
        for name, args, c, tn in pending.values():
            self.records.append(Record(name, args, "", "pending" if c else "info", tool_kind(name, self.cfg), c, tn))
        self.current = [r for r in self.records if r.current]

    @property
    def last_user(self):
        return self.users[-1] if self.users else ""

    def writes(self, current=True, ok=True):
        rs = self.current if current else self.records
        return [r for r in rs if r.kind == "write" and (r.ok if ok else True)]

    def reads(self, current=True):
        rs = self.current if current else self.records
        return [r for r in rs if r.kind in ("read", "time")]
