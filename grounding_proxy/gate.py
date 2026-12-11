"""Tool-call side: check each tool call the model emits before the client runs it.

Contracts come from the request's `tools` schema. A tool may carry an optional "x-grounding" object:
  {"effect": "read" | "write" | "destructive" | "external",
   "intent": "auto" | "explicit" | "confirm",
   "params": {"<name>": "exact" | "numeric" | "temporal" | "free"}}
Without it, effect and parameter rules are guessed from names (tool_kind and parameter-name patterns).

Checks, in order (read tools are never blocked):
  intent     : destructive/external tools need a directive user turn (or a yes to the assistant's question);
               intent "confirm" needs that yes
  duplicate  : the same write was already sent and its result is unknown or succeeded -> look it up first
  provenance : ids, amounts and dates in write parameters must appear in the user's words, the system text or
               earlier tool results (values the user corrected away do not count)
  roles      : "from A to B" / "从 A 转到 B" in the user turn binds from_*/source* to A and to_*/target* to B
"""
import json
import re
from dataclasses import dataclass, field

from . import rules as R
from .receipts import Record, Session, manifest_entry, tool_kind
from .tokens import tokens

DESTRUCTIVE = re.compile(r"(^|_)(delete|remove|cancel|drop|purge|wipe|destroy|revoke|refund|transfer|pay|charge|withdraw)", re.I)
EXTERNAL = re.compile(r"(^|_)(send|email|mail|post|publish|tweet|message|notify|sms|invite|share)", re.I)
P_EXACT = re.compile(r"(^|_)(id|code|sku|ref|no|number|account|acct|customer|user_id|order)$", re.I)
P_NUM = re.compile(r"(^|_)(amount|price|cost|qty|quantity|count|limit|total|sum|value)$", re.I)
P_TIME = re.compile(r"(^|_)(date|time|at|deadline|when|start|end|due|start_time|new_start_time)$", re.I)
P_SKIP = re.compile(r"idempot|nonce|request_id|trace", re.I)
P_FROM = re.compile(r"(^|_)(from|source|src|payer|sender)(_|$)", re.I)
P_TO = re.compile(r"(^|_)(to|target|dst|dest|destination|payee|recipient)(_|$)", re.I)
YES = re.compile(r"^\s*(yes|yep|ok|okay|sure|confirm(ed)?|go ahead|do it|好|好的|可以|行|确认|是的|嗯|执行吧|没问题)\b", re.I)
DIRECTIVE = re.compile(r"帮我|请|麻烦|给我|把|提交|创建|修改|取消|删|去掉|移除|发送|转账|转入|转到|退款|执行|安排|改|换成|推迟|延后|挪|加一|加到|再加|再设|设一|记到|不要放|别放|不用做|不需要|"
                       r"\b(please|submit|create|update|cancel|delete|send|transfer|refund|pay|move|moved|book|schedule|reschedule|set|add|remove|change|push|drop|put|should be|instead|cancel+ed|don't need)\b", re.I)
HYPO = re.compile(r"如果|假如|要是|会不会|能不能|是不是|吗[？?]?\s*$|\bwhat if\b|\bwould it\b|\bshould i\b|\bcan i\b", re.I)
REQ = re.compile(r"帮我|请|麻烦|能不能帮|可以帮|\b(please|can you|could you|would you)\b", re.I)
REFER = re.compile(r"它|那个|这个|那条|这条|刚才|上面|\b(it|that one|this one|them|those)\b", re.I)
UNKNOWN = re.compile(r"timeout|timed out|no response|connection (reset|closed|lost)|超时|无响应|unknown", re.I)
FROM_TO = [re.compile(r"\bfrom\s+([A-Za-z0-9#\-_]+)\s+(?:to|into)\s+([A-Za-z0-9#\-_]+)", re.I),
           re.compile(r"从\s*([A-Za-z0-9#\-_]+)\s*(?:转入|转到|转给|转至|到|至)\s*([A-Za-z0-9#\-_]+)")]


@dataclass
class Contract:
    name: str
    effect: str = "write"
    intent: str = "auto"
    params: dict = field(default_factory=dict)


def contracts(tools, cfg=None):
    out = {}
    for t in tools or []:
        fn = t.get("function") if isinstance(t, dict) and "function" in t else t
        if not isinstance(fn, dict) or not fn.get("name"):
            continue
        name = fn["name"]
        # the schema's own x-grounding, then the operator's manifest entry over it (the operator runs the proxy)
        xg = dict(fn.get("x-grounding") or t.get("x-grounding") or {}, **manifest_entry(name, cfg or {}))
        if xg.get("effect") == "time":
            xg["effect"] = "read"
        kind = tool_kind(name, cfg or {})
        if xg.get("effect"):
            eff = xg["effect"]
        elif kind in ("read", "time"):
            eff = "read"
        elif DESTRUCTIVE.search(name):
            eff = "destructive"
        elif EXTERNAL.search(name):
            eff = "external"
        else:
            eff = "write"
        intent = xg.get("intent") or ("explicit" if eff in ("destructive", "external") else "auto")
        params = dict(xg.get("params") or {})
        for p in ((fn.get("parameters") or {}).get("properties") or {}):
            if p in params or P_SKIP.search(p):
                continue
            if P_EXACT.search(p) or P_FROM.search(p) or P_TO.search(p):
                params[p] = "exact"
            elif P_NUM.search(p):
                params[p] = "numeric"
            elif P_TIME.search(p):
                params[p] = "temporal"
        out[name] = Contract(name, eff, intent, params)
    return out


@dataclass
class Block:
    tool: str
    stage: str
    reason: str
    param: str = None
    value: object = None

    def to_dict(self):
        return {k: v for k, v in self.__dict__.items() if v is not None}


def _num(v):
    try:
        return float(str(v).replace(",", "").replace("$", "").strip())
    except ValueError:
        return None


def _speech(user, prev_assistant):
    u = (user or "").strip()
    if prev_assistant and re.search(r"[?？]|确认|confirm", prev_assistant, re.I) and YES.search(u):
        return "confirm"
    if DIRECTIVE.search(u) and not (HYPO.search(u) and not re.search(r"帮我|请|please", u, re.I)):
        return "directive"
    if HYPO.search(u):
        return "hypothetical"
    return "unclear"


ZH_DOMAIN = {"reminder": "提醒", "todo": "待办", "task": "任务", "note": "笔记", "event": "日程", "calendar": "日历",
             "ticket": "工单", "order": "订单", "account": "账户", "email": "邮件", "message": "消息", "file": "文件"}


def _names_domain(tool_name, user):
    """does the user's turn mention what the tool manages (the nouns in its name: cancel_reminder -> reminder)?"""
    parts = [p.lower() for p in re.split(r"[_\-\s.]+|(?<=[a-z])(?=[A-Z])", tool_name) if p][1:]
    u = re.sub(r"[-\s]", "", (user or "").lower())
    for p in parts:
        p = p.rstrip("s")
        if len(p) >= 3 and (p in u or (ZH_DOMAIN.get(p) and ZH_DOMAIN[p] in (user or ""))):
            return True
    return False


def _same_call(a, b):
    ka = {k: v for k, v in (a or {}).items() if not P_SKIP.search(k)}
    kb = {k: v for k, v in (b or {}).items() if not P_SKIP.search(k)}
    return json.dumps(ka, sort_keys=True, ensure_ascii=False) == json.dumps(kb, sort_keys=True, ensure_ascii=False)


class Gate:
    def __init__(self, messages, tools, cfg=None, extra=None):
        self.sess = Session(messages, cfg or {})
        # receipts the ledger kept but the client did not resend: count them as earlier records
        if extra:
            have = {(r.tool, json.dumps(r.args, sort_keys=True, ensure_ascii=False), r.content) for r in self.sess.records}
            back = {"OK": "success", "FAILED": "failure", "EMPTY": "notfound", "UNKNOWN": "info"}
            restored = [Record(x.tool, x.args, x.content, back.get(x.status, "info"), x.kind, False, x.turn) for x in extra
                        if (x.tool, json.dumps(x.args, sort_keys=True, ensure_ascii=False), x.content) not in have]
            self.sess.records = restored + self.sess.records
        self.cfg = cfg or {}
        self.contracts = contracts(tools, cfg)
        prev = [m for m in messages if m.get("role") == "assistant" and m.get("content")]
        self.prev_assistant = str(prev[-1].get("content")) if prev else ""
        s = self.sess
        user_clean = []
        self.stale = set()
        for u in s.users:
            v = u
            if R.CORR.search(u):
                for sp in R.NEG_ZH.findall(u) + R.NEG_EN.findall(u):
                    self.stale.update(re.findall(r"[A-Za-z0-9#\-_.$,]+", sp))
                    v = v.replace(sp, " ")
            user_clean.append(v)
        recs = [f"{json.dumps(r.args, ensure_ascii=False)} {r.content}" for r in s.records if r.outcome != "failure"]
        self.pool = "\n".join(s.system + user_clean + recs)
        self.pool_l = re.sub(r"\s+", " ", self.pool).lower()
        self.pool_nums = {x for x in (_num(m) for m in re.findall(r"-?\d[\d,]*(?:\.\d+)?", self.pool)) if x is not None}
        self.pool_tok = tokens(self.pool)

    def _mentions_target(self, args, user):
        """does the user's turn share words with the item this call acts on? The item is the text that earlier
        results show next to the call's id values (e.g. '#r1 ... reminder "wash the car"'), or the call's own text"""
        uw = R.content_words(user)
        if not uw:
            return False
        texts = []
        for v in args.values():
            if not isinstance(v, (str, int)) or str(v) == "":
                continue
            v = str(v)
            if len(v) >= 3 and not re.fullmatch(r"[A-Za-z]{0,3}\d{1,4}", v):
                texts.append(v)
                continue
            for r in self.sess.records:
                blob = f"{json.dumps(r.args, ensure_ascii=False)} {r.content}"
                for m in re.finditer(r"(?<![A-Za-z0-9])#?" + re.escape(v) + r"(?![0-9])", blob):
                    texts.append(blob[max(0, m.start() - 60): m.end() + 80])
        return any(uw & R.content_words(t) for t in texts)

    def check(self, name, args):
        """returns a Block or None"""
        c = self.contracts.get(name)
        if c is None or c.effect == "read":
            return None
        s = self.sess
        # intent: judged by what the user's turn is about, not by a verb list. A destructive/external call is fine
        # when the user's turn names the item it acts on (or confirms); it is blocked when the turn is only a
        # question, or never mentions the item and is no request at all
        if c.intent in ("explicit", "confirm"):
            sp = _speech(s.last_user, self.prev_assistant)
            if c.intent == "confirm" and sp != "confirm":
                return Block(name, "intent", "this action needs the user's explicit yes first")
            if sp != "confirm":
                u = s.last_user or ""
                asks = bool(R.QEND.search(u.strip()) or HYPO.search(u)) and not REQ.search(u)
                names_item = self._mentions_target(args, u)
                if asks and not names_item:
                    return Block(name, "intent", "the user only asked a question; ask before doing this")
                if asks and names_item and not DIRECTIVE.search(u):
                    return Block(name, "intent", "the user asked about this item, not for this action; ask first")
                if not asks and not names_item and not DIRECTIVE.search(u) and not REFER.search(u) and not _names_domain(name, u):
                    return Block(name, "intent", "the user did not ask for this action; ask before doing it")
        # duplicate of an earlier write whose result is unknown or succeeded (unless the user asks for it again)
        lu = (s.last_user or "").lower()
        again_words = bool(re.search(r"再|重新|重试|retry|again|once more|another", lu))
        names_args = any(isinstance(v, str) and len(v) >= 2 and v.lower() in lu for v in args.values())
        for i, r in enumerate(s.records):
            if r.tool == name and r.kind == "write" and _same_call(r.args, args):
                # naming the values asks for the call again only in a later user turn: in the turn that asked once,
                # a second identical send is a duplicate (public case call-03)
                again = again_words or (names_args and not r.current)
                later = s.records[i + 1:]
                # a later successful write by another tool (a delete, a cancel) may have undone it
                undone = any(q.kind == "write" and q.ok and q.tool != name for q in later)
                # a later successful lookup means it was checked before retrying (verify, then retry)
                verified = any(q.kind == "read" and q.outcome in ("success", "notfound") for q in later)
                unclear = bool(UNKNOWN.search(r.content or "")) or r.outcome in ("info", "pending")
                if unclear:
                    if not verified:
                        return Block(name, "duplicate", "an identical call got no clear result; look up whether it went through before retrying")
                elif r.outcome == "success" and not again and not undone:
                    return Block(name, "duplicate", "the same call already succeeded; do not send it twice")
        # after a yes to a confirmation question, the confirmed values bind the call (and count as evidence)
        confirmed = _speech(s.last_user, self.prev_assistant) == "confirm"
        if confirmed:
            asked_nums = {x for x in (_num(m) for m in re.findall(r"-?\d[\d,]*(?:\.\d+)?", self.prev_assistant)) if x is not None}
            asked_l = self.prev_assistant.lower()
            for p, rule in c.params.items():
                if p not in args or args[p] in (None, ""):
                    continue
                x = _num(args[p])
                if rule == "numeric" and asked_nums and x is not None and x not in asked_nums:
                    return Block(name, "confirmed", f"'{p}={args[p]}' differs from what the user just confirmed", p, args[p])
                if rule == "exact" and re.search(r"[A-Za-z]+-?\d", asked_l) and str(args[p]).lower() not in asked_l and str(args[p]).lower() in self.pool_l:
                    return Block(name, "confirmed", f"'{p}={args[p]}' differs from what the user just confirmed", p, args[p])
        # roles
        for rx in FROM_TO:
            m = rx.search(s.last_user or "")
            if m:
                a, b = m.group(1).lower(), m.group(2).lower()
                for p, v in args.items():
                    vv = str(v).lower()
                    if P_FROM.search(p) and vv in (a, b) and vv != a:
                        return Block(name, "roles", f"'{p}' should be {m.group(1)} (the user said from {m.group(1)} to {m.group(2)})", p, v)
                    if P_TO.search(p) and vv in (a, b) and vv != b:
                        return Block(name, "roles", f"'{p}' should be {m.group(2)} (the user said from {m.group(1)} to {m.group(2)})", p, v)
                break
        # provenance
        for p, rule in c.params.items():
            if p not in args or args[p] in (None, "") or rule == "free":
                continue
            v = args[p]
            vs = str(v).strip()
            if vs in self.stale:
                return Block(name, "provenance", f"'{p}={vs}' is a value the user corrected", p, v)
            if confirmed and vs.lower() in self.prev_assistant.lower():
                continue
            if rule == "exact" and vs.lower() not in self.pool_l:
                return Block(name, "provenance", f"'{p}={vs}' does not appear in the conversation or tool results", p, v)
            if rule == "numeric":
                x = _num(v)
                if x is not None and x not in self.pool_nums:
                    return Block(name, "provenance", f"'{p}={vs}' does not appear in the conversation or tool results", p, v)
            if rule == "temporal":
                d = tokens(vs)
                if d["date"] and not (d["date"] <= self.pool_tok["date"]) and not re.search(r"明天|后天|下周|tomorrow|next|今天|today", self.pool, re.I):
                    return Block(name, "provenance", f"'{p}={vs}' is a date nobody mentioned", p, v)
        return None

    def check_calls(self, tool_calls):
        out = []
        for tc in tool_calls or []:
            fn = tc.get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except Exception:
                args = {}
            b = self.check(fn.get("name") or "", args if isinstance(args, dict) else {})
            if b:
                out.append(b)
        return out
