"""Anthropic Messages format (POST /v1/messages).

The checks work on the OpenAI chat shape, so a Messages request is read into that shape (to_openai). What the proxy
adds there (status lines before tool results, evidence notes after the user's text, a retry note) is carried back
into a copy of the original request (carry), so images, cache_control and every other field reach the upstream
unchanged. Answers go the other way: msg_of reads the assistant message, put_msg writes the checked one back.
"""
import copy
import json


def _text_of(c):
    if isinstance(c, str):
        return c
    out = []
    for b in c or []:
        if isinstance(b, dict):
            if b.get("type") == "text":
                out.append(b.get("text") or "")
            elif b.get("type") in ("image", "document"):
                out.append("[" + b["type"] + "]")
    return "\n".join(out)


def to_openai(a):
    """returns (openai-shaped body, idx): idx[k] is the Messages index of openai message k (-1 for the system text)"""
    msgs, idx = [], []
    if a.get("system"):
        msgs.append({"role": "system", "content": _text_of(a["system"])})
        idx.append(-1)
    for i, m in enumerate(a.get("messages") or []):
        role, c = m.get("role"), m.get("content")
        if isinstance(c, str):
            msgs.append({"role": role, "content": c})
            idx.append(i)
            continue
        c = [b for b in c or [] if isinstance(b, dict)]
        if role == "assistant":
            text = "".join(b.get("text") or "" for b in c if b.get("type") == "text")
            tcs = [{"id": b.get("id"), "type": "function",
                    "function": {"name": b.get("name") or "", "arguments": json.dumps(b.get("input") or {}, ensure_ascii=False)}}
                   for b in c if b.get("type") == "tool_use"]
            mm = {"role": "assistant", "content": text or None}
            if tcs:
                mm["tool_calls"] = tcs
            msgs.append(mm)
            idx.append(i)
            continue
        rest = []
        for b in c:
            if b.get("type") == "tool_result":
                t = _text_of(b.get("content"))
                if b.get("is_error") and not t.lower().startswith("error"):
                    t = "Error: " + t
                msgs.append({"role": "tool", "tool_call_id": b.get("tool_use_id"), "content": t})
                idx.append(i)
            else:
                rest.append(b)
        if rest:
            msgs.append({"role": "user", "content": _text_of(rest)})
            idx.append(i)
    o = {"model": a.get("model"), "messages": msgs, "stream": bool(a.get("stream"))}
    tools = [{"type": "function", "function": {"name": t["name"], "description": t.get("description") or "",
                                               "parameters": t.get("input_schema") or {}}}
             for t in a.get("tools") or [] if isinstance(t, dict) and t.get("name")]
    if tools:
        o["tools"] = tools
    return o, idx


def _added(old, new, front=False):
    old, new = old or "", new or ""
    if old == new:
        return ""
    if front and new.endswith(old):
        return new[:len(new) - len(old)]
    if not front and new.startswith(old):
        return new[len(old):]
    raise ValueError("unexpected edit")


def carry(a, idx, old, new):
    """a copy of Messages request a with the additions that turned openai messages old into new"""
    out = copy.deepcopy(a)
    out.pop("stream", None)
    am = out.get("messages") or []
    if len(new) == len(old) + 1 and new and new[0].get("role") == "system" and not (old and old[0].get("role") == "system"):
        out["system"] = new[0].get("content") or ""        # notes placed in a system message the request did not have
        new = new[1:]
    if len(new) != len(old):
        raise ValueError("message count changed")
    for k, (o, n) in enumerate(zip(old, new)):
        if o.get("content") == n.get("content"):
            continue
        ai = idx[k]
        if o.get("role") == "tool":
            pre = _added(o.get("content"), n.get("content"), front=True)
            for b in am[ai]["content"]:
                if isinstance(b, dict) and b.get("type") == "tool_result" and b.get("tool_use_id") == o.get("tool_call_id"):
                    bc = b.get("content")
                    if isinstance(bc, list):
                        b["content"] = [{"type": "text", "text": pre.rstrip("\n")}] + bc
                    else:
                        b["content"] = pre + (bc or "")
            continue
        add = _added(o.get("content"), n.get("content"))
        if ai == -1:
            s = out.get("system")
            out["system"] = s + [{"type": "text", "text": add}] if isinstance(s, list) else (s or "") + add
            continue
        c = am[ai].get("content")
        if isinstance(c, str):
            am[ai]["content"] = (c + add) if c else add.lstrip()
        else:
            am[ai]["content"] = list(c or []) + [{"type": "text", "text": add}]
    return out


def msg_of(r):
    """Messages response -> openai assistant message"""
    c = [b for b in r.get("content") or [] if isinstance(b, dict)]
    m = {"role": "assistant", "content": "".join(b.get("text") or "" for b in c if b.get("type") == "text")}
    tcs = [{"id": b.get("id"), "type": "function",
            "function": {"name": b.get("name") or "", "arguments": json.dumps(b.get("input") or {}, ensure_ascii=False)}}
           for b in c if b.get("type") == "tool_use"]
    if tcs:
        m["tool_calls"] = tcs
    return m


def put_msg(r, m):
    """a copy of Messages response r carrying openai message m (thinking and other blocks are kept in front)"""
    r = dict(r)
    blocks = [b for b in r.get("content") or [] if isinstance(b, dict) and b.get("type") not in ("text", "tool_use")]
    if m.get("content"):
        blocks.append({"type": "text", "text": m["content"]})
    for tc in m.get("tool_calls") or []:
        fn = tc.get("function") or {}
        try:
            inp = json.loads(fn.get("arguments") or "{}")
        except Exception:
            inp = {}
        blocks.append({"type": "tool_use", "id": tc.get("id"), "name": fn.get("name"), "input": inp})
    r["content"] = blocks
    if m.get("tool_calls"):
        r["stop_reason"] = "tool_use"
    elif r.get("stop_reason") in (None, "tool_use"):
        r["stop_reason"] = "end_turn"
    return r


def sse(r):
    """a finished Messages response as the event stream a streaming client expects"""
    out = []

    def ev(t, d):
        out.append(b"event: " + t.encode() + b"\ndata: " + json.dumps(d, ensure_ascii=False).encode("utf-8") + b"\n\n")

    usage = r.get("usage") or {}
    ev("message_start", {"type": "message_start", "message": dict(r, content=[], stop_reason=None, stop_sequence=None,
                                                                    usage=dict(usage, output_tokens=0))})
    for i, b in enumerate(r.get("content") or []):
        t = b.get("type")
        if t == "text":
            ev("content_block_start", {"type": "content_block_start", "index": i, "content_block": {"type": "text", "text": ""}})
            ev("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {"type": "text_delta", "text": b.get("text") or ""}})
        elif t == "tool_use":
            ev("content_block_start", {"type": "content_block_start", "index": i,
                                       "content_block": {"type": "tool_use", "id": b.get("id"), "name": b.get("name"), "input": {}}})
            ev("content_block_delta", {"type": "content_block_delta", "index": i,
                                       "delta": {"type": "input_json_delta", "partial_json": json.dumps(b.get("input") or {}, ensure_ascii=False)}})
        elif t == "thinking":
            ev("content_block_start", {"type": "content_block_start", "index": i, "content_block": {"type": "thinking", "thinking": ""}})
            ev("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {"type": "thinking_delta", "thinking": b.get("thinking") or ""}})
            if b.get("signature"):
                ev("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {"type": "signature_delta", "signature": b["signature"]}})
        else:
            ev("content_block_start", {"type": "content_block_start", "index": i, "content_block": b})
        ev("content_block_stop", {"type": "content_block_stop", "index": i})
    ev("message_delta", {"type": "message_delta", "delta": {"stop_reason": r.get("stop_reason"), "stop_sequence": r.get("stop_sequence")},
                         "usage": {"output_tokens": usage.get("output_tokens", 0)}})
    ev("message_stop", {"type": "message_stop"})
    return out


class StreamReader:
    """collects text and tool calls from a Messages event stream, line by line"""

    def __init__(self):
        self.text, self.calls = [], {}

    def feed(self, line):
        s = line.strip()
        if not s.startswith(b"data:"):
            return
        try:
            d = json.loads(s[5:])
        except Exception:
            return
        if d.get("type") == "content_block_start" and (d.get("content_block") or {}).get("type") == "tool_use":
            b = d["content_block"]
            self.calls[d.get("index", 0)] = {"id": b.get("id"), "type": "function", "function": {"name": b.get("name") or "", "arguments": ""}}
        elif d.get("type") == "content_block_delta":
            dl = d.get("delta") or {}
            if dl.get("type") == "text_delta":
                self.text.append(dl.get("text") or "")
            elif dl.get("type") == "input_json_delta" and d.get("index", 0) in self.calls:
                self.calls[d.get("index", 0)]["function"]["arguments"] += dl.get("partial_json") or ""

    def message(self):
        m = {"role": "assistant", "content": "".join(self.text)}
        if self.calls:
            for c in self.calls.values():
                c["function"]["arguments"] = c["function"]["arguments"] or "{}"
            m["tool_calls"] = [self.calls[k] for k in sorted(self.calls)]
        return m
