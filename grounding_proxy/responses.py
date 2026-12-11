"""OpenAI Responses format (POST /v1/responses), as used by Codex CLI and newer OpenAI clients.

Same approach as the Messages adapter: the request is read into the chat shape the checks use (to_openai), what the
proxy adds there is carried back into a copy of the original request (carry), and answers go the other way (msg_of,
put_msg). Function calls, custom (free-form) tool calls such as Codex's apply_patch, and built-in calls such as
local_shell_call are all read as tool calls; reasoning and other items pass through untouched.
"""
import copy
import json

CALL_TYPES = ("function_call", "custom_tool_call", "local_shell_call", "shell_call", "web_search_call", "file_search_call",
              "computer_call", "code_interpreter_call", "mcp_call")
OUT_TYPES = ("function_call_output", "custom_tool_call_output", "local_shell_call_output", "shell_call_output",
             "computer_call_output", "mcp_call_output")


def _text_of(c):
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    if isinstance(c, dict):
        c = [c]
    out = []
    for p in c:
        if isinstance(p, str):
            out.append(p)
        elif isinstance(p, dict):
            t = p.get("type")
            if t in ("input_text", "output_text", "text", "summary_text"):
                out.append(p.get("text") or "")
            elif t in ("input_image", "input_file", "refusal"):
                out.append(p.get("refusal") or "[" + t.split("_")[-1] + "]")
    return "\n".join(out)


def _call_of(it):
    """a Responses call item -> openai tool call"""
    t = it.get("type")
    cid = it.get("call_id") or it.get("id")
    if t == "function_call":
        name, args = it.get("name") or "", it.get("arguments") or "{}"
    elif t == "custom_tool_call":
        name, args = it.get("name") or "", json.dumps({"input": it.get("input") or ""}, ensure_ascii=False)
    elif t == "mcp_call":
        name, args = it.get("name") or "", it.get("arguments") or "{}"
    else:       # built-in tools: the call's own fields are its arguments
        name = t[:-5] if t.endswith("_call") else t
        args = json.dumps(it.get("action") or {k: v for k, v in it.items() if k not in ("type", "id", "call_id", "status")},
                          ensure_ascii=False)
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": args}}


def _output_text(it):
    o = it.get("output")
    if isinstance(o, (list, dict)):
        t = _text_of(o)
        return t if t else json.dumps(o, ensure_ascii=False)
    return "" if o is None else str(o)


def to_openai(r):
    """returns (openai-shaped body, idx): idx[k] = ("instructions", None) | ("input", i) for openai message k"""
    msgs, idx = [], []
    if r.get("instructions"):
        msgs.append({"role": "system", "content": _text_of(r["instructions"])})
        idx.append(("instructions", None))
    inp = r.get("input")
    if isinstance(inp, str):
        inp = [{"type": "message", "role": "user", "content": inp}]
    prev = None
    for i, it in enumerate(inp or []):
        if not isinstance(it, dict):
            continue
        t = it.get("type") or ("message" if it.get("role") else None)
        if t == "reasoning":
            continue
        if t == "message":
            role = it.get("role")
            role = "system" if role in ("system", "developer") else role
            if role not in ("system", "user", "assistant"):
                continue
            msgs.append({"role": role, "content": _text_of(it.get("content"))})
            idx.append(("input", i))
            prev = role
        elif t in CALL_TYPES:
            tc = _call_of(it)
            if prev in ("assistant", "call"):         # calls right after the assistant's text, or after other calls
                msgs[-1].setdefault("tool_calls", []).append(tc)
            else:
                msgs.append({"role": "assistant", "content": None, "tool_calls": [tc]})
                idx.append(("input", i))
            prev = "call"
            continue
        elif t in OUT_TYPES:
            out = _output_text(it)
            if isinstance(it.get("output"), dict) and it["output"].get("success") is False and not out.lower().startswith("error"):
                out = "Error: " + out
            msgs.append({"role": "tool", "tool_call_id": it.get("call_id"), "content": out})
            idx.append(("input", i))
            prev = "tool"
        else:
            prev = None
    o = {"model": r.get("model"), "messages": msgs, "stream": bool(r.get("stream"))}
    tools = []
    for t in r.get("tools") or []:
        if not isinstance(t, dict):
            continue
        if t.get("type") == "function" and t.get("name"):
            tools.append({"type": "function", "function": {"name": t["name"], "description": t.get("description") or "",
                                                           "parameters": t.get("parameters") or {}}})
        elif t.get("type") == "custom" and t.get("name"):
            tools.append({"type": "function", "function": {"name": t["name"], "description": t.get("description") or "", "parameters": {}}})
        elif t.get("type"):
            tools.append({"type": "function", "function": {"name": t["type"], "description": "", "parameters": {}}})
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


def carry(r, idx, old, new):
    """a copy of Responses request r with the additions that turned openai messages old into new"""
    out = copy.deepcopy(r)
    out.pop("stream", None)
    if isinstance(out.get("input"), str):
        out["input"] = [{"type": "message", "role": "user", "content": out["input"]}]
    items = out.get("input") or []
    if len(new) == len(old) + 1 and new and new[0].get("role") == "system" and not (old and old[0].get("role") == "system"):
        out["instructions"] = new[0].get("content") or ""
        new = new[1:]
    if len(new) != len(old):
        raise ValueError("message count changed")
    for k, (o, n) in enumerate(zip(old, new)):
        if o.get("content") == n.get("content"):
            continue
        where, i = idx[k]
        if where == "instructions":
            out["instructions"] = (out.get("instructions") or "") + _added(o.get("content"), n.get("content"))
            continue
        it = items[i]
        if o.get("role") == "tool":
            pre = _added(o.get("content"), n.get("content"), front=True)
            oc = it.get("output")
            if isinstance(oc, list):
                it["output"] = [{"type": "input_text", "text": pre.rstrip("\n")}] + oc
            elif isinstance(oc, dict):
                it["output"] = pre + json.dumps(oc, ensure_ascii=False)
            else:
                it["output"] = pre + ("" if oc is None else str(oc))
            continue
        add = _added(o.get("content"), n.get("content"))
        c = it.get("content")
        if isinstance(c, str) or c is None:
            it["content"] = (c + add) if c else add.lstrip()
        else:
            part = "output_text" if it.get("role") == "assistant" else "input_text"
            it["content"] = list(c) + [{"type": part, "text": add}]
    return out


def msg_of(resp):
    """Responses response -> openai assistant message"""
    m = {"role": "assistant", "content": ""}
    texts, tcs = [], []
    for it in resp.get("output") or []:
        if not isinstance(it, dict):
            continue
        if it.get("type") == "message":
            texts.append(_text_of(it.get("content")))
        elif it.get("type") in CALL_TYPES:
            tcs.append(_call_of(it))
    m["content"] = "".join(texts)
    if tcs:
        m["tool_calls"] = tcs
    return m


def put_msg(resp, m):
    """a copy of Responses response resp carrying openai message m: reasoning and other items stay, the message text is
    replaced, call items are kept when m still makes them (built from m when it makes new ones)"""
    resp = dict(resp)
    old = [it for it in resp.get("output") or [] if isinstance(it, dict)]
    keep = [it for it in old if it.get("type") not in ("message",) + CALL_TYPES]
    calls = {(it.get("call_id") or it.get("id")): it for it in old if it.get("type") in CALL_TYPES}
    first_msg = next((it for it in old if it.get("type") == "message"), None)
    out = list(keep)
    if m.get("content"):
        base = dict(first_msg) if first_msg else {"type": "message", "id": "msg_gp", "role": "assistant", "status": "completed"}
        base["content"] = [{"type": "output_text", "text": m["content"], "annotations": []}]
        out.append(base)
    for tc in m.get("tool_calls") or []:
        if tc.get("id") in calls:
            out.append(calls[tc["id"]])
        else:
            fn = tc.get("function") or {}
            out.append({"type": "function_call", "id": "fc_" + str(tc.get("id")), "call_id": tc.get("id"),
                        "name": fn.get("name"), "arguments": fn.get("arguments") or "{}", "status": "completed"})
    resp["output"] = out
    resp["output_text"] = m.get("content") or ""
    resp["status"] = "completed"
    return resp


def sse(resp):
    """a finished Responses response as the event stream a streaming client expects"""
    out, n = [], [0]

    def ev(t, d):
        d = dict(type=t, sequence_number=n[0], **d)
        n[0] += 1
        out.append(b"event: " + t.encode() + b"\ndata: " + json.dumps(d, ensure_ascii=False).encode("utf-8") + b"\n\n")

    ev("response.created", {"response": dict(resp, output=[], status="in_progress")})
    ev("response.in_progress", {"response": dict(resp, output=[], status="in_progress")})
    for i, it in enumerate(resp.get("output") or []):
        t = it.get("type")
        if t == "message":
            ev("response.output_item.added", {"output_index": i, "item": dict(it, content=[], status="in_progress")})
            for j, p in enumerate(it.get("content") or []):
                ev("response.content_part.added", {"item_id": it.get("id"), "output_index": i, "content_index": j,
                                                   "part": dict(p, text="") if "text" in p else p})
                if p.get("type") == "output_text":
                    ev("response.output_text.delta", {"item_id": it.get("id"), "output_index": i, "content_index": j, "delta": p.get("text") or ""})
                    ev("response.output_text.done", {"item_id": it.get("id"), "output_index": i, "content_index": j, "text": p.get("text") or ""})
                ev("response.content_part.done", {"item_id": it.get("id"), "output_index": i, "content_index": j, "part": p})
        elif t == "function_call":
            ev("response.output_item.added", {"output_index": i, "item": dict(it, arguments="", status="in_progress")})
            ev("response.function_call_arguments.delta", {"item_id": it.get("id"), "output_index": i, "delta": it.get("arguments") or ""})
            ev("response.function_call_arguments.done", {"item_id": it.get("id"), "output_index": i, "arguments": it.get("arguments") or ""})
        else:
            ev("response.output_item.added", {"output_index": i, "item": it})
        ev("response.output_item.done", {"output_index": i, "item": it})
    ev("response.completed", {"response": resp})
    return out


class StreamReader:
    """collects the finished response from a Responses event stream (response.completed carries it whole; finished
    items are kept as a fallback for streams that end without it)"""

    def __init__(self):
        self.final, self.items = None, {}

    def feed(self, line):
        s = line.strip()
        if not s.startswith(b"data:"):
            return
        try:
            d = json.loads(s[5:])
        except Exception:
            return
        t = d.get("type")
        if t in ("response.completed", "response.incomplete") and isinstance(d.get("response"), dict):
            self.final = d["response"]
        elif t == "response.output_item.done" and isinstance(d.get("item"), dict):
            self.items[d.get("output_index", len(self.items))] = d["item"]

    def response(self):
        if self.final is not None and self.final.get("output"):
            return self.final
        return {"output": [self.items[k] for k in sorted(self.items)]}

    def message(self):
        return msg_of(self.response())
