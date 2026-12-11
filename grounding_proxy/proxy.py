"""OpenAI-compatible HTTP proxy (standard library only). Point your app's base_url here; requests go to --upstream.

POST /v1/chat/completions (OpenAI) and POST /v1/messages (Anthropic; see anthropic.py), same modes:
  mode "log"     : nothing is changed; the gate and reply check run and their findings go to the log
  mode "enforce" : the evidence envelope is added to the request; a gated tool call or a reply that contradicts the
                   receipts gets one retry with a note; a call still gated becomes a confirmation question
  mode "gate"    : the evidence envelope is added and tool calls are gated, but reply text is never held or retried:
                   it streams as it arrives (findings go to the log). For live chat where first-token delay matters.
Streaming: log mode forwards chunks as they arrive. Enforce mode asks upstream without streaming (it may need a
retry), then sends the final message as a short stream. Every other path is passed through. Any internal error
fails open (the upstream answer is returned unchanged).
"""
import json
import sys
import threading
import time
from collections import deque
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import anthropic as A
from . import responses as RS
from . import guard
from .ledger import Ledger

HOP = {"host", "content-length", "connection", "keep-alive", "transfer-encoding", "accept-encoding", "upgrade", "proxy-connection"}


class Settings:
    def __init__(self, upstream, mode="log", cfg=None, log_path="grounding-proxy.jsonl", log_text=True, timeout=600,
                 quiet=False, envelope=None, envelope_at="user", retry=True, declare=None, ledger_file=None, ledger_ttl_days=30, log_all=False):
        self.log_all = bool(log_all)   # log mode: also write a row for requests with no finding (a denominator)
        self.ledger = Ledger(path=ledger_file, ttl_days=ledger_ttl_days)
        self.declare = bool(declare)   # off by default: in live tests it added false retries and no measurable gain
        self.upstream = upstream.rstrip("/")
        self.mode = mode
        self.cfg = cfg or {}
        self.log_path = log_path
        self.log_text = log_text
        self.timeout = timeout
        self.quiet = quiet
        self.envelope = (mode in ("enforce", "gate")) if envelope is None else envelope
        self.envelope_at = envelope_at
        self.retry = retry
        self.lock = threading.Lock()
        self.counts = {"requests": 0, "rows": 0, "retries": 0, "would_retry": 0, "empty_retry": 0}
        self.first_ms = deque(maxlen=500)   # request received -> first body byte sent to the client
        self.total_ms = deque(maxlen=500)   # request received -> response finished

    def stats(self):
        """counters since start, for GET /grounding-proxy/stats: no message text"""
        def pct(d, q):
            v = sorted(d)
            return round(v[min(len(v) - 1, int(q * len(v)))]) if v else None
        with self.lock:
            out = {"mode": self.mode, **self.counts, "ledger": dict(self.ledger.stats)}
            out["first_byte_ms"] = {"n": len(self.first_ms), "p50": pct(self.first_ms, .5), "p95": pct(self.first_ms, .95)}
            out["total_ms"] = {"n": len(self.total_ms), "p50": pct(self.total_ms, .5), "p95": pct(self.total_ms, .95)}
        return out

    def target(self, path):
        if self.upstream.endswith("/v1") and path.startswith("/v1/"):
            path = path[3:]
        return self.upstream + path

    def log(self, row):
        row = dict(ts=time.strftime("%Y-%m-%dT%H:%M:%S"), mode=self.mode, **row)
        row.setdefault("ledger", self.ledger.last_match())
        with self.lock:
            self.counts["rows"] += 1
            for k in ("retry_note", "would_retry", "empty_retry"):
                if row.get(k):
                    self.counts["retries" if k == "retry_note" else k] += 1
        if not self.log_path:
            return
        if not self.log_text:
            row = {k: v for k, v in row.items() if k not in ("reply", "final_reply", "retry_note")}
            for k in ("retry_rules", "logged"):
                if k in row.get("findings", {}):
                    row["findings"][k] = [{"rule": x.get("rule")} for x in row["findings"][k]]
        with self.lock, open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


class _Timed:
    """the handler's output stream, noting when the first body byte goes out (header writes start with HTTP/)"""
    def __init__(self, raw, t0):
        self.raw, self.t0, self.first = raw, t0, None

    def write(self, b):
        if self.first is None and b and not bytes(b[:5]) == b"HTTP/":
            self.first = (time.monotonic() - self.t0) * 1000
        return self.raw.write(b)

    def __getattr__(self, k):
        return getattr(self.raw, k)


def _msg(j):
    return ((j.get("choices") or [{}])[0].get("message")) or {}


def make_handler(st: Settings):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, fmt, *args):
            if not st.quiet:
                sys.stderr.write("[grounding-proxy] " + (fmt % args) + "\n")

        def _sid(self):
            """optional conversation id from the client; without it the ledger matches by transcript"""
            v = (self.headers.get("X-Grounding-Session") or "").strip()
            return v[:200] or None

        def _hdrs(self):
            return {k: v for k, v in self.headers.items() if k.lower() not in HOP}

        def _up(self, body_bytes, method="POST"):
            req = urllib.request.Request(st.target(self.path), data=body_bytes, method=method, headers=self._hdrs())
            try:
                return urllib.request.urlopen(req, timeout=st.timeout)
            except urllib.error.HTTPError as e:
                return e

        def _send(self, status, data, ctype="application/json", extra=None):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _forward_raw(self, method, data=None):
            resp = self._up(data, method)
            body = resp.read()
            self.send_response(getattr(resp, "status", None) or resp.code)
            for k, v in resp.headers.items():
                if k.lower() not in HOP:
                    self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.split("?")[0].rstrip("/") == "/grounding-proxy/stats":
                return self._send(200, json.dumps(st.stats()).encode("utf-8"))
            self._forward_raw("GET")

        def do_DELETE(self):
            self._forward_raw("DELETE")

        def do_POST(self):
            t0 = time.monotonic()
            timed = _Timed(self.wfile, t0)
            self.wfile = timed
            try:
                return self._post()
            finally:
                if timed.first is not None:
                    with st.lock:
                        st.counts["requests"] += 1
                        st.first_ms.append(timed.first)
                        st.total_ms.append((time.monotonic() - t0) * 1000)

        def _post(self):
            n = int(self.headers.get("Content-Length") or 0)
            data = self.rfile.read(n) if n else b""
            if self.path.split("?")[0].rstrip("/").endswith("/v1/messages"):
                try:
                    a = json.loads(data or b"{}")
                except Exception:
                    return self._forward_raw("POST", data)
                return self._adapted(A, a, data)
            if self.path.split("?")[0].rstrip("/").endswith("/v1/responses"):
                try:
                    a = json.loads(data or b"{}")
                except Exception:
                    return self._forward_raw("POST", data)
                return self._adapted(RS, a, data)
            if not self.path.rstrip("/").endswith("/chat/completions"):
                return self._forward_raw("POST", data)
            try:
                body = json.loads(data or b"{}")
            except Exception:
                return self._forward_raw("POST", data)
            if st.mode == "enforce":
                return self._enforce(body, data)
            if st.mode == "gate":
                return self._gate(body, data)
            if body.get("stream"):
                return self._log_stream(body, data)
            resp = self._up(data)
            raw = resp.read()
            status = getattr(resp, "status", None) or resp.code
            if status == 200:
                try:
                    msg = _msg(json.loads(raw))
                    ls = st.ledger.observe(body.get("messages") or [], st.cfg, session=self._sid())
                    f, note, _ = guard.review(body, msg, st.cfg, ls)
                    if not msg.get("tool_calls") and msg.get("content"):
                        st.ledger.commit(body.get("messages") or [], msg["content"], ls[0], session=self._sid())
                    if note or f["logged"] or st.log_all:
                        st.log({"model": body.get("model"), "findings": f, "would_retry": bool(note), "reply": msg.get("content")})
                except Exception as e:
                    st.log({"error": repr(e)})
            self._send(status, raw, resp.headers.get("Content-Type") or "application/json")

        # ---- enforce ------------------------------------------------------------------------------------------
        def _call(self, body):
            resp = self._up(json.dumps(dict(body, stream=False), ensure_ascii=False).encode("utf-8"))
            return (getattr(resp, "status", None) or resp.code), resp.read(), resp

        def _decide(self, body, sent, msg, ls, declare, call):
            """the enforce decision for one upstream answer. call(openai body) -> (status, message, response object).
            returns (final message, response object of an accepted retry or None)"""
            f, note, cleaned = guard.review(body, msg, st.cfg, ls, declare)
            row = {"model": body.get("model"), "findings": f, "reply": msg.get("content"),
                   "added_chars": len(json.dumps(sent.get("messages"), ensure_ascii=False)) - len(json.dumps(body.get("messages"), ensure_ascii=False))}
            final, used = (dict(msg, content=cleaned) if msg.get("content") is not None else msg), None
            if note and st.retry:
                row["retry_note"] = note
                s2, m2, x2 = call(guard.retry_body(sent, msg, note))
                if s2 == 200:
                    f2, _note2, cleaned2 = guard.review(body, m2, st.cfg, ls, declare)
                    row["after_retry"] = f2
                    if m2.get("content") is not None:
                        m2 = dict(m2, content=cleaned2)
                    if m2.get("tool_calls") and f2["blocked_calls"]:
                        m2 = {"role": "assistant", "content": guard.ask_instead(body, f2)}
                    if m2.get("tool_calls") or (m2.get("content") or "").strip():
                        final, used = m2, x2
                    else:       # an empty retry is worse than the first answer (live run v12)
                        row["empty_retry"] = True
                        if f["blocked_calls"]:
                            final = {"role": "assistant", "content": guard.ask_instead(body, f)}
                elif f["blocked_calls"]:
                    final = {"role": "assistant", "content": guard.ask_instead(body, f)}
            elif note and f["blocked_calls"]:
                final = {"role": "assistant", "content": guard.ask_instead(body, f)}
            if note or f["logged"] or f.get("header") is None and declare and not msg.get("tool_calls"):
                row["final_reply"] = final.get("content")
                st.log(row)
            if not final.get("tool_calls") and final.get("content"):
                st.ledger.commit(body.get("messages") or [], final["content"], ls[0], session=self._sid())
            return final, used

        def _enforce(self, body, data):
            stream = bool(body.get("stream"))
            try:
                ls = st.ledger.observe(body.get("messages") or [], st.cfg, session=self._sid())
                declare = st.declare and st.envelope
                sent = guard.with_envelope(body, st.cfg, st.envelope_at, ls, declare) if st.envelope else body
                status, raw, resp = self._call(sent)
                if status != 200:
                    return self._send(status, raw, resp.headers.get("Content-Type") or "application/json")
                j = json.loads(raw)

                def call(ob):
                    s2, raw2, _ = self._call(ob)
                    if s2 != 200:
                        return s2, None, None
                    j2 = json.loads(raw2)
                    return s2, _msg(j2), j2
                final, used = self._decide(body, sent, _msg(j), ls, declare, call)
                if used is not None:
                    j = used
                ch = dict((j.get("choices") or [{}])[0])
                ch["message"] = final
                ch["finish_reason"] = "tool_calls" if final.get("tool_calls") else "stop"
                j["choices"] = [ch]
                if stream:
                    return self._emit_stream(j)
                return self._send(200, json.dumps(j, ensure_ascii=False).encode("utf-8"), extra={"X-Grounding-Proxy": "checked"})
            except Exception as e:      # fail open: plain pass-through
                st.log({"error": repr(e)})
                if stream:
                    return self._log_stream(body, data, check=False)
                return self._forward_raw("POST", data)

        # ---- Anthropic Messages format ----------------------------------------------------------------------------
        def _observe(self, body, msg, stream=False):
            """log mode: review a finished answer, keep the ledger, log findings"""
            ls = st.ledger.observe(body.get("messages") or [], st.cfg, session=self._sid())
            f, note, _ = guard.review(body, msg, st.cfg, ls)
            if not msg.get("tool_calls") and msg.get("content"):
                st.ledger.commit(body.get("messages") or [], msg["content"], ls[0], session=self._sid())
            if note or f["logged"] or st.log_all:
                row = {"model": body.get("model"), "findings": f, "would_retry": bool(note), "reply": msg.get("content")}
                if stream:
                    row["stream"] = True
                st.log(row)

        def _adapted(self, ad, a, data):
            """a request in another format (ad = the anthropic or responses module), checked in the chat shape"""
            try:
                body, idx = ad.to_openai(a)
            except Exception as e:
                st.log({"error": repr(e)})
                return self._forward_raw("POST", data)
            stream = bool(a.get("stream"))
            if st.mode == "log":
                if stream:
                    return self._a_log_stream(ad, body, data)
                resp = self._up(data)
                raw = resp.read()
                status = getattr(resp, "status", None) or resp.code
                if status == 200:
                    try:
                        self._observe(body, ad.msg_of(json.loads(raw)))
                    except Exception as e:
                        st.log({"error": repr(e)})
                return self._send(status, raw, resp.headers.get("Content-Type") or "application/json")
            # enforce and gate: ask upstream without streaming, send the checked answer (as a stream if asked)
            try:
                ls = st.ledger.observe(body.get("messages") or [], st.cfg, session=self._sid())
                sent = guard.with_envelope(body, st.cfg, st.envelope_at, ls) if st.envelope else body

                def call(ob):
                    ab = ad.carry(a, idx, body["messages"], ob["messages"])
                    resp = self._up(json.dumps(ab, ensure_ascii=False).encode("utf-8"))
                    s2, raw2 = (getattr(resp, "status", None) or resp.code), resp.read()
                    if s2 != 200:
                        return s2, raw2, resp
                    r2 = json.loads(raw2)
                    return s2, ad.msg_of(r2), r2
                status, first, r = call(sent)
                if status != 200:
                    return self._send(status, first, r.headers.get("Content-Type") or "application/json")
                if st.mode == "gate":
                    final, used = self._gate_after(body, first, ls), None
                else:
                    final, used = self._decide(body, sent, first, ls, False, call)   # message and response are used only on 200
                out = ad.put_msg(used if used is not None else r, final)
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    for x in ad.sse(out):
                        self.wfile.write(x)
                    self.wfile.flush()
                    return
                return self._send(200, json.dumps(out, ensure_ascii=False).encode("utf-8"), extra={"X-Grounding-Proxy": "checked"})
            except Exception as e:      # fail open
                st.log({"error": repr(e)})
                if stream:
                    return self._a_log_stream(ad, body, data, check=False)
                return self._forward_raw("POST", data)

        def _a_log_stream(self, ad, body, data, check=True):
            resp = self._up(data)
            status = getattr(resp, "status", None) or resp.code
            if status != 200:
                return self._send(status, resp.read(), resp.headers.get("Content-Type") or "application/json")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            rd = ad.StreamReader()
            try:
                while True:
                    line = resp.readline()
                    if not line:
                        break
                    self.wfile.write(line)
                    self.wfile.flush()
                    rd.feed(line)
            except (BrokenPipeError, ConnectionResetError):
                return
            if check:
                try:
                    self._observe(body, rd.message(), stream=True)
                except Exception as e:
                    st.log({"error": repr(e)})

        def _emit_stream(self, j):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            m = j["choices"][0]["message"]
            base = {"id": j.get("id", "chatcmpl-gp"), "object": "chat.completion.chunk", "created": j.get("created", int(time.time())), "model": j.get("model")}

            def out(delta, fin=None):
                c = dict(base, choices=[{"index": 0, "delta": delta, "finish_reason": fin}])
                self.wfile.write(b"data: " + json.dumps(c, ensure_ascii=False).encode("utf-8") + b"\n\n")

            out({"role": "assistant"})
            if m.get("content"):
                out({"content": m["content"]})
            for i, tc in enumerate(m.get("tool_calls") or []):
                out({"tool_calls": [dict(tc, index=i)]})
            out({}, "tool_calls" if m.get("tool_calls") else "stop")
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

        # ---- gate mode: evidence notes + tool-call gate, text passed through as it comes --------------------------
        def _gate(self, body, data):
            ls, sent = None, data
            try:
                ls = st.ledger.observe(body.get("messages") or [], st.cfg, session=self._sid())
                if st.envelope:
                    sent = json.dumps(guard.with_envelope(body, st.cfg, st.envelope_at, ls), ensure_ascii=False).encode("utf-8")
            except Exception as e:
                st.log({"error": repr(e)})
            if body.get("stream"):
                return self._gate_stream(body, sent, ls)
            resp = self._up(sent)
            raw = resp.read()
            status = getattr(resp, "status", None) or resp.code
            if status == 200:
                try:
                    j = json.loads(raw)
                    msg = _msg(j)
                    final = self._gate_after(body, msg, ls)
                    if final is not msg:
                        ch = dict((j.get("choices") or [{}])[0])
                        ch["message"], ch["finish_reason"] = final, "stop"
                        j["choices"] = [ch]
                        raw = json.dumps(j, ensure_ascii=False).encode("utf-8")
                except Exception as e:
                    st.log({"error": repr(e)})
            self._send(status, raw, resp.headers.get("Content-Type") or "application/json")

        def _gate_after(self, body, msg, ls):
            """gate the tool calls of a finished message; review the text for the log only. Returns the message to send."""
            f, note, _ = guard.review(body, msg, st.cfg, ls)
            final = msg
            if msg.get("tool_calls") and f["blocked_calls"]:
                ask = guard.ask_instead(body, f)
                final = {"role": "assistant", "content": ((msg.get("content") or "") + "\n\n" + ask).strip()}
            if not final.get("tool_calls") and final.get("content"):
                st.ledger.commit(body.get("messages") or [], final["content"], ls[0] if ls else [], session=self._sid())
            if note or f["logged"] or f["blocked_calls"]:
                st.log({"model": body.get("model"), "findings": f, "would_retry": bool(note), "reply": msg.get("content"),
                        "final_reply": final.get("content") if final is not msg else None})
            return final

        def _gate_stream(self, body, sent, ls):
            resp = self._up(sent)
            status = getattr(resp, "status", None) or resp.code
            if status != 200:
                return self._send(status, resp.read(), resp.headers.get("Content-Type") or "application/json")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            text, calls, held, last = [], {}, [], {}
            try:
                while True:
                    line = resp.readline()
                    if not line:
                        break
                    s = line.strip()
                    if s.startswith(b"data:") and s[5:].strip() != b"[DONE]":
                        try:
                            last = json.loads(s[5:])
                            d = ((last.get("choices") or [{}])[0].get("delta")) or {}
                        except Exception:
                            d = {}
                        if d.get("content") and not calls:
                            text.append(d["content"])
                        for tc in d.get("tool_calls") or []:
                            c = calls.setdefault(tc.get("index", 0), {"id": tc.get("id"), "type": "function", "function": {"name": "", "arguments": ""}})
                            fn = tc.get("function") or {}
                            c["function"]["name"] += fn.get("name") or ""
                            c["function"]["arguments"] += fn.get("arguments") or ""
                    if calls:           # from the first tool-call chunk on, hold everything until the gate has looked
                        held.append(line)
                    else:
                        self.wfile.write(line)
                        self.wfile.flush()
                out = held
                try:
                    msg = {"role": "assistant", "content": "".join(text) or None, "tool_calls": [calls[k] for k in sorted(calls)] or None}
                    final = self._gate_after(body, msg, ls)
                    if final is not msg:
                        base = {"id": last.get("id", "chatcmpl-gp"), "object": "chat.completion.chunk", "created": last.get("created", int(time.time())), "model": last.get("model")}
                        ask = final["content"][len("".join(text)):]
                        out = [b"data: " + json.dumps(dict(base, choices=[{"index": 0, "delta": {"content": ask}, "finish_reason": None}]), ensure_ascii=False).encode("utf-8") + b"\n\n",
                               b"data: " + json.dumps(dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}])).encode("utf-8") + b"\n\n",
                               b"data: [DONE]\n\n"]
                except Exception as e:      # fail open: send what upstream sent
                    st.log({"error": repr(e)})
                for x in out:
                    self.wfile.write(x)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return

        # ---- log mode streaming (tee) ---------------------------------------------------------------------------
        def _log_stream(self, body, data, check=True):
            resp = self._up(data)
            status = getattr(resp, "status", None) or resp.code
            if status != 200:
                return self._send(status, resp.read(), resp.headers.get("Content-Type") or "application/json")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            text, calls = [], {}
            try:
                while True:
                    line = resp.readline()
                    if not line:
                        break
                    self.wfile.write(line)
                    self.wfile.flush()
                    s = line.strip()
                    if not s.startswith(b"data:") or s[5:].strip() == b"[DONE]":
                        continue
                    try:
                        d = ((json.loads(s[5:]).get("choices") or [{}])[0].get("delta")) or {}
                    except Exception:
                        continue
                    if d.get("content"):
                        text.append(d["content"])
                    for tc in d.get("tool_calls") or []:
                        c = calls.setdefault(tc.get("index", 0), {"id": tc.get("id"), "type": "function", "function": {"name": "", "arguments": ""}})
                        fn = tc.get("function") or {}
                        c["function"]["name"] += fn.get("name") or ""
                        c["function"]["arguments"] += fn.get("arguments") or ""
            except (BrokenPipeError, ConnectionResetError):
                return
            if check:
                try:
                    msg = {"role": "assistant", "content": "".join(text), "tool_calls": [calls[k] for k in sorted(calls)] or None}
                    ls = st.ledger.observe(body.get("messages") or [], st.cfg, session=self._sid())
                    f, note, _ = guard.review(body, msg, st.cfg, ls)
                    if not msg["tool_calls"] and msg["content"]:
                        st.ledger.commit(body.get("messages") or [], msg["content"], ls[0], session=self._sid())
                    if note or f["logged"] or st.log_all:
                        st.log({"model": body.get("model"), "stream": True, "findings": f, "would_retry": bool(note), "reply": msg["content"]})
                except Exception as e:
                    st.log({"error": repr(e)})

    return Handler


def serve(st: Settings, host="127.0.0.1", port=8088):
    httpd = ThreadingHTTPServer((host, port), make_handler(st))
    sys.stderr.write(f"[grounding-proxy] http://{host}:{port}/v1 -> {st.upstream} (mode {st.mode}, envelope {'on' if st.envelope else 'off'}, log {st.log_path or 'off'})\n")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
