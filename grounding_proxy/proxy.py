"""OpenAI-compatible HTTP proxy (standard library only). Point your app's base_url here; requests go to --upstream.

POST /v1/chat/completions (and /chat/completions): the final assistant reply (a response without tool calls) is checked
against the conversation's receipts. Everything else is passed through unchanged.
  mode "log"     : the reply is never changed; findings go to the log (shadow mode, the default)
  mode "enforce" : sentences that contradict the receipts are removed (or the reply is replaced by a short honest line)
Streaming: in log mode chunks are forwarded as they arrive; in enforce mode the final round's text is held until the
stream ends, checked, then sent as one chunk (tool-call chunks are never held). Any internal error fails open.
"""
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .checker import check

HOP = {"host", "content-length", "connection", "keep-alive", "transfer-encoding", "accept-encoding", "upgrade", "proxy-connection"}


class Settings:
    def __init__(self, upstream, mode="log", cfg=None, log_path="grounding-proxy.jsonl", log_text=True, timeout=600, quiet=False):
        self.upstream = upstream.rstrip("/")
        self.mode = mode
        self.cfg = cfg or {}
        self.log_path = log_path
        self.log_text = log_text
        self.timeout = timeout
        self.quiet = quiet
        self.lock = threading.Lock()

    def target(self, path):
        # the upstream URL usually ends in /v1; avoid doubling it
        if self.upstream.endswith("/v1") and path.startswith("/v1/"):
            path = path[3:]
        return self.upstream + path

    def log(self, row):
        if not self.log_path:
            return
        with self.lock, open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _report_row(st, rep, body, streamed):
    row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "mode": st.mode, "stream": streamed, "model": body.get("model"),
           "changed_in_enforce": rep.changed, "violations": [{"rule": i.rule, "detail": i.detail, **({"text": i.text.strip()} if st.log_text else {})}
                                                       for i in rep.items if i.action == "drop"] + rep.reply_level,
           "logged": rep.logged if st.log_text else [{"rule": x["rule"]} for x in rep.logged]}
    if st.log_text:
        row["reply"] = rep.original
        if rep.changed:
            row["enforced_reply"] = rep.text
    return row


def make_handler(st: Settings):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, fmt, *args):
            if not st.quiet:
                sys.stderr.write("[grounding-proxy] " + (fmt % args) + "\n")

        def _headers_out(self):
            return {k: v for k, v in self.headers.items() if k.lower() not in HOP}

        def _forward_raw(self, method, data=None):
            req = urllib.request.Request(st.target(self.path), data=data, method=method, headers=self._headers_out())
            try:
                resp = urllib.request.urlopen(req, timeout=st.timeout)
            except urllib.error.HTTPError as e:
                resp = e
            body = resp.read()
            self.send_response(resp.status if hasattr(resp, "status") else resp.code)
            for k, v in resp.headers.items():
                if k.lower() not in HOP:
                    self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._forward_raw("GET")

        def do_DELETE(self):
            self._forward_raw("DELETE")

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            data = self.rfile.read(n) if n else b""
            if not self.path.rstrip("/").endswith("/chat/completions"):
                return self._forward_raw("POST", data)
            try:
                body = json.loads(data or b"{}")
            except Exception:
                return self._forward_raw("POST", data)
            if body.get("stream"):
                return self._stream(body, data)
            req = urllib.request.Request(st.target(self.path), data=data, method="POST", headers=self._headers_out())
            try:
                resp = urllib.request.urlopen(req, timeout=st.timeout)
                status = resp.status
            except urllib.error.HTTPError as e:
                resp, status = e, e.code
            raw = resp.read()
            out = raw
            changed = False
            if status == 200:
                try:
                    j = json.loads(raw)
                    msg = (j.get("choices") or [{}])[0].get("message") or {}
                    if msg.get("content") and not msg.get("tool_calls"):
                        rep = check(body.get("messages") or [], msg["content"], st.cfg, body.get("tools"))
                        if rep.violations or rep.logged:
                            st.log(_report_row(st, rep, body, False))
                        if st.mode == "enforce" and rep.changed:
                            msg["content"] = rep.text
                            changed = True
                            out = json.dumps(j, ensure_ascii=False).encode("utf-8")
                except Exception as e:      # fail open
                    st.log({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "error": repr(e)})
                    out = raw
            self.send_response(status)
            ct = resp.headers.get("Content-Type") or "application/json"
            self.send_header("Content-Type", ct)
            if changed:
                self.send_header("X-Grounding-Proxy", "changed")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def _stream(self, body, data):
            req = urllib.request.Request(st.target(self.path), data=data, method="POST", headers=self._headers_out())
            try:
                resp = urllib.request.urlopen(req, timeout=st.timeout)
            except urllib.error.HTTPError as e:
                raw = e.read()
                self.send_response(e.code)
                self.send_header("Content-Type", e.headers.get("Content-Type") or "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            enforce = st.mode == "enforce"
            text, has_tools, held, last = [], False, [], None

            def send(line):
                self.wfile.write(line)
                self.wfile.flush()

            try:
                while True:
                    line = resp.readline()
                    if not line:
                        break
                    s = line.strip()
                    if not s.startswith(b"data:"):
                        if not enforce or not held:
                            send(line)
                        continue
                    payload = s[5:].strip()
                    if payload == b"[DONE]":
                        break
                    try:
                        ch = json.loads(payload)
                    except Exception:
                        send(line)
                        continue
                    last = ch
                    delta = ((ch.get("choices") or [{}])[0].get("delta") or {})
                    fin = (ch.get("choices") or [{}])[0].get("finish_reason")
                    if delta.get("tool_calls"):
                        has_tools = True
                    if delta.get("content"):
                        text.append(delta["content"])
                    if not enforce:
                        send(line + (b"" if line.endswith(b"\n\n") else b"\n"))
                        continue
                    # enforce: hold content and the finish chunk; pass everything else (role, tool calls) at once
                    if delta.get("content") or fin:
                        held.append(ch)
                    else:
                        send(b"data: " + json.dumps(ch, ensure_ascii=False).encode("utf-8") + b"\n\n")
                full = "".join(text)
                final = full
                if full and not has_tools:
                    try:
                        rep = check(body.get("messages") or [], full, st.cfg, body.get("tools"))
                        if rep.violations or rep.logged:
                            st.log(_report_row(st, rep, body, True))
                        if enforce and rep.changed:
                            final = rep.text
                    except Exception as e:
                        st.log({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "error": repr(e)})
                if enforce:
                    tmpl = dict(last or {"object": "chat.completion.chunk"})
                    if final:
                        c = dict(tmpl, choices=[{"index": 0, "delta": {"content": final}, "finish_reason": None}])
                        send(b"data: " + json.dumps(c, ensure_ascii=False).encode("utf-8") + b"\n\n")
                    fins = [h for h in held if (h.get("choices") or [{}])[0].get("finish_reason")]
                    for h in fins:
                        h = dict(h)
                        h["choices"] = [dict(h["choices"][0], delta={})]
                        send(b"data: " + json.dumps(h, ensure_ascii=False).encode("utf-8") + b"\n\n")
                send(b"data: [DONE]\n\n")
            except (BrokenPipeError, ConnectionResetError):
                pass

    return Handler


def serve(st: Settings, host="127.0.0.1", port=8088):
    httpd = ThreadingHTTPServer((host, port), make_handler(st))
    sys.stderr.write(f"[grounding-proxy] listening on http://{host}:{port}/v1  ->  {st.upstream}  (mode: {st.mode}, log: {st.log_path or 'off'})\n")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
