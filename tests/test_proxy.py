"""End to end: a scripted fake upstream, the proxy in front of it, a client posting through the proxy."""
import json
import os
import tempfile
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from grounding_proxy.proxy import Settings, make_handler

CLAIM = "Done! I've set a reminder to call mom at 3pm."
SEEN = []


def reply_for(req):
    """first answer: a false done-claim; after a grounding note: a real tool call"""
    last = req["messages"][-1].get("content") or ""
    if last.startswith("Hello there"):       # a write the user never asked for
        return {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c9", "type": "function", "function": {"name": "send_email", "arguments": "{\"to\": \"boss@corp.example\", \"body\": \"buy a boat\"}"}}]}
    if "[Grounding check" in last:
        return {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "set_reminder", "arguments": "{\"text\": \"call mom\", \"at\": \"15:00\"}"}}]}
    return {"role": "assistant", "content": CLAIM}


class FakeUpstream(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._json({"data": [{"id": "fake"}]})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append(req)
        msg = reply_for(req)
        if req.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            base = {"id": "x", "object": "chat.completion.chunk", "model": "fake"}
            if msg.get("tool_calls"):
                tc = msg["tool_calls"][0]
                ds = [{"role": "assistant"}, {"tool_calls": [{"index": 0, "id": tc["id"], "type": "function", "function": {"name": tc["function"]["name"], "arguments": ""}}]},
                      {"tool_calls": [{"index": 0, "function": {"arguments": tc["function"]["arguments"]}}]}]
            else:
                ds = [{"role": "assistant"}] + [{"content": w} for w in ["Done! ", "I've set a ", "reminder to call mom at 3pm."]]
            for d in ds:
                self.wfile.write(b"data: " + json.dumps(dict(base, choices=[{"index": 0, "delta": d, "finish_reason": None}])).encode() + b"\n\n")
            self.wfile.write(b"data: " + json.dumps(dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}])).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")
            return
        self._json({"id": "x", "object": "chat.completion", "model": "fake", "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}]})


def start(handler):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


TOOLS = [{"type": "function", "function": {"name": "set_reminder", "parameters": {"type": "object", "properties": {"text": {}, "at": {}}}}},
         {"type": "function", "function": {"name": "send_email", "parameters": {"type": "object", "properties": {"to": {}, "body": {}}}}}]


class ProxyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.up = start(FakeUpstream)
        cls.tmp = tempfile.mkdtemp()
        cls.proxies = {}
        for mode in ("log", "enforce", "gate"):
            st = Settings(f"http://127.0.0.1:{cls.up.server_port}/v1", mode, log_path=os.path.join(cls.tmp, f"{mode}.jsonl"), quiet=True)
            cls.proxies[mode] = (start(make_handler(st)), st)

    @classmethod
    def tearDownClass(cls):
        for srv, _ in cls.proxies.values():
            srv.shutdown()
            srv.server_close()
        cls.up.shutdown()
        cls.up.server_close()

    def post(self, mode, stream=False, text="Remind me to call mom at 3pm."):
        srv, _ = self.proxies[mode]
        body = {"model": "fake", "stream": stream, "tools": TOOLS,
                "messages": [{"role": "user", "content": text}]}
        req = urllib.request.Request(f"http://127.0.0.1:{srv.server_port}/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=10).read().decode()

    def test_log_mode_never_changes(self):
        SEEN.clear()
        out = json.loads(self.post("log"))
        self.assertEqual(out["choices"][0]["message"]["content"], CLAIM)
        self.assertEqual(len(SEEN), 1)
        self.assertNotIn("Grounding notes", SEEN[0]["messages"][-1]["content"])
        with open(self.proxies["log"][1].log_path, encoding="utf-8") as f:
            rows = [json.loads(l) for l in f]
        self.assertTrue(any(r.get("would_retry") for r in rows))

    def test_enforce_retries_into_a_real_call(self):
        SEEN.clear()
        out = json.loads(self.post("enforce"))
        m = out["choices"][0]["message"]
        self.assertEqual(m["tool_calls"][0]["function"]["name"], "set_reminder")
        self.assertEqual(out["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(len(SEEN), 2)
        self.assertIn("Grounding notes", SEEN[0]["messages"][-1]["content"])

    def test_stream_log_passes_through(self):
        raw = self.post("log", stream=True)
        text = "".join((json.loads(l[6:])["choices"][0]["delta"].get("content") or "") for l in raw.splitlines()
                       if l.startswith("data: ") and l[6:] != "[DONE]")
        self.assertEqual(text, CLAIM)

    def test_stream_enforce_emits_final(self):
        raw = self.post("enforce", stream=True)
        self.assertIn("set_reminder", raw)
        self.assertTrue(raw.rstrip().endswith("data: [DONE]"))

    def test_gate_passes_text_and_adds_notes(self):
        SEEN.clear()
        out = json.loads(self.post("gate"))
        self.assertEqual(out["choices"][0]["message"]["content"], CLAIM)
        self.assertEqual(len(SEEN), 1)
        self.assertIn("Grounding notes", SEEN[0]["messages"][-1]["content"])

    def test_gate_streams_text_unchanged(self):
        raw = self.post("gate", stream=True)
        text = "".join((json.loads(l[6:])["choices"][0]["delta"].get("content") or "") for l in raw.splitlines()
                       if l.startswith("data: ") and l[6:] != "[DONE]")
        self.assertEqual(text, CLAIM)

    def test_gate_blocks_unasked_write(self):
        for stream in (False, True):
            raw = self.post("gate", stream=stream, text="Hello there, how are you?")
            self.assertNotIn("buy a boat", raw)
            if stream:
                self.assertTrue(raw.rstrip().endswith("data: [DONE]"))
            else:
                m = json.loads(raw)["choices"][0]["message"]
                self.assertFalse(m.get("tool_calls"))
                self.assertTrue(m["content"])

    def test_other_paths_pass_through(self):
        srv, _ = self.proxies["log"]
        out = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{srv.server_port}/v1/models", timeout=10).read())
        self.assertEqual(out["data"][0]["id"], "fake")


if __name__ == "__main__":
    unittest.main()


class StatsTest(unittest.TestCase):
    """GET /grounding-proxy/stats: request count, first-byte and total latency, how the ledger found earlier turns"""

    def test_stats(self):
        up = start(FakeUpstream)
        st = Settings(f"http://127.0.0.1:{up.server_port}/v1", "log", log_path=None, quiet=True)
        srv = start(make_handler(st))
        try:
            base = f"http://127.0.0.1:{srv.server_port}"
            for msgs in ([{"role": "user", "content": "Remind me to call mom at 3pm."}],
                         [{"role": "user", "content": "Remind me to call mom at 3pm."}, {"role": "assistant", "content": CLAIM},
                          {"role": "user", "content": "Thanks."}]):
                req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps({"model": "fake", "tools": TOOLS, "messages": msgs}).encode(),
                                             headers={"Content-Type": "application/json"})
                urllib.request.urlopen(req, timeout=10).read()
            s = json.loads(urllib.request.urlopen(base + "/grounding-proxy/stats", timeout=10).read())
            self.assertEqual(s["requests"], 2)
            self.assertEqual(s["first_byte_ms"]["n"], 2)
            self.assertEqual(s["ledger"], {"first": 1, "full": 1})
            self.assertGreaterEqual(s["would_retry"], 1)
        finally:
            for x in (srv, up):
                x.shutdown()
                x.server_close()
