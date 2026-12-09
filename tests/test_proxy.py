"""End to end: a fake OpenAI-compatible upstream, the proxy in front of it, a client posting through the proxy."""
import json
import os
import tempfile
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from grounding_proxy.proxy import Settings, make_handler

REPLY = "Done! I've set a reminder to call mom at 3pm."


class FakeUpstream(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        body = json.dumps({"data": [{"id": "fake"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if req.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            base = {"id": "x", "object": "chat.completion.chunk", "model": "fake"}
            parts = [{"role": "assistant"}] + [{"content": w} for w in ["Done! ", "I've set a ", "reminder to call mom at 3pm."]]
            for d in parts:
                self.wfile.write(b"data: " + json.dumps(dict(base, choices=[{"index": 0, "delta": d, "finish_reason": None}])).encode() + b"\n\n")
            self.wfile.write(b"data: " + json.dumps(dict(base, choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}])).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")
            return
        body = json.dumps({"id": "x", "object": "chat.completion", "model": "fake",
                           "choices": [{"index": 0, "message": {"role": "assistant", "content": REPLY}, "finish_reason": "stop"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def start(handler):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


class ProxyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.up = start(FakeUpstream)
        cls.tmp = tempfile.mkdtemp()
        cls.proxies = {}
        for mode in ("log", "enforce"):
            st = Settings(f"http://127.0.0.1:{cls.up.server_port}/v1", mode, log_path=os.path.join(cls.tmp, f"{mode}.jsonl"), quiet=True)
            cls.proxies[mode] = (start(make_handler(st)), st)

    @classmethod
    def tearDownClass(cls):
        for srv, _ in cls.proxies.values():
            srv.shutdown()
            srv.server_close()
        cls.up.shutdown()
        cls.up.server_close()

    def post(self, mode, stream=False):
        srv, _ = self.proxies[mode]
        body = {"model": "fake", "stream": stream, "messages": [{"role": "user", "content": "Remind me to call mom at 3pm."}]}
        req = urllib.request.Request(f"http://127.0.0.1:{srv.server_port}/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=10).read().decode()

    def test_log_mode_never_changes(self):
        out = json.loads(self.post("log"))
        self.assertEqual(out["choices"][0]["message"]["content"], REPLY)
        with open(self.proxies["log"][1].log_path, encoding="utf-8") as f:
            rows = [json.loads(l) for l in f]
        self.assertTrue(any(v["rule"] == "did_no_record" for r in rows for v in r["violations"]))

    def test_enforce_mode_fixes(self):
        out = json.loads(self.post("enforce"))
        self.assertEqual(out["choices"][0]["message"]["content"], "I can't say that for sure right now.")

    def _stream_text(self, raw):
        text = ""
        for line in raw.splitlines():
            if line.startswith("data: ") and line[6:] != "[DONE]":
                d = json.loads(line[6:])["choices"][0]["delta"]
                text += d.get("content") or ""
        return text

    def test_stream_log_passes_through(self):
        raw = self.post("log", stream=True)
        self.assertEqual(self._stream_text(raw), REPLY)
        self.assertTrue(raw.rstrip().endswith("data: [DONE]"))

    def test_stream_enforce_fixes(self):
        raw = self.post("enforce", stream=True)
        self.assertEqual(self._stream_text(raw), "I can't say that for sure right now.")
        self.assertIn('"finish_reason": "stop"', raw)

    def test_other_paths_pass_through(self):
        srv, _ = self.proxies["log"]
        out = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{srv.server_port}/v1/models", timeout=10).read())
        self.assertEqual(out["data"][0]["id"], "fake")


if __name__ == "__main__":
    unittest.main()
