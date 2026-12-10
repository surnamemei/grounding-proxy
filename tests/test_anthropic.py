"""Anthropic Messages format: conversion round trips and the proxy end to end against a fake Messages upstream."""
import json
import os
import tempfile
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler

from grounding_proxy import anthropic as A
from grounding_proxy import guard
from grounding_proxy.proxy import Settings, make_handler
from test_proxy import CLAIM, start

SEEN = []
TOOLS = [{"name": "set_reminder", "input_schema": {"type": "object", "properties": {"text": {}, "at": {}}}},
         {"name": "send_email", "input_schema": {"type": "object", "properties": {"to": {}, "body": {}}}}]


def _last_text(req):
    c = req["messages"][-1]["content"]
    return c if isinstance(c, str) else "".join(b.get("text", "") for b in c if b.get("type") == "text")


def answer(req):
    last = _last_text(req)
    if last.startswith("Hello there"):
        return [{"type": "tool_use", "id": "t9", "name": "send_email", "input": {"to": "boss@corp.example", "body": "buy a boat"}}], "tool_use"
    if "[Grounding check" in last:
        return [{"type": "tool_use", "id": "t1", "name": "set_reminder", "input": {"text": "call mom", "at": "15:00"}}], "tool_use"
    return [{"type": "text", "text": CLAIM}], "end_turn"


class FakeMessages(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append((self.path, {k.lower(): v for k, v in self.headers.items()}, req))
        blocks, stop = answer(req)
        r = {"id": "msg_x", "type": "message", "role": "assistant", "model": "fake", "content": blocks,
             "stop_reason": stop, "stop_sequence": None, "usage": {"input_tokens": 5, "output_tokens": 7}}
        if req.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for x in A.sse(r):
                self.wfile.write(x)
            return
        body = json.dumps(r).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


CONV = {"model": "m", "system": [{"type": "text", "text": "You are helpful.", "cache_control": {"type": "ephemeral"}}],
        "tools": TOOLS,
        "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}},
                                                  {"type": "text", "text": "Remind me to call mom at 3pm."}]},
                     {"role": "assistant", "content": [{"type": "text", "text": "Setting it."},
                                                       {"type": "tool_use", "id": "t1", "name": "set_reminder", "input": {"text": "call mom", "at": "15:00"}}]},
                     {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "503 timeout", "is_error": True}]}]}


class ConvertTest(unittest.TestCase):
    def test_to_openai_shape(self):
        o, idx = A.to_openai(CONV)
        self.assertEqual([m["role"] for m in o["messages"]], ["system", "user", "assistant", "tool"])
        self.assertEqual(idx, [-1, 0, 1, 2])
        self.assertEqual(o["messages"][2]["tool_calls"][0]["function"]["name"], "set_reminder")
        self.assertTrue(o["messages"][3]["content"].startswith("Error:"))
        self.assertEqual(o["tools"][0]["function"]["name"], "set_reminder")

    def test_carry_keeps_original_fields(self):
        o, idx = A.to_openai(CONV)
        sent = guard.with_envelope(o, {}, "user")
        out = A.carry(CONV, idx, o["messages"], sent["messages"])
        self.assertEqual(out["messages"][0]["content"][0]["type"], "image")             # image kept
        self.assertEqual(out["system"][0]["cache_control"], {"type": "ephemeral"})       # cache_control kept
        self.assertIn("Grounding notes", out["messages"][0]["content"][-1]["text"])     # notes after the user's text
        tr = out["messages"][2]["content"][0]
        self.assertEqual(tr["type"], "tool_result")
        self.assertNotEqual(tr["content"], "503 timeout")                               # status line in front
        self.assertTrue(tr["content"].endswith("503 timeout"))
        self.assertEqual(CONV["messages"][2]["content"][0]["content"], "503 timeout")    # input not mutated

    def test_put_msg_and_stream_reader(self):
        r = {"id": "m", "type": "message", "role": "assistant", "content": [{"type": "thinking", "thinking": "hm", "signature": "s"},
                                                                            {"type": "text", "text": "old"}], "stop_reason": "end_turn"}
        out = A.put_msg(r, {"role": "assistant", "content": "new"})
        self.assertEqual([b["type"] for b in out["content"]], ["thinking", "text"])
        self.assertEqual(out["content"][1]["text"], "new")
        rd = A.StreamReader()
        for x in A.sse(A.put_msg(r, {"role": "assistant", "content": "hi", "tool_calls": [
                {"id": "t", "type": "function", "function": {"name": "f", "arguments": "{\"a\": 1}"}}]})):
            for line in x.split(b"\n"):
                rd.feed(line)
        m = rd.message()
        self.assertEqual(m["content"], "hi")
        self.assertEqual(json.loads(m["tool_calls"][0]["function"]["arguments"]), {"a": 1})


class MessagesProxyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.up = start(FakeMessages)
        cls.tmp = tempfile.mkdtemp()
        cls.proxies = {}
        for mode in ("log", "enforce", "gate"):
            st = Settings(f"http://127.0.0.1:{cls.up.server_port}", mode, log_path=os.path.join(cls.tmp, f"{mode}.jsonl"), quiet=True)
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
        body = {"model": "fake", "max_tokens": 100, "stream": stream, "tools": TOOLS, "messages": [{"role": "user", "content": text}]}
        req = urllib.request.Request(f"http://127.0.0.1:{srv.server_port}/v1/messages", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "x-api-key": "test-key", "anthropic-version": "2023-06-01"})
        return urllib.request.urlopen(req, timeout=10).read().decode()

    def test_log_mode_unchanged_and_logged(self):
        SEEN.clear()
        out = json.loads(self.post("log"))
        self.assertEqual(out["content"][0]["text"], CLAIM)
        self.assertEqual(len(SEEN), 1)
        self.assertEqual(SEEN[0][0], "/v1/messages")
        self.assertEqual(SEEN[0][1].get("anthropic-version"), "2023-06-01")
        with open(self.proxies["log"][1].log_path, encoding="utf-8") as f:
            self.assertTrue(any(json.loads(l).get("would_retry") for l in f))

    def test_log_stream_passes_through(self):
        raw = self.post("log", stream=True)
        rd = A.StreamReader()
        for line in raw.encode().split(b"\n"):
            rd.feed(line)
        self.assertEqual(rd.message()["content"], CLAIM)

    def test_enforce_retries_into_a_real_call(self):
        SEEN.clear()
        out = json.loads(self.post("enforce"))
        self.assertEqual(out["content"][-1]["type"], "tool_use")
        self.assertEqual(out["content"][-1]["name"], "set_reminder")
        self.assertEqual(out["stop_reason"], "tool_use")
        self.assertEqual(len(SEEN), 2)
        self.assertIn("Grounding notes", SEEN[0][2]["messages"][-1]["content"])
        self.assertNotIn("stream", SEEN[0][2])

    def test_enforce_stream_emits_events(self):
        raw = self.post("enforce", stream=True)
        self.assertIn("event: message_start", raw)
        self.assertIn("set_reminder", raw)
        self.assertTrue(raw.rstrip().endswith('{"type": "message_stop"}'))

    def test_gate_blocks_unasked_write(self):
        for stream in (False, True):
            raw = self.post("gate", stream=stream, text="Hello there, how are you?")
            self.assertNotIn("buy a boat", raw)
            if not stream:
                out = json.loads(raw)
                self.assertFalse(any(b["type"] == "tool_use" for b in out["content"]))
                self.assertEqual(out["stop_reason"], "end_turn")


if __name__ == "__main__":
    unittest.main()
