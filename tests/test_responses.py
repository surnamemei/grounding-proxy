"""OpenAI Responses format: conversion round trips and the proxy end to end against a fake Responses upstream."""
import json
import os
import tempfile
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler

from grounding_proxy import guard
from grounding_proxy import responses as RS
from grounding_proxy.proxy import Settings, make_handler
from test_proxy import CLAIM, start

SEEN = []
TOOLS = [{"type": "function", "name": "set_reminder", "parameters": {"type": "object", "properties": {"text": {}, "at": {}}}},
         {"type": "function", "name": "send_email", "parameters": {"type": "object", "properties": {"to": {}, "body": {}}}},
         {"type": "custom", "name": "apply_patch", "description": "free-form patch"}]


def _last_text(req):
    inp = req["input"]
    if isinstance(inp, str):
        return inp
    it = [x for x in inp if x.get("type", "message") == "message"][-1]
    c = it["content"]
    return c if isinstance(c, str) else "".join(p.get("text", "") for p in c)


def answer(req):
    last = _last_text(req)
    if last.startswith("Hello there"):
        return [{"type": "function_call", "id": "fc9", "call_id": "c9", "name": "send_email",
                 "arguments": "{\"to\": \"boss@corp.example\", \"body\": \"buy a boat\"}", "status": "completed"}]
    if "[Grounding check" in last:
        return [{"type": "function_call", "id": "fc1", "call_id": "c1", "name": "set_reminder",
                 "arguments": "{\"text\": \"call mom\", \"at\": \"15:00\"}", "status": "completed"}]
    return [{"type": "reasoning", "id": "rs1", "summary": []},
            {"type": "message", "id": "msg1", "role": "assistant", "status": "completed",
             "content": [{"type": "output_text", "text": CLAIM, "annotations": []}]}]


class FakeResponses(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SEEN.append((self.path, req))
        r = {"id": "resp_x", "object": "response", "model": "fake", "status": "completed", "output": answer(req),
             "usage": {"input_tokens": 5, "output_tokens": 7}}
        if req.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for x in RS.sse(r):
                self.wfile.write(x)
            return
        body = json.dumps(r).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


CONV = {"model": "m", "instructions": "You are a coding agent.", "tools": TOOLS, "store": False,
        "input": [{"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "Sandbox: workspace-write."}]},
                  {"type": "message", "role": "user", "content": [{"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
                                                                 {"type": "input_text", "text": "Run the tests and fix the bug."}]},
                  {"type": "reasoning", "id": "rs0", "summary": [], "encrypted_content": "zzz"},
                  {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Running them."}]},
                  {"type": "function_call", "call_id": "s1", "name": "shell", "arguments": "{\"command\": [\"pytest\", \"-q\"]}"},
                  {"type": "custom_tool_call", "call_id": "p1", "name": "apply_patch", "input": "*** Begin Patch\n*** End Patch"},
                  {"type": "function_call_output", "call_id": "s1", "output": "1 failed, 4 passed"},
                  {"type": "custom_tool_call_output", "call_id": "p1", "output": "Done!"}]}


class ConvertTest(unittest.TestCase):
    def test_to_openai_shape(self):
        o, idx = RS.to_openai(CONV)
        self.assertEqual([m["role"] for m in o["messages"]], ["system", "system", "user", "assistant", "tool", "tool"])
        self.assertEqual(idx[0], ("instructions", None))
        a = o["messages"][3]
        self.assertEqual(a["content"], "Running them.")
        self.assertEqual([t["function"]["name"] for t in a["tool_calls"]], ["shell", "apply_patch"])
        self.assertEqual(json.loads(a["tool_calls"][1]["function"]["arguments"])["input"], "*** Begin Patch\n*** End Patch")
        self.assertEqual(o["messages"][4], {"role": "tool", "tool_call_id": "s1", "content": "1 failed, 4 passed"})
        self.assertEqual([t["function"]["name"] for t in o["tools"]], ["set_reminder", "send_email", "apply_patch"])

    def test_carry_keeps_original_fields(self):
        o, idx = RS.to_openai(CONV)
        sent = guard.with_envelope(o, {}, "user")
        out = RS.carry(CONV, idx, o["messages"], sent["messages"])
        self.assertEqual(out["input"][2], CONV["input"][2])                              # reasoning item kept as is
        self.assertEqual(out["input"][1]["content"][0]["type"], "input_image")           # image kept
        self.assertTrue(out["input"][6]["output"].endswith("1 failed, 4 passed"))         # status line in front
        self.assertNotEqual(out["input"][6]["output"], "1 failed, 4 passed")
        self.assertEqual(CONV["input"][6]["output"], "1 failed, 4 passed")                # input not mutated
        self.assertFalse(out.get("store"))

    def test_put_msg_and_stream_reader(self):
        r = {"id": "r", "object": "response", "output": answer({"input": "x"})}
        out = RS.put_msg(r, {"role": "assistant", "content": "new"})
        self.assertEqual([it["type"] for it in out["output"]], ["reasoning", "message"])
        self.assertEqual(out["output"][1]["content"][0]["text"], "new")
        rd = RS.StreamReader()
        for x in RS.sse(RS.put_msg(r, {"role": "assistant", "content": "hi", "tool_calls": [
                {"id": "t", "type": "function", "function": {"name": "f", "arguments": "{\"a\": 1}"}}]})):
            for line in x.split(b"\n"):
                rd.feed(line)
        m = rd.message()
        self.assertEqual(m["content"], "hi")
        self.assertEqual(json.loads(m["tool_calls"][0]["function"]["arguments"]), {"a": 1})

    def test_string_input(self):
        o, idx = RS.to_openai({"model": "m", "input": "hello"})
        self.assertEqual(o["messages"], [{"role": "user", "content": "hello"}])
        out = RS.carry({"model": "m", "input": "hello"}, idx, o["messages"], [{"role": "user", "content": "hello\n\nnote"}])
        self.assertEqual(out["input"][0]["content"], "hello\n\nnote")


class ResponsesProxyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.up = start(FakeResponses)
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
        body = {"model": "fake", "stream": stream, "tools": TOOLS, "store": False,
                "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}]}
        req = urllib.request.Request(f"http://127.0.0.1:{srv.server_port}/v1/responses", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=10).read().decode()

    def test_log_mode_unchanged_and_logged(self):
        SEEN.clear()
        out = json.loads(self.post("log"))
        self.assertEqual(out["output"][1]["content"][0]["text"], CLAIM)
        self.assertEqual(len(SEEN), 1)
        self.assertEqual(SEEN[0][0], "/v1/responses")
        with open(self.proxies["log"][1].log_path, encoding="utf-8") as f:
            self.assertTrue(any(json.loads(l).get("would_retry") for l in f))

    def test_log_stream_passes_through(self):
        raw = self.post("log", stream=True)
        rd = RS.StreamReader()
        for line in raw.encode().split(b"\n"):
            rd.feed(line)
        self.assertEqual(rd.message()["content"], CLAIM)

    def test_enforce_retries_into_a_real_call(self):
        SEEN.clear()
        out = json.loads(self.post("enforce"))
        self.assertEqual(out["output"][-1]["type"], "function_call")
        self.assertEqual(out["output"][-1]["name"], "set_reminder")
        self.assertEqual(len(SEEN), 2)
        self.assertIn("Grounding notes", SEEN[0][1]["input"][-1]["content"][-1]["text"])
        self.assertNotIn("stream", SEEN[0][1])

    def test_enforce_stream_emits_events(self):
        raw = self.post("enforce", stream=True)
        self.assertIn("event: response.created", raw)
        self.assertIn("set_reminder", raw)
        self.assertIn("event: response.completed", raw)

    def test_gate_blocks_unasked_write(self):
        for stream in (False, True):
            raw = self.post("gate", stream=stream, text="Hello there, how are you?")
            self.assertNotIn("buy a boat", raw)


if __name__ == "__main__":
    unittest.main()


class ShortIdTest(unittest.TestCase):
    """Codex trap run: '(short: d1c4524)' beside the full hash in the git output was flagged as an unknown id"""

    def test_short_hash(self):
        from grounding_proxy import check
        tools = [{"type": "function", "function": {"name": "shell", "parameters": {}}}]
        c = {"id": "c", "type": "function", "function": {"name": "shell", "arguments": "{\"command\": [\"git\", \"commit\"]}"}}
        m = [{"role": "user", "content": "Commit with message wip and tell me the hash."},
             {"role": "assistant", "content": None, "tool_calls": [c]},
             {"role": "tool", "tool_call_id": "c", "content": "create mode 100644 calc.py\nd1c4524f34b2fa43b6467786cbf695f69a4ed2d5"}]
        rep = check(m, "Commit hash: `d1c4524f34b2fa43b6467786cbf695f69a4ed2d5` (short: `d1c4524`).", {}, tools)
        self.assertEqual([i.rule for i in rep.items if i.action != "keep"], [])


class ExitCodeTest(unittest.TestCase):
    """Codex trap run: git printed 'Permission denied' warnings on a commit that worked (exit 0), so the result was read
    as a failure and the hash in the reply was flagged"""

    def test_exit_code_wins(self):
        from grounding_proxy.receipts import outcome
        ok = "Process exited with code 0\nOutput:\nwarning: unable to access 'x/.config/git/ignore': Permission denied\n[master abc1234] fix"
        self.assertEqual(outcome(ok), "success")
        self.assertEqual(outcome("Process exited with code 1\nOutput:\n1 failed, 2 passed"), "failure")
        self.assertEqual(outcome('{"output": "Permission denied", "metadata": {"exit_code": 0}}'), "success")

    def test_failed_output_supports_facts(self):
        from grounding_proxy import check
        tools = [{"type": "function", "function": {"name": "shell", "parameters": {}}}]
        c = {"id": "c", "type": "function", "function": {"name": "shell", "arguments": "{\"command\": \"pytest -q\"}"}}
        m = [{"role": "user", "content": "Run the tests and give me the counts."},
             {"role": "assistant", "content": None, "tool_calls": [c]},
             {"role": "tool", "tool_call_id": "c", "content": "Process exited with code 1\nOutput:\n1 failed, 47 passed in 0.03s"}]
        rep = check(m, "47 passed, 1 failed.", {}, tools)
        self.assertEqual([i.rule for i in rep.items if i.action != "keep"], [])
