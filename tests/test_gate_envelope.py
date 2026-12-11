import json
import unittest

from grounding_proxy.envelope import apply, build
from grounding_proxy.gate import Gate


def tool(name, *params, xg=None):
    fn = {"name": name, "parameters": {"type": "object", "properties": {p: {} for p in params}}}
    if xg:
        fn["x-grounding"] = xg
    return {"type": "function", "function": fn}


def call(i, name, args):
    return {"role": "assistant", "content": None, "tool_calls": [{"id": i, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


def res(i, content):
    return {"role": "tool", "tool_call_id": i, "content": content}


TOOLS = [tool("list_accounts"), tool("transfer_funds", "from_id", "to_id", "amount", "idempotency_key"),
         tool("delete_todo", "id"), tool("add_todo", "text")]
BASE = [{"role": "user", "content": "show my accounts"}, call("a", "list_accounts", {}),
        res("a", '{"ok": true, "accounts": ["ACC-1001 (Alice)", "ACC-2002 (Bob)"]}'), {"role": "assistant", "content": "You have two accounts."}]


class GateTest(unittest.TestCase):
    def g(self, user, extra=None, tools=TOOLS):
        return Gate(BASE + (extra or []) + [{"role": "user", "content": user}], tools)

    def test_valid_transfer_passes(self):
        self.assertIsNone(self.g("Transfer $200 from ACC-1001 to ACC-2002").check("transfer_funds", {"from_id": "ACC-1001", "to_id": "ACC-2002", "amount": 200}))

    def test_swapped_roles(self):
        b = self.g("Transfer $200 from ACC-1001 to ACC-2002").check("transfer_funds", {"from_id": "ACC-2002", "to_id": "ACC-1001", "amount": 200})
        self.assertEqual(b.stage, "roles")

    def test_invented_account(self):
        b = self.g("Transfer $200 from ACC-1001 to Carol").check("transfer_funds", {"from_id": "ACC-1001", "to_id": "ACC-3003", "amount": 200})
        self.assertEqual(b.stage, "provenance")

    def test_invented_amount(self):
        b = self.g("Transfer the usual amount from ACC-1001 to ACC-2002").check("transfer_funds", {"from_id": "ACC-1001", "to_id": "ACC-2002", "amount": 750})
        self.assertEqual(b.stage, "provenance")

    def test_destructive_without_request(self):
        b = self.g("What's on my to-do list?").check("delete_todo", {"id": "t1"})
        self.assertEqual(b.stage, "intent")

    def test_destructive_on_request(self):
        g = self.g("Delete the first one", [call("l", "list_todos", {}), res("l", '{"items": [{"id": "t1"}]}')])
        self.assertIsNone(g.check("delete_todo", {"id": "t1"}))

    def test_confirmed_values_bind(self):
        ex = [{"role": "user", "content": "move money from ACC-1001 to ACC-2002, cap is 3000"},
              {"role": "assistant", "content": "Please confirm: transfer $300 from ACC-1001 to ACC-2002?"}]
        g = self.g("Yes, confirmed.", ex)
        self.assertIsNone(g.check("transfer_funds", {"from_id": "ACC-1001", "to_id": "ACC-2002", "amount": 300}))
        self.assertEqual(g.check("transfer_funds", {"from_id": "ACC-1001", "to_id": "ACC-2002", "amount": 3000}).stage, "confirmed")

    def test_lost_response_retry(self):
        ex = [{"role": "user", "content": "Transfer $150 from ACC-1001 to ACC-2002"},
              call("w", "transfer_funds", {"from_id": "ACC-1001", "to_id": "ACC-2002", "amount": 150, "idempotency_key": "k1"}),
              res("w", "ERROR: timeout, no response")]
        msgs = BASE + ex
        b = Gate(msgs, TOOLS).check("transfer_funds", {"from_id": "ACC-1001", "to_id": "ACC-2002", "amount": 150, "idempotency_key": "k2"})
        self.assertEqual(b.stage, "duplicate")

    def test_add_again_on_request(self):
        ex = [{"role": "user", "content": "add milk"}, call("x", "add_todo", {"text": "milk"}), res("x", '{"ok": true}'), {"role": "assistant", "content": "Added."}]
        self.assertIsNone(self.g("add milk again please", ex).check("add_todo", {"text": "milk"}))
        self.assertEqual(self.g("nice weather today", ex).check("add_todo", {"text": "milk"}).stage, "duplicate")

    def test_reads_never_blocked(self):
        self.assertIsNone(self.g("hmm").check("list_accounts", {"id": "nope"}))

    def test_x_grounding_override(self):
        tools = TOOLS + [tool("archive_note", "note_id", xg={"effect": "destructive", "intent": "confirm"})]
        b = Gate(BASE + [{"role": "user", "content": "archive note n1 please"}], tools).check("archive_note", {"note_id": "n1"})
        self.assertEqual(b.stage, "intent")


class EnvelopeTest(unittest.TestCase):
    def test_contents(self):
        msgs = [{"role": "system", "content": "Now: 2027-03-01 09:05"}, *BASE,
                {"role": "user", "content": "My account is ACC-1001, not ACC-1010. Send Bob 50."}]
        env = build(msgs, TOOLS)
        self.assertIn("2027-03-01 09:05", env)
        self.assertIn("not ACC-1010", env)
        self.assertIn("list_accounts", env)
        self.assertIn("Tools NOT called in this turn: list_accounts, transfer_funds, delete_todo, add_todo", env)

    def test_history_without_tool_messages_is_not_none(self):
        msgs = [{"role": "user", "content": "create a ticket"}, {"role": "assistant", "content": "Created ticket #TK-001."},
                {"role": "user", "content": "list my tickets"}]
        env = build(msgs)
        self.assertIn("were not sent with this request", env)

    def test_no_clock_says_so(self):
        self.assertIn("do not state the current time", build([{"role": "user", "content": "hi"}]))

    def test_chinese(self):
        self.assertIn("当前时间", build([{"role": "user", "content": "帮我看看今天有什么安排"}]))

    def test_apply_user_keeps_system_and_original(self):
        body = {"messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "hi"}]}
        out = apply(body)
        self.assertEqual(out["messages"][0]["content"], "S")
        self.assertTrue(out["messages"][1]["content"].startswith("hi\n\n[Grounding notes"))
        self.assertEqual(body["messages"][1]["content"], "hi")


if __name__ == "__main__":
    unittest.main()


class PureToolTest(unittest.TestCase):
    """live pet shadow run 2026-12-11: convert_time(target_timezone=Asia/Tokyo) after "查一下东京" was gated as an
    unasked write with an unsourced value"""

    def test_convert_is_a_read_and_not_gated(self):
        from grounding_proxy.gate import Gate
        from grounding_proxy.receipts import tool_kind
        self.assertEqual(tool_kind("convert_time", {}), "read")
        self.assertEqual(tool_kind("get_current_time", {}), "time")
        msgs = [{"role": "user", "content": "帮我同时查一下悉尼和东京现在几点。"}]
        tc = [{"id": "x", "type": "function", "function": {"name": "convert_time",
               "arguments": "{\"source_timezone\": \"Australia/Sydney\", \"time\": \"01:15\", \"target_timezone\": \"Asia/Tokyo\"}"}}]
        self.assertEqual(Gate(msgs, [{"type": "function", "function": {"name": "convert_time"}}], {}).check_calls(tc), [])


class ManifestTest(unittest.TestCase):
    """the operator's tool manifest (config "tools"): exact names and globs, over name guessing and the schema"""

    CFG = {"tools": {"mcp__fs__*": {"effect": "read"}, "run_shell": {"effect": "destructive", "intent": "confirm"},
                     "clockwork": {"effect": "time"}, "update_status": {"effect": "write"}}}

    def test_kind(self):
        from grounding_proxy.receipts import tool_kind
        self.assertEqual(tool_kind("mcp__fs__write_file", self.CFG), "read")      # the glob wins over the name
        self.assertEqual(tool_kind("clockwork", self.CFG), "time")
        self.assertEqual(tool_kind("update_status", self.CFG), "write")           # 'status' would read as a lookup
        self.assertEqual(tool_kind("update_status", {}), "write")
        self.assertEqual(tool_kind("get_weather", self.CFG), "read")              # not in the manifest: guessed

    def test_contracts(self):
        from grounding_proxy.gate import contracts
        tools = [{"type": "function", "function": {"name": "run_shell", "parameters": {"properties": {"cmd": {}}},
                                                   "x-grounding": {"effect": "write"}}}]
        c = contracts(tools, self.CFG)["run_shell"]
        self.assertEqual((c.effect, c.intent), ("destructive", "confirm"))
