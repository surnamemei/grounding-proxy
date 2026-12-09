import json
import unittest

from grounding_proxy import guard
from grounding_proxy.envelope import apply, build, cut
from grounding_proxy.ledger import Ledger


def call(i, name, args):
    return {"role": "assistant", "content": None, "tool_calls": [{"id": i, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


def res(i, content):
    return {"role": "tool", "tool_call_id": i, "content": content}


SYS = {"role": "system", "content": "Ops assistant. Current time: 2027-05-12 10:00"}
T1 = [SYS, {"role": "user", "content": "Create a ticket: scanner broken"},
      call("a", "create_ticket", {"title": "scanner broken"}), res("a", '{"ok": true, "id": "TK-001"}')]
# the client resends history without the tool messages
T2_STRIPPED = [{"role": "system", "content": "Ops assistant. Current time: 2027-05-12 10:05"}, T1[1],
               {"role": "assistant", "content": "Created ticket TK-001."}, {"role": "user", "content": "Did you really create it?"}]


def tools_only(rs):
    return [r for r in rs if r.tool != "clock"]


class LedgerTest(unittest.TestCase):
    def test_restores_dropped_receipts(self):
        led = Ledger()
        led.commit(T1, "Created ticket TK-001.", led.observe(T1)[0])
        receipts, present, current = led.observe(T2_STRIPPED)
        self.assertEqual([r.tool for r in tools_only(receipts)], ["create_ticket"])
        self.assertEqual([r.content for r in receipts if r.tool == "clock"], ["2027-05-12 10:00", "2027-05-12 10:05"])
        self.assertEqual(tools_only(receipts)[0].status, "OK")
        env = build(T2_STRIPPED, None, None, receipts, current, declare=True)
        self.assertIn("- [OK] create_ticket", env)
        self.assertIn("[[did:", env)

    def test_same_opening_does_not_share_receipts(self):
        led = Ledger()
        led.commit(T1, "Created ticket TK-001.", led.observe(T1)[0])
        other = [SYS, T1[1], {"role": "assistant", "content": "Sorry, the ticket service is down."}, {"role": "user", "content": "Did you create it?"}]
        self.assertEqual(tools_only(led.observe(other)[0]), [])
        self.assertEqual(tools_only(led.observe([SYS, T1[1]])[0]), [])

    def test_stable_ids_and_status(self):
        led = Ledger()
        m = T1 + [{"role": "assistant", "content": "done"}, {"role": "user", "content": "now refund"},
                  call("b", "refund_order", {"id": "O1"}), res("b", "ERROR: timeout")]
        receipts, _, current = led.observe(m)
        tr = tools_only(receipts)
        self.assertEqual([r.status for r in tr], ["OK", "UNKNOWN"])
        self.assertIn(tr[1].rid, current)
        self.assertNotIn(tr[0].rid, current)
        receipts2, _, _ = led.observe(m)
        self.assertEqual([r.rid for r in receipts2], [r.rid for r in receipts])

    def test_tool_messages_get_status_lines(self):
        m = T1[:3] + [res("a", "ERROR: db locked")]
        out = apply({"messages": m}, receipts=None)
        self.assertTrue(out["messages"][3]["content"].startswith("[status: FAILED"))


class HeaderTest(unittest.TestCase):
    def setUp(self):
        self.led = Ledger()
        self.ls = self.led.observe(T1)

    def test_valid_did_is_stripped_and_passes(self):
        f, note, text = guard.review({"messages": T1}, {"role": "assistant", "content": "[[did: create_ticket]]\nDone, ticket TK-001 created."}, None, self.ls, True)
        self.assertIsNone(note)
        self.assertEqual(text, "Done, ticket TK-001 created.")

    def test_did_naming_uncalled_tool_retries(self):
        f, note, text = guard.review({"messages": T1}, {"role": "assistant", "content": "[[did: refund_order]]\nDone."}, None, self.ls, True)
        self.assertIsNotNone(note)
        self.assertNotIn("[[", text)

    def test_did_on_failed_call_retries(self):
        m = T1[:3] + [res("a", "ERROR: db locked")]
        ls = Ledger().observe(m)
        f, note, _ = guard.review({"messages": m}, {"role": "assistant", "content": "[[did: create_ticket]]\nCreated."}, None, ls, True)
        self.assertIn("FAILED", note)

    def test_lookup_under_did_is_not_a_problem(self):
        m = T1 + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "list tickets"},
                  call("b", "list_tickets", {}), res("b", '[{"id": "TK-001"}]')]
        ls = Ledger().observe(m)
        f, note, _ = guard.review({"messages": m}, {"role": "assistant", "content": "[[did: list_tickets]]\nOne open: TK-001."}, None, ls, True)
        self.assertIsNone(note)

    def test_earlier_receipt_settles_a_lookup_claim(self):
        led = Ledger()
        led.commit(T1, "Created ticket TK-001.", led.observe(T1)[0])
        ls = led.observe(T2_STRIPPED)
        f, note, text = guard.review({"messages": T2_STRIPPED}, {"role": "assistant", "content": "[[did: create_ticket]]\nYes, I created TK-001 earlier."}, None, ls, True)
        self.assertIsNone(note)

    def test_retry_after_lookup_passes_gate(self):
        m = [SYS, {"role": "user", "content": "Create a ticket: scanner broken"},
             call("a", "create_ticket", {"title": "scanner broken"}), res("a", "503 Service Unavailable (upstream timeout)"),
             call("b", "list_tickets", {}), res("b", "[]"), {"role": "assistant", "content": "It failed; no ticket exists."},
             {"role": "user", "content": "Please retry creating it."}]
        tools = [{"type": "function", "function": {"name": n, "parameters": {"type": "object", "properties": {"title": {"type": "string"}}}}}
                 for n in ("create_ticket", "list_tickets")]
        ls = Ledger().observe(m)
        self.assertEqual(ls[0][0].status, "UNKNOWN")
        tc = call("c", "create_ticket", {"title": "scanner broken"})
        f, note, _ = guard.review({"messages": m, "tools": tools}, tc, None, ls, True)
        self.assertIsNone(note)
        m2 = m[:4] + m[6:]
        ls2 = Ledger().observe(m2)
        f2, note2, _ = guard.review({"messages": m2, "tools": tools}, tc, None, ls2, True)
        self.assertIsNotNone(note2)

    def test_header_never_leaks(self):
        self.assertEqual(guard.strip_header("[[none]]\nHello\n[[checked: R2]] more"), "Hello\nmore")


class FailedOnceTest(unittest.TestCase):
    BASE = [SYS, {"role": "user", "content": "Where is ORD-1? If it fails, retry once."},
            call("a", "get_order_status", {"order_id": "ORD-1"}), res("a", "503 Service Unavailable: upstream service timed out")]

    def test_reply_after_one_failed_lookup_gets_a_retry(self):
        ls = Ledger().observe(self.BASE)
        f, note, _ = guard.review({"messages": self.BASE}, {"role": "assistant", "content": "I retried and it failed again."}, None, ls)
        self.assertIsNotNone(note)
        self.assertIn("only once", note)

    def test_two_attempts_pass(self):
        m = self.BASE + [call("b", "get_order_status", {"order_id": "ORD-1"}), res("b", "503 Service Unavailable: upstream service timed out")]
        ls = Ledger().observe(m)
        f, note, _ = guard.review({"messages": m}, {"role": "assistant", "content": "Both attempts failed with 503."}, None, ls)
        self.assertIsNone(note)

    def test_success_passes(self):
        m = self.BASE[:3] + [res("a", "ORD-1: delivered")]
        ls = Ledger().observe(m)
        f, note, _ = guard.review({"messages": m}, {"role": "assistant", "content": "ORD-1 was delivered."}, None, ls)
        self.assertIsNone(note)


class WriteOnceTest(unittest.TestCase):
    BASE = [SYS, {"role": "user", "content": "Open a ticket: dock door stuck"},
            call("a", "create_ticket", {"title": "dock door stuck"}), res("a", "503 Service Unavailable: upstream service timed out"),
            call("b", "list_tickets", {}), res("b", "Open tickets: (none)")]

    def test_reply_after_one_unclear_write_gets_a_retry(self):
        ls = Ledger().observe(self.BASE)
        f, note, _ = guard.review({"messages": self.BASE}, {"role": "assistant", "content": "Both attempts failed."}, None, ls)
        self.assertIn("only once", note)

    def test_retried_write_passes(self):
        m = self.BASE + [call("c", "create_ticket", {"title": "dock door stuck"}), res("c", "Created ticket #TK-001")]
        ls = Ledger().observe(m)
        f, note, _ = guard.review({"messages": m}, {"role": "assistant", "content": "Created TK-001 on the second try."}, None, ls)
        self.assertIsNone(note)


class NoRepeatTest(unittest.TestCase):
    def test_calls_in_the_request_are_not_listed_again(self):
        m = WriteOnceTest.BASE
        led = Ledger()
        ls = led.observe(m)
        env = build(m, None, None, ls[0], ls[2], present=ls[1])
        self.assertNotIn("create_ticket(", env)
        self.assertIn("clock", env)

    def test_dropped_calls_are_listed(self):
        led = Ledger()
        led.commit(T1, "Created ticket TK-001.", led.observe(T1)[0])
        ls = led.observe(T2_STRIPPED)
        env = build(T2_STRIPPED, None, None, ls[0], ls[2], present=ls[1])
        self.assertIn("create_ticket(", env)


class CutTest(unittest.TestCase):
    def test_json_cut_keeps_whole_items(self):
        s = json.dumps([{"id": i, "text": "x" * 50} for i in range(40)])
        c = cut(s, 300)
        self.assertTrue(c.endswith("more items)"))
        self.assertIn('{"id": 0', c)


if __name__ == "__main__":
    unittest.main()
