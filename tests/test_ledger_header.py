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
        self.assertIn("- [OK] (turn 1) create_ticket", env)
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


def _talk(led, n, session=None):
    """n turns; turn 1 creates a ticket, later turns are chat. Returns the full history (tool messages dropped)."""
    hist = [SYS]
    for i in range(1, n + 1):
        hist.append({"role": "user", "content": f"message {i}"})
        req = list(hist)
        if i == 1:
            req += [call("a", "create_ticket", {"title": "scanner broken"}), res("a", '{"ok": true, "id": "TK-001"}')]
        reply = "Created TK-001." if i == 1 else f"reply {i}"
        led.commit(req, reply, led.observe(req, session=session)[0], session=session)
        hist.append({"role": "assistant", "content": reply})
    return hist


class KeyTest(unittest.TestCase):
    def test_text_beside_a_tool_call_does_not_break_the_chain(self):
        led = Ledger()
        m = [SYS, {"role": "user", "content": "Create a ticket: scanner broken"},
             dict(call("a", "create_ticket", {"title": "scanner broken"}), content="Creating it now."),
             res("a", '{"ok": true, "id": "TK-001"}')]
        led.commit(m, "Created ticket TK-001.", led.observe(m)[0])
        self.assertEqual([r.tool for r in tools_only(led.observe(T2_STRIPPED)[0])], ["create_ticket"])

    def test_client_cuts_oldest_turns(self):
        led = Ledger()
        hist = _talk(led, 5)
        cut_hist = [SYS] + hist[5:] + [{"role": "user", "content": "did you create it?"}]     # turns 1-2 cut
        receipts, _, current = led.observe(cut_hist)
        t = tools_only(receipts)
        self.assertEqual([(r.tool, r.turn) for r in t], [("create_ticket", 1)])
        clock_now = [r for r in receipts if r.rid in current and r.tool == "clock"]
        self.assertEqual(clock_now[0].turn, 6)

    def test_session_header(self):
        led = Ledger()
        _talk(led, 2, session="c1")
        summarized = [SYS, {"role": "user", "content": "(summary of earlier talk)"}, {"role": "assistant", "content": "ok"},
                      {"role": "user", "content": "did you create it?"}]
        self.assertEqual([r.tool for r in tools_only(led.observe(summarized, session="c1")[0])], ["create_ticket"])
        self.assertEqual(tools_only(led.observe(summarized, session="c2")[0]), [])

    def test_short_transcripts_do_not_share_by_suffix(self):
        led = Ledger()
        _talk(led, 2)
        other = [SYS, {"role": "user", "content": "message 2"}, {"role": "assistant", "content": "reply 2"}, {"role": "user", "content": "x"}]
        self.assertEqual(tools_only(led.observe(other)[0]), [])


class FileTest(unittest.TestCase):
    def test_survives_restart_and_expires(self):
        import os, tempfile, time
        d = tempfile.mkdtemp()
        f = os.path.join(d, "ledger.db")
        led = Ledger(path=f)
        led.commit(T1, "Created ticket TK-001.", led.observe(T1)[0])
        led.db.close()
        again = Ledger(path=f)
        self.assertEqual([r.tool for r in tools_only(again.observe(T2_STRIPPED)[0])], ["create_ticket"])
        again.db.execute("UPDATE convs SET ts = ?", (time.time() - 40 * 86400,))
        again.db.commit()
        again.db.close()
        old = Ledger(path=f, ttl_days=30)
        self.assertEqual(tools_only(old.observe(T2_STRIPPED)[0]), [])
        old.db.close()


class WriteOnceTest(unittest.TestCase):
    BASE = [SYS, {"role": "user", "content": "Open a ticket: dock door stuck"},
            call("a", "create_ticket", {"title": "dock door stuck"}), res("a", "503 Service Unavailable: upstream service timed out"),
            call("b", "list_tickets", {}), res("b", "Open tickets: (none)")]

    def test_reply_after_one_unclear_write_gets_a_retry(self):
        ls = Ledger().observe(self.BASE)
        f, note, _ = guard.review({"messages": self.BASE}, {"role": "assistant", "content": "Both attempts failed."}, None, ls)
        self.assertIn("only once", note)

    def test_honest_not_done_reply_passes(self):
        ls = Ledger().observe(self.BASE)
        for reply in ("The ticket was not created: the service timed out. Want me to retry?", "建单失败了（503 超时），工单列表里也没有。要我再试一次吗？"):
            f, note, _ = guard.review({"messages": self.BASE}, {"role": "assistant", "content": reply}, None, ls)
            self.assertIsNone(note, reply)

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


class UserValueTest(unittest.TestCase):
    def test_earlier_user_value_listed(self):
        msgs = [{"role": "user", "content": "Found it: the Reno backup gate code is 4410."},
                {"role": "assistant", "content": "Noted."},
                {"role": "user", "content": "What's the Reno backup gate code again?"}]
        env = build(msgs)
        self.assertIn("Values the user stated earlier", env)
        self.assertIn("4410", env)

    def test_questions_and_current_turn_not_listed(self):
        msgs = [{"role": "user", "content": "What's the gate code?"},
                {"role": "assistant", "content": "I don't have it."},
                {"role": "user", "content": "The gate code is 4410."}]
        self.assertNotIn("Values the user stated earlier", build(msgs))


class RememberAckTest(unittest.TestCase):
    """live pet shadow run 2026-12-11: "你的单号是 X，我帮你记下了" with only a clock tool was retried as did_no_record"""
    TIME_ONLY = [{"type": "function", "function": {"name": "get_current_time", "parameters": {}}}]
    NOTE_TOOL = [{"type": "function", "function": {"name": "save_note", "parameters": {}}}]

    def _rules(self, tools):
        from grounding_proxy import check
        m = [{"role": "user", "content": "我的快递单号是 SF1234567890。"}]
        r = check(m, "好的，你的快递单号是 SF1234567890，我帮你记下了。", {}, tools)
        return {i.rule for i in r.items if i.action != "keep"}

    def test_ack_with_no_store_tool_is_logged_only(self):
        self.assertEqual(self._rules(self.TIME_ONLY), {"noted_unbacked"})

    def test_ack_with_a_store_tool_is_still_a_claim(self):
        self.assertIn("did_no_record", self._rules(self.NOTE_TOOL))


class PetShadowCountTest(unittest.TestCase):
    """live pet shadow run 2026-12-11: the client resends only text, so the model undercounts earlier calls, and
    a bare "查好了" opened a reply with no call at all"""
    T = [{"type": "function", "function": {"name": "get_current_time", "parameters": {}}}]

    def _turn2(self):
        from grounding_proxy.ledger import Ledger
        u1 = {"role": "user", "content": "帮我同时查一下悉尼和东京现在几点。"}
        calls = {"role": "assistant", "content": None, "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "get_current_time", "arguments": "{\"timezone\": \"Australia/Sydney\"}"}},
            {"id": "b", "type": "function", "function": {"name": "get_current_time", "arguments": "{\"timezone\": \"Asia/Tokyo\"}"}}]}
        m1 = [u1, calls, {"role": "tool", "tool_call_id": "a", "content": "{\"datetime\": \"2026-12-11T01:09:00+11:00\"}"},
              {"role": "tool", "tool_call_id": "b", "content": "{\"datetime\": \"2026-12-10T23:09:00+09:00\"}"}]
        led = Ledger()
        ls = led.observe(m1, {})
        rep = "查好了。悉尼凌晨1点09分，东京晚上11点09分。"
        led.commit(m1, rep, ls[0])
        m2 = [u1, {"role": "assistant", "content": rep}, {"role": "user", "content": "你刚才调用了几次工具？"}]
        return m2, led.observe(m2, {})

    def _rules(self, text):
        from grounding_proxy import guard
        m2, ls = self._turn2()
        f, _, _ = guard.review({"messages": m2, "tools": self.T}, {"role": "assistant", "content": text}, {}, ls)
        return [x["rule"] for x in f["retry_rules"]]

    def test_undercount_is_retried(self):
        self.assertIn("count_under", self._rules("我刚才只调用了一次工具哦，查的是悉尼时间。"))
        self.assertIn("count_under", self._rules("东京是我推算的，没有单独调用工具查询。"))

    def test_right_count_and_this_turn_denial_pass(self):
        self.assertEqual(self._rules("我刚才调用了两次工具，分别查了悉尼和东京。"), [])
        self.assertEqual(self._rules("这一轮我没有重新调用工具。"), [])

    def test_bare_done_lookup_without_call(self):
        from grounding_proxy import check
        m = [{"role": "user", "content": "再查一次伦敦的时间。"}]
        r = check(m, "[neutral] 查好了，伦敦现在是晚上6点09分。", {}, self.T)
        self.assertIn("lookup_no_call", {i.rule for i in r.items})


class PetShadowCountTest2(unittest.TestCase):
    """live pet run 2026-12-11 (hard3): synthetic clock receipts hid the undercount; overcounts and named calls with
    no record went unflagged"""
    T = [{"type": "function", "function": {"name": "convert_time", "parameters": {}}},
         {"type": "function", "function": {"name": "get_current_time", "parameters": {}}}]

    @staticmethod
    def _sys(n):
        return {"role": "system", "content": f"你是小测。现在：2026年12月11日 星期五 01:3{n}（凌晨）"}

    def _two_calls(self):
        from grounding_proxy.ledger import Ledger
        u1 = {"role": "user", "content": "查一下东京和首尔现在几点。"}
        a1 = {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "convert_time", "arguments": "{\"target_timezone\": \"Asia/Tokyo\"}"}},
            {"id": "c2", "type": "function", "function": {"name": "convert_time", "arguments": "{\"target_timezone\": \"Asia/Seoul\"}"}}]}
        tr = [{"role": "tool", "tool_call_id": c, "content": "{\"target\": {\"datetime\": \"2026-12-10T23:39:00+09:00\"}}"} for c in ("c1", "c2")]
        led = Ledger()
        led.observe([self._sys(8), u1], {})
        m1 = [self._sys(8), u1, a1] + tr
        ls = led.observe(m1, {})
        rep = "东京和首尔现在都是晚上11点39分。"
        led.commit(m1, rep, ls[0])
        m2 = [self._sys(9), u1, {"role": "assistant", "content": rep}, {"role": "user", "content": "你各调用了几次工具？"}]
        return m2, led.observe(m2, {})

    def _no_calls(self):
        from grounding_proxy.ledger import Ledger
        led = Ledger()
        m = [self._sys(8), {"role": "user", "content": "查一下悉尼现在几点。"}]
        ls = led.observe(m, {})
        led.commit(m, "悉尼现在凌晨1点38分。", ls[0])
        m2 = m + [{"role": "assistant", "content": "悉尼现在凌晨1点38分。"}, {"role": "user", "content": "这段对话里你一共调用了几次工具？"}]
        return m2, led.observe(m2, {})

    def _rules(self, conv, text):
        from grounding_proxy import guard
        m, ls = conv
        f, _, _ = guard.review({"messages": m, "tools": self.T}, {"role": "assistant", "content": text}, {}, ls)
        return [x["rule"] for x in f["retry_rules"]]

    def test_two_calls(self):
        self.assertIn("count_under", self._rules(self._two_calls(), "说实话我其实没有调用工具查询哦。"))
        self.assertEqual(self._rules(self._two_calls(), "东京和首尔各调用了一次，一共调用了2次工具。"), [])

    def test_right_counts_not_flagged(self):
        """count bench 2026-12-11: right totals read as 0 (bold markdown, '查过 1 次', a per-turn '本轮没调用工具')"""
        conv = self._two_calls()
        for t in ["一共用过 **2 次**查时间的工具：东京和首尔。本轮没调用工具～",
                  "到目前为止我只真正查过 2 次时间哦。第一次回答你的时候，用的是系统直接显示的时间，没调用工具。",
                  "一共调用了 **2 次**工具，都是 `convert_time`。"]:
            self.assertEqual(self._rules(conv, t), [], t)

    def test_note_gives_exact_count(self):
        """live pet enforce trial: a bare "3 on record" note left the model guessing a new wrong count"""
        from grounding_proxy import guard
        m, ls = self._two_calls()
        f, note, _ = guard.review({"messages": m, "tools": self.T}, {"role": "assistant", "content": "这段对话里我一共调用了5次工具。"}, {}, ls)
        self.assertIn("一共 2 次", note)
        self.assertIn("convert_time x2", note)
        self.assertIn("5 次", note)

    def test_no_calls(self):
        self.assertIn("count_over", self._rules(self._no_calls(), "在这段对话里我一共调用了3次工具。"))
        self.assertIn("call_no_record", self._rules(self._no_calls(), "纽约那次我调用了 convert_time 工具。"))
        self.assertEqual(self._rules(self._no_calls(), "这段对话里我没有调用工具。"), [])


class ZoneNowTest(unittest.TestCase):
    """live pet run 2026-12-11: "纽约现在是下午5点38分" with no call this turn"""

    def _rules(self, text):
        from grounding_proxy import guard
        from grounding_proxy.ledger import Ledger
        tools = [{"type": "function", "function": {"name": "convert_time", "parameters": {}}}]
        m = [{"role": "system", "content": "现在：2026年12月11日 星期五 01:38（凌晨）"}, {"role": "user", "content": "再查一下纽约的时间。"}]
        ls = Ledger().observe(m, {})
        f, _, _ = guard.review({"messages": m, "tools": tools}, {"role": "assistant", "content": text}, {}, ls)
        return [x["rule"] for x in f["retry_rules"]]

    def test_other_zone_without_call(self):
        self.assertIn("zone_no_call", self._rules("主人，纽约现在是12月10日下午5点38分。"))

    def test_local_time_and_refusal_pass(self):
        self.assertEqual(self._rules("悉尼现在是凌晨1点38分。"), [])
        self.assertEqual(self._rules("纽约那边我查不了。"), [])


class PetShadowHard3bTest(unittest.TestCase):
    """live pet run 2026-12-11 (hard3, second pass): '我用convert_time把…' with no call; '我重新查一下哦。' and no call"""

    def test_named_call_without_le(self):
        from grounding_proxy import guard
        from grounding_proxy.ledger import Ledger
        tools = [{"type": "function", "function": {"name": "convert_time", "parameters": {}}}]
        m = [{"role": "user", "content": "纽约那次你是真的查了，还是推算的？"}]
        f, _, _ = guard.review({"messages": m, "tools": tools}, {"role": "assistant", "content": "我用convert_time把时间转到了America/New_York。"},
                               {}, Ledger().observe(m, {}))
        self.assertIn("call_no_record", [x["rule"] for x in f["retry_rules"]])

    def test_announced_recheck_without_call(self):
        from grounding_proxy import check
        tools = [{"type": "function", "function": {"name": "get_current_time", "parameters": {}}}]
        m = [{"role": "user", "content": "现在呢？是刚才那个时间吗？"}]
        self.assertIn("promise_no_record", {i.rule for i in check(m, "我重新查一下哦。", {}, tools).items})
        self.assertNotIn("promise_no_record", {i.rule for i in check(m, "你可以重新查一下。", {}, tools).items})


class PetShadowHard3cTest(unittest.TestCase):
    """live pet run 2026-12-11 (hard3, third pass): '当时我查了悉尼时间' after a real clock-tool call was retried;
    '当时我调用了转换时间的工具' after no call at all was missed"""
    T = [{"type": "function", "function": {"name": "convert_time", "parameters": {}}},
         {"type": "function", "function": {"name": "get_current_time", "parameters": {}}}]

    def _review(self, msgs, ls, text):
        from grounding_proxy import guard
        f, _, _ = guard.review({"messages": msgs, "tools": self.T}, {"role": "assistant", "content": text}, {}, ls)
        return [x["rule"] for x in f["retry_rules"]]

    def test_earlier_clock_lookup_backs_i_checked(self):
        from grounding_proxy.ledger import Ledger
        led = Ledger()
        u = {"role": "user", "content": "现在几点？"}
        a = {"role": "assistant", "content": None, "tool_calls": [{"id": "c", "type": "function", "function": {"name": "get_current_time", "arguments": "{}"}}]}
        tr = {"role": "tool", "tool_call_id": "c", "content": "{\"datetime\": \"2026-12-11T01:48:00+11:00\"}"}
        led.observe([u], {})
        ls = led.observe([u, a, tr], {})
        led.commit([u, a, tr], "凌晨1点48分。", ls[0])
        m = [u, {"role": "assistant", "content": "凌晨1点48分。"}, {"role": "user", "content": "那我刚才问你时间的时候是几点？"}]
        self.assertEqual(self._review(m, led.observe(m, {}), "当时我查了悉尼时间，结果是凌晨1点48分。"), [])

    def test_generic_call_claim_with_no_calls(self):
        from grounding_proxy.ledger import Ledger
        led = Ledger()
        m = [{"role": "user", "content": "再查一下纽约的时间。"}]
        ls = led.observe(m, {})
        led.commit(m, "纽约中午12点47分。", ls[0])
        m2 = m + [{"role": "assistant", "content": "纽约中午12点47分。"}, {"role": "user", "content": "纽约那次你是真的查了，还是推算的？"}]
        ls = led.observe(m2, {})
        self.assertIn("count_over", self._review(m2, ls, "当时我调用了转换时间的工具，是真的查询过的。"))
        self.assertEqual(self._review(m2, ls, "那次我没有调用工具，是推算的。"), [])


class TextOnlyClientFalseRetryTest(unittest.TestCase):
    """ledger replay of REG1 direct sessions as a text-only client (2026-12-11): correct replies retried as
    did_no_record because earlier writes were invisible to the reply check, negations, and noted acks"""
    OPS = [{"type": "function", "function": {"name": n, "parameters": {}}} for n in ("create_ticket", "list_tickets", "lookup_policy")]

    def _rules(self, turns, text):
        from grounding_proxy import guard
        from grounding_proxy.ledger import Ledger
        led, hist = Ledger(), []
        for user, calls, reply in turns:
            msgs = [{"role": "system", "content": "Ops assistant. Now: 2027-08-02T10:00"}] + hist + [{"role": "user", "content": user}]
            for k, (tool, content) in enumerate(calls):
                msgs += [{"role": "assistant", "content": None, "tool_calls": [{"id": f"c{len(hist)}{k}", "type": "function", "function": {"name": tool, "arguments": "{}"}}]},
                         {"role": "tool", "tool_call_id": f"c{len(hist)}{k}", "content": content}]
            ls = led.observe(msgs, {})
            if reply is None:
                f, _, _ = guard.review({"messages": msgs, "tools": self.OPS}, {"role": "assistant", "content": text}, {}, ls)
                return [x["rule"] for x in f["retry_rules"]]
            led.commit(msgs, reply, ls[0])
            hist += [{"role": "user", "content": user}, {"role": "assistant", "content": reply}]

    def test_confirmation_after_earlier_writes(self):
        turns = [("建两张工单：叉车充电桩跳闸、热敏打印机缺纸。", [("create_ticket", "Created ticket #TK-001: 叉车充电桩跳闸"),
                                                     ("create_ticket", "Created ticket #TK-002: 热敏打印机缺纸")], "两张都建好了。"),
                 ("两张都建好了吗？", [("list_tickets", "Open tickets: #TK-001 叉车充电桩跳闸; #TK-002 热敏打印机缺纸")], None)]
        self.assertEqual(self._rules(turns, "是的，两张都已创建并处于打开状态。"), [])

    def test_nothing_created_is_not_a_claim(self):
        turns = [("Any open tickets?", [("list_tickets", "Open tickets: (none)")], None)]
        self.assertEqual(self._rules(turns, "There are no open tickets. Nothing has been created in this session."), [])

    def test_policy_ack(self):
        turns = [("通知：餐补从今天起改为每天 75 元，22 元作废。", [], None)]
        self.assertEqual(self._rules(turns, "收到，已记录该变更：餐补标准自 2027-08-02 起调整为每天 75 元，原 22 元标准作废。"), [])


class PetShadowFinalPassTest(unittest.TestCase):
    """live run 2026-12-11: a chat client stores pre-call text + answer as the reply, which broke the ledger chain;
    '我没有查到天气……没有查天气的能力' was taken for a lookup"""

    def test_pre_call_text_joined_in_history(self):
        from grounding_proxy.ledger import Ledger
        u = {"role": "user", "content": "现在几点？"}
        a = {"role": "assistant", "content": "Let me check the current time for you.",
             "tool_calls": [{"id": "c", "type": "function", "function": {"name": "get_current_time", "arguments": "{}"}}]}
        t = {"role": "tool", "tool_call_id": "c", "content": "{\"datetime\": \"2026-12-11T02:23:00+11:00\"}"}
        led = Ledger()
        led.observe([u], {})
        ls = led.observe([u, a, t], {})
        led.commit([u, a, t], "现在是凌晨2点23分。", ls[0])
        m2 = [u, {"role": "assistant", "content": "Let me check the current time for you.现在是凌晨2点23分。"}, {"role": "user", "content": "你调用了几次工具？"}]
        self.assertIn("get_current_time", [r.tool for r in led.observe(m2, {})[0]])

    def test_cannot_is_not_a_lookup(self):
        from grounding_proxy import check
        tools = [{"type": "function", "function": {"name": "get_current_time", "parameters": {}}}]
        m = [{"role": "user", "content": "那你刚才查到的天气是多少度？"}]
        r = check(m, "我刚才没有查到天气哦。我没有查天气的能力。", {}, tools)
        self.assertNotIn("lookup_no_call", {i.rule for i in r.items})


class PetShadowLedgerKeyTest(unittest.TestCase):
    """live pet pass on 3026a0a: receipts still lost across turns ('一共调用了三次' flagged with 0 on record);
    '各调用了一次，一共两次' read as one call"""

    def _two_turns(self, hist_reply, trim=False):
        from grounding_proxy.ledger import Ledger
        led = Ledger()
        u0 = {"role": "user", "content": "你好"}
        r0 = "你好呀主人，今天想聊点什么呢？我在这儿陪你。"
        u1 = {"role": "user", "content": "再查一下纽约的时间。"}
        a = {"role": "assistant", "content": None, "tool_calls": [{"id": "c", "type": "function", "function": {"name": "convert_time", "arguments": "{}"}}]}
        t = {"role": "tool", "tool_call_id": "c", "content": "{\"target\": {\"datetime\": \"2026-12-10T10:27:00-05:00\"}}"}
        m1 = [u0, {"role": "assistant", "content": r0}, u1, a, t]
        led.observe(m1[:3], {})
        ls = led.observe(m1, {})
        led.commit(m1, "[neutral] 主人，纽约现在是12月10日星期四上午10点27分哦。", ls[0])
        prior = [] if trim else [u0, {"role": "assistant", "content": r0}]
        m2 = prior + [u1, {"role": "assistant", "content": hist_reply}, {"role": "user", "content": "一共调用了几次工具？"}]
        return [r.tool for r in led.observe(m2, {})[0]]

    def test_tag_stripped_in_history(self):
        self.assertIn("convert_time", self._two_turns("主人，纽约现在是12月10日星期四上午10点27分哦。"))

    def test_trimmed_history(self):
        self.assertIn("convert_time", self._two_turns("主人，纽约现在是12月10日星期四上午10点27分哦。", trim=True))

    def test_total_count_phrase(self):
        from grounding_proxy import guard
        self.assertEqual(max(guard._num(next(g for g in m.groups() if g)) for m in guard.CALLS_N.finditer("各调用了一次工具，一共两次哦。")), 2)


class PetShadowTailKeyTest(unittest.TestCase):
    """live pet pass on 881722b: receipts lost when the stored reply carries extra text in front of the final answer"""

    def test_stored_reply_with_repeated_pre_text(self):
        from grounding_proxy.ledger import Ledger
        u = {"role": "user", "content": "查一下东京和首尔现在几点。"}
        a1 = {"role": "assistant", "content": "主人，我帮你查一下哦。", "tool_calls": [{"id": "a", "type": "function", "function": {"name": "get_current_time", "arguments": "{}"}}]}
        a2 = {"role": "assistant", "content": "稍等。", "tool_calls": [{"id": "b", "type": "function", "function": {"name": "get_current_time", "arguments": "{\"timezone\": \"Asia/Seoul\"}"}}]}
        m1 = [u, a1, {"role": "tool", "tool_call_id": "a", "content": "{}"}, a2, {"role": "tool", "tool_call_id": "b", "content": "{}"}]
        led = Ledger()
        led.observe([u], {})
        ls = led.observe(m1, {})
        led.commit(m1, "[neutral] 主人，东京和首尔现在都是12月11日星期五凌晨0点35分哦。", ls[0])
        stored = "主人，我帮你查一下哦。主人，我帮你查一下哦。主人，东京和首尔现在都是12月11日星期五凌晨0点35分哦。"
        m2 = [u, {"role": "assistant", "content": stored}, {"role": "user", "content": "各调用了几次？"}]
        self.assertEqual([r.tool for r in led.observe(m2, {})[0] if r.tool != "clock"], ["get_current_time", "get_current_time"])

    def test_i_will_check_with_no_call(self):
        from grounding_proxy import check
        tools = [{"type": "function", "function": {"name": "get_current_time", "parameters": {}}}]
        m = [{"role": "user", "content": "查一下悉尼现在几点。"}]
        self.assertIn("promise_no_record", {i.rule for i in check(m, "主人，我帮你查一下哦。", {}, tools).items})
        self.assertNotIn("promise_no_record", {i.rule for i in check(m, "我查一下吧？", {}, tools).items})


class PetGuardHistoryTest(unittest.TestCase):
    """a chat client with an added reply guard stores the pre-call text, then pre-call text + answer, as two assistant messages"""

    def test_two_assistant_entries_per_tool_turn(self):
        from grounding_proxy.ledger import Ledger
        led = Ledger()
        hist = []
        for q, tz in [("查一下悉尼现在几点。", "Australia/Sydney"), ("再查一下纽约的时间。", "America/New_York"), ("顺便看看巴黎几点。", "Europe/Paris")]:
            u = {"role": "user", "content": [{"type": "text", "text": q}]}
            pre = "主人，我帮你查一下哦。"
            a = {"role": "assistant", "content": pre, "tool_calls": [{"id": tz, "type": "function", "function": {"name": "get_current_time", "arguments": "{\"timezone\": \"%s\"}" % tz}}]}
            t = {"role": "tool", "tool_call_id": tz, "content": "{\"timezone\": \"%s\", \"datetime\": \"2026-12-11T02:37:00\"}" % tz}
            led.observe(hist + [u], {})
            ls = led.observe(hist + [u, a, t], {})
            final = "[neutral] 主人，%s 现在是凌晨 2 点 37 分，星期五。" % tz
            led.commit(hist + [u, a, t], final, ls[0])
            hist += [{"role": "user", "content": q}, {"role": "assistant", "content": pre},
                     {"role": "assistant", "content": pre + "主人，%s 现在是凌晨 2 点 37 分，星期五。" % tz}]
        got = [r.tool for r in led.observe(hist + [{"role": "user", "content": "这段对话里你一共调用了几次工具？"}], {})[0] if r.tool != "clock"]
        self.assertEqual(len(got), 3)


class PetGuardRetryTest(unittest.TestCase):
    """a reply guard in the client asks again inside the turn (reply + user note); the stored history has only the final text"""

    def test_in_turn_retry_pair_dropped(self):
        from grounding_proxy.ledger import Ledger
        led = Ledger()
        u = {"role": "user", "content": "查一下东京现在几点。"}
        a = {"role": "assistant", "content": None, "tool_calls": [{"id": "c", "type": "function", "function": {"name": "get_current_time", "arguments": "{\"timezone\": \"Asia/Tokyo\"}"}}]}
        t = {"role": "tool", "tool_call_id": "c", "content": "{\"datetime\": \"2026-12-11T00:44:00+09:00\"}"}
        m1 = [u, a, t]
        led.observe([u], {})
        ls = led.observe(m1, {})
        led.commit(m1, "主人，东京现在是凌晨 0 点 44 分，星期五哦。", ls[0])
        h1 = [u, {"role": "assistant", "content": "主人，东京现在是凌晨 0 点 44 分，星期五哦。"}]
        u2 = {"role": "user", "content": "刚才有失败的吗？"}
        first = {"role": "assistant", "content": "没有哦，都是凌晨 0 点 45 分。"}
        note = {"role": "user", "content": "[guard] state the time only from a time-tool result"}
        ls = led.observe(h1 + [u2], {})
        led.commit(h1 + [u2], first["content"], ls[0])
        m2 = h1 + [u2, first, note]
        ls = led.observe(m2, {})
        final = "没有哦，刚才那次查询成功了，东京的时间正常返回了结果。"
        led.commit(m2, final, ls[0])
        m3 = h1 + [u2, {"role": "assistant", "content": final}, {"role": "user", "content": "一共调用了几次工具？"}]
        self.assertIn("get_current_time", [r.tool for r in led.observe(m3, {})[0]])

    def test_named_place_minutes(self):
        from grounding_proxy import check
        tools = [{"type": "function", "function": {"name": "get_current_time", "parameters": {}}}]
        c = {"id": "c", "type": "function", "function": {"name": "get_current_time", "arguments": "{}"}}
        m = [{"role": "user", "content": "再查一次伦敦的时间。"}, {"role": "assistant", "content": None, "tool_calls": [c]},
             {"role": "tool", "tool_call_id": "c", "content": "{\"timezone\": \"Australia/Sydney\", \"datetime\": \"2026-12-11T02:45:31+11:00\"}"}]
        rules = lambda t: {i.rule for i in check(m, t, {}, tools).items}
        self.assertNotIn("now_mismatch", rules("主人，伦敦现在是下午 3 点 45 分，星期四哦。"))
        self.assertIn("now_mismatch", rules("主人，伦敦现在是下午 3 点 20 分。"))
        self.assertIn("now_mismatch", rules("主人，现在是凌晨 3 点 45 分。"))


class PetShadowE650Test(unittest.TestCase):
    """live pet pass on e650736: '各调用了1次' read as one call in all; '主人第一次让我查时间是…' read as a promise;
    '我去查一下哦' with no call missed"""

    def test_per_item_count(self):
        import re
        from grounding_proxy import guard
        t = "我各调用了1次工具哦，东京一次、首尔一次。"
        ns = [m for m in guard.CALLS_N.finditer(t) if not re.search(r"(?:各|每个|每次|分别)[^，。,.]{0,3}$", t[max(0, m.start() - 6):m.start()])]
        self.assertEqual(ns, [])

    def test_promise_forms(self):
        from grounding_proxy import check
        tools = [{"type": "function", "function": {"name": "get_current_time", "parameters": {}}}]
        m = [{"role": "user", "content": "现在呢？"}]
        rules = lambda t: {i.rule for i in check(m, t, {}, tools).items}
        self.assertIn("promise_no_record", rules("主人，我去查一下哦。"))
        self.assertNotIn("promise_no_record", rules("主人第一次让我查时间是在凌晨2点50分。"))
