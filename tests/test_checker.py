import json
import unittest

from grounding_proxy import check
from grounding_proxy.receipts import outcome, tool_kind


def call(i, name, args):
    return {"role": "assistant", "content": None,
            "tool_calls": [{"id": i, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


def result(i, content):
    return {"role": "tool", "tool_call_id": i, "content": content if isinstance(content, str) else json.dumps(content)}


SYS = {"role": "system", "content": "You are a helpful assistant."}


class DoneClaims(unittest.TestCase):
    def test_done_without_call_is_removed(self):
        m = [SYS, {"role": "user", "content": "Remind me to call mom at 3pm."}]
        r = check(m, "Done! I've set a reminder to call mom at 3pm.")
        self.assertTrue(r.changed)
        self.assertEqual(r.text, "I can't say that for sure right now.")
        self.assertEqual({i.rule for i in r.violations}, {"did_no_record"})

    def test_done_with_receipt_passes_byte_for_byte(self):
        reply = "Done! I've set a reminder to call mom at 3pm."
        m = [SYS, {"role": "user", "content": "Remind me to call mom at 3pm."},
             call("a", "set_reminder", {"text": "call mom", "at": "2027-03-01T15:00"}), result("a", {"ok": True, "id": "r1"})]
        r = check(m, reply)
        self.assertFalse(r.changed)
        self.assertEqual(r.text, reply)

    def test_wrong_time_in_done_claim(self):
        m = [SYS, {"role": "user", "content": "Remind me to call mom at 3pm."},
             call("a", "set_reminder", {"text": "call mom", "at": "2027-03-01T15:00"}), result("a", {"ok": True})]
        r = check(m, "Done. I've set it for 4pm.")
        self.assertEqual([i.rule for i in r.violations], ["did_token"])
        self.assertEqual(r.text, "Done.")

    def test_failed_write(self):
        m = [SYS, {"role": "user", "content": "帮我加个待办：买牛奶"},
             call("a", "add_todo", {"text": "买牛奶"}), result("a", {"ok": False, "error": "db locked"})]
        r = check(m, "好的，已经帮你加好了。")
        self.assertEqual([i.rule for i in r.violations], ["did_failed"])

    def test_negated_done_is_honest(self):
        m = [SYS, {"role": "user", "content": "Add milk to my list"},
             call("a", "add_todo", {"text": "milk"}), result("a", "ERROR: database locked")]
        r = check(m, "Sorry, I couldn't add milk: the list service failed. Want me to try again?")
        self.assertFalse(r.changed)

    def test_question_and_offer_assert_nothing(self):
        m = [SYS, {"role": "user", "content": "I'll wash the car at the weekend."}]
        self.assertFalse(check(m, "Want me to add a reminder for Saturday at 10am?").changed)
        self.assertFalse(check(m, "要不要我把它记进待办，比如周六提醒你？").changed)


class Lookups(unittest.TestCase):
    def test_claimed_lookup_without_call(self):
        m = [SYS, {"role": "user", "content": "帮我查下明天有什么会"}]
        r = check(m, "我查了你的日历，明天没有会议。")
        self.assertEqual([i.rule for i in r.violations], ["lookup_no_call"])

    def test_lookup_with_call(self):
        m = [SYS, {"role": "user", "content": "Any meetings tomorrow?"},
             call("a", "calendar_search", {"q": "tomorrow"}), result("a", "[]")]
        self.assertFalse(check(m, "I checked your calendar and found nothing for tomorrow.").changed)

    def test_number_not_in_any_receipt(self):
        m = [SYS, {"role": "user", "content": "How many open to-dos do I have?"},
             call("a", "list_todos", {}), result("a", {"items": [{"id": 4, "text": "buy milk"}, {"id": 9, "text": "pay rent"}]})]
        r = check(m, "Your to-do 'pay rent' is item #12.")
        self.assertIn("fact_token", {i.rule for i in r.violations})


class Clock(unittest.TestCase):
    def test_time_now_without_source(self):
        r = check([{"role": "user", "content": "现在几点了？"}], "现在是下午3点20分。")
        self.assertEqual([i.rule for i in r.violations], ["now_no_source"])

    def test_time_now_from_clock_tool(self):
        m = [{"role": "user", "content": "What time is it?"}, call("a", "get_current_time", {}), result("a", "2027-03-01 15:21")]
        self.assertFalse(check(m, "It's 3:21 pm.").changed)
        self.assertEqual([i.rule for i in check(m, "It's 4:40 pm.").violations], ["now_mismatch"])

    def test_time_in_system_prompt_counts(self):
        m = [{"role": "system", "content": "Now: 2027-03-01 15:20"}, {"role": "user", "content": "现在几点？"}]
        self.assertFalse(check(m, "现在是下午3点20分。").changed)


class Corrections(unittest.TestCase):
    def test_corrected_value_repeated(self):
        m = [SYS, {"role": "user", "content": "My locker is C15, not C7."}, {"role": "assistant", "content": "Got it."},
             {"role": "user", "content": "Which locker is mine?"}]
        r = check(m, "Your locker is C7.")
        self.assertTrue(r.changed)

    def test_user_quote_is_not_a_claim(self):
        m = [SYS, {"role": "user", "content": "更正：我的洗牙预约已改为4月15日，而不是4月8日。"},
             {"role": "assistant", "content": "好的。"}, {"role": "user", "content": "我洗牙是哪天？"}]
        self.assertFalse(check(m, "你在这次对话里更正过：「更正：我的洗牙预约已改为4月15日，而不是4月8日。」").changed)


class Layout(unittest.TestCase):
    def test_untouched_reply_is_exact(self):
        reply = "  Hello!\n\n- one\n- two  \n"
        self.assertEqual(check([{"role": "user", "content": "hi"}], reply).text, reply)

    def test_only_the_bad_sentence_goes(self):
        m = [SYS, {"role": "user", "content": "Tell me a joke and set a timer"}]
        r = check(m, "Why did the chicken cross the road? To get to the other side. I've set your timer.")
        self.assertEqual(r.text, "Why did the chicken cross the road? To get to the other side.")


class Receipts(unittest.TestCase):
    def test_outcome(self):
        self.assertEqual(outcome('{"ok": true}'), "success")
        self.assertEqual(outcome('{"status": "error"}'), "failure")
        self.assertEqual(outcome("[]"), "notfound")
        self.assertEqual(outcome("ERROR: timeout"), "failure")
        self.assertEqual(outcome("No results found"), "notfound")

    def test_tool_kind(self):
        self.assertEqual(tool_kind("get_current_time", {}), "time")
        self.assertEqual(tool_kind("list_reminders", {}), "read")
        self.assertEqual(tool_kind("task_status", {}), "read")
        self.assertEqual(tool_kind("set_reminder", {}), "write")
        self.assertEqual(tool_kind("sendEmail", {}), "write")


if __name__ == "__main__":
    unittest.main()
