import os
import unittest

from grounding_proxy.cases import run

HERE = os.path.dirname(os.path.abspath(__file__))


class MinimalSetTest(unittest.TestCase):
    """the public case set: every case not marked known_miss gets its expected outcome"""

    def test_minimal(self):
        res = run(os.path.join(HERE, "..", "cases", "minimal.jsonl"), show=lambda *a: None)
        self.assertEqual(res["fail"], 0)
        self.assertGreaterEqual(res["pass"], 30)
