import unittest
from utils.length_audit import audit_lengths


class TokenCheck(unittest.TestCase):
    def test_counts_once_per_pair_without_editing_input(self):
        data = [dict(prompt="x" * 6, chosen="yes", rejected="no"),
                dict(prompt="x", chosen="ok", rejected="n" * 7)]
        def tok(s, add_special_tokens):
            self.assertFalse(add_special_tokens)
            return {"input_ids": list(s)}
        with self.assertLogs(level="WARNING"):
            r = audit_lengths("train", data, tok, 5, 9, 5)
        self.assertEqual((r["prompt_over"], r["total_over"], r["completion_over"]), (1, 1, 1))
        self.assertEqual(data[0]["prompt"], "xxxxxx")
        self.assertEqual((r["longest_total"], r["longest_completion"]), (10, 8))
