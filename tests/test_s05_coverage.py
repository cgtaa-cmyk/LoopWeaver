import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from evaluation.Constraont_Acc import common
from scripts import audit_s05_coverage as audit


class ConstraintJudgeTests(unittest.TestCase):
    def test_parse_yes_no(self):
        for text in ("YES", "  Yes.\n", "yes!"):
            self.assertEqual(common.parse_yes_no(text), "yes")
        for text in ("No", " NO!", "no.\n"):
            self.assertEqual(common.parse_yes_no(text), "no")
        for text in ("not yes", "yesterday", "yes no", "no, yes", "yes\nno", "", None, True):
            self.assertEqual(common.parse_yes_no(text), "invalid", text)

    def test_judge_records_preserve_exact_text_and_invalid_answers(self):
        rows = [{
            "type": "Week", "checks_once": {"1": "A"}, "checks_range": {"1": "B"},
            "checks_periodic": {"1": "C"}, "output_blocks": ["Week 1: ..."],
        }]
        replies = [" YeS.\n", "not yes", "No"]
        fake = Mock()
        fake.LLM.return_value.generate.return_value = [
            SimpleNamespace(outputs=[SimpleNamespace(text=raw)]) for raw in replies
        ]
        with patch.dict(sys.modules, {"vllm": fake}):
            result = common.run(rows, common.get_units_output_blocks, "test-model")
        self.assertEqual(result["invalid_count"], 1)
        self.assertEqual(result["n_prompts"], 3)
        self.assertEqual(result["yes"], {"once": 1, "range": 0, "periodic": 0})
        self.assertEqual(result["per_check_records"], [
            {"row_index": 0, "kind": kind, "unit": 1, "raw": raw, "label": label}
            for kind, raw, label in zip(common.KINDS, replies, ("yes", "invalid", "no"))
        ])

        rows[0]["output_blocks"] = []
        empty = common.run(rows, common.get_units_output_blocks, "test-model")
        self.assertEqual(empty["invalid_count"], 0)
        self.assertEqual(empty["per_check_records"], [])
        self.assertEqual(empty["coverage"]["overall"], 0)


if __name__ == "__main__":
    unittest.main()
