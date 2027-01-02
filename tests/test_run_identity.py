"""Verify identity checks with renamed copies, actual exports and no remote calls."""
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from unittest.mock import patch

from evaluation.Constraont_Acc import common as c
from evaluation import eval_quality as q
from scripts import audit_s01_quality as quality, audit_s05_coverage as accuracy


class ReportTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.rows = [dict(prompt="one", type="Week", number=52, checks_once={"1": "birthday"},
                          checks_range={"2": "trip"}, checks_periodic={"3": "visit"},
                          final_text="an entry", output_blocks=[])]
        self.sample = self.root / "sample.json"
        self.sample.write_text(json.dumps(self.rows))

    def quality(self, i):
        path = self.root / f"r{i}.json"
        args = ["q", "--sample", str(self.sample), "--methods", "baseline", "--out", str(path)]
        with patch.object(q, "ENDPOINT", "mock"), patch.object(q, "read_key", return_value="mock"), \
                patch.object(q, "judge_one", return_value=dict.fromkeys(q.DIMS, 3)), \
                patch.object(sys, "argv", args), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            q.main()
        return path

    def test_same_scores_distinct_runs_and_renamed_copy(self):
        a, b, z = (self.quality(i) for i in range(3))
        result = quality.summarize_runs([a, b, z], 1, require_three_runs=True)
        self.assertEqual(result["conditional"]["Overall"], {"mean": 50, "sd": 0})
        self.assertEqual(len(set(result["run_ids"])), 3)
        b.write_bytes(a.read_bytes())
        with self.assertRaisesRegex(ValueError, "run_id"):
            quality.summarize_runs([a, b, z], 1)
        b.with_suffix(".summary.json").write_bytes(a.with_suffix(".summary.json").read_bytes())
        with self.assertRaisesRegex(ValueError, "duplicate run_id"):
            quality.summarize_runs([a, b, z], 1)

    def test_changed_outputs_same_path(self):
        a = self.quality(1)
        self.rows[0]["final_text"] = "different saved response"
        self.sample.write_text(json.dumps(self.rows))
        with self.assertRaisesRegex(ValueError, "input_sha256"):
            quality.summarize_runs([a, self.quality(2)], 1)

    def test_accuracy_run_and_protocol(self):
        def save(i, model="test"):
            path = self.root / f"a{i}.json"
            r = c.run(self.rows, c.get_units_output_blocks, model)
            path.write_text(json.dumps(dict(r, method="baseline")))
            return path
        a, b, z = (save(i) for i in range(3))
        with redirect_stdout(io.StringIO()):
            accuracy.audit_judgments([a, b, z], self.sample)
        b.write_bytes(a.read_bytes())
        with self.assertRaisesRegex(ValueError, "duplicate run_id"):
            accuracy.audit_judgments([a, b, z], self.sample)
        with self.assertRaisesRegex(ValueError, "protocol_sha256"):
            accuracy.audit_judgments([a, save(5, "other")], self.sample)
