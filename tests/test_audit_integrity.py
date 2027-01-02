"""Regression checks for both offline audits, using synthetic, local judge records."""
import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluation.Constraont_Acc import common
from scripts import audit_s01_quality as quality, audit_s05_coverage as coverage


class AuditTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def save(self, name, data):
        path = self.root / name
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return path


class QualityTests(AuditTests):
    def runs(self, keys=("baseline",) * 3, with_summary=True):
        paths = []
        for i, (key, score) in enumerate(zip(keys, (25, 50, 75))):
            scores = [{"row_index": n, **dict.fromkeys(quality.DIMS, score)} for n in range(399)]
            paths.append(self.save(f"quality{i}.json", {key: scores}))
            if with_summary:
                self.save(f"quality{i}.summary.json", {key: {
                    "total_n": 400, "n": 399, "excluded_n": 1,
                    "excluded_records": [{"row_index": 399, "reason": "empty"}],
                }})
        return paths

    def test_method_cannot_change_even_with_complete_summaries(self):
        paths = self.runs(("baseline", "loopweaver", "baseline"))
        for key in (None, "baseline"):
            with self.assertRaisesRegex(ValueError, "baseline"):
                quality.summarize_runs(paths, 400, method_key=key, require_three_runs=True)

    def test_unknown_row_is_not_an_exclusion(self):
        with self.assertRaisesRegex(ValueError, "missing row IDs"):
            quality.summarize_runs(self.runs(with_summary=False), 400)
        with self.assertRaisesRegex(ValueError, "missing scores"):
            quality.normalize_row({"row_index": 0})

    def test_correct_repeated_scores_and_alias_rejection(self):
        paths = self.runs()
        result = quality.summarize_runs(paths, 400, require_three_runs=True)
        self.assertEqual(result["method_key"], "baseline")
        self.assertEqual(result["conditional"]["Overall"], {"mean": 50, "sd": 25})
        self.assertEqual(result["strict_full_n"]["Overall"], {"mean": 49.88, "sd": 24.94})
        with self.assertRaisesRegex(ValueError, "duplicate"):
            quality.summarize_runs(paths[:1] * 3, 400)
        with self.assertRaises(ValueError):
            quality.normalize_row(dict.fromkeys(quality.DIMS, 101))

    def test_method_must_match_summary(self):
        paths = self.runs()
        self.save("quality1.summary.json", {"loopweaver": {"excluded_records": [{"row_index": 399}]}})
        with self.assertRaises(ValueError):
            quality.summarize_runs(paths, 400)

    def test_unkeyed_explicit_exclusions_and_zero_valid(self):
        p = self.save("rows.json", [{"row_index": 0, "eligible": False}])
        with self.assertRaisesRegex(ValueError, "method-key"):
            quality.summarize_runs([p], 1)
        result = quality.summarize_runs([p], 1, method_key="baseline")
        self.assertIsNone(result["conditional"]["Overall"]["mean"])
        self.assertEqual(result["strict_full_n"]["Overall"]["mean"], 0)
        self.assertIn("N/A", quality.fmt_cell(result["conditional"]["Overall"]))


class CoverageTests(AuditTests):
    def setUp(self):
        super().setUp()
        self.rows = [dict(type="Week", number=52, checks_once={"1": "A"},
                          checks_range={"1": "B", "53": "OOR"}, checks_periodic={"1": "C"})]
        self.dataset = self.save("dataset.json", self.rows)
        self.labels = [dict(row_index=0, kind=k, unit=1, raw=r, label=common.parse_yes_no(r))
                       for k, r in zip(common.KINDS, ("yes", "not yes", "no"))]

    def native(self, name="run.json", method="baseline", count=3):
        result = common.summarize(self.rows, self.labels[:count], enforce_bounds=True)
        return self.save(name, dict(result, method=method, n_rows=1, sample="output.json"))

    def report(self, *paths, **kwargs):
        buf = io.StringIO()
        with redirect_stdout(buf):
            coverage.audit_judgments(paths, self.dataset, **kwargs)
        return buf.getvalue()

    def test_native_legal_and_legacy_scope(self):
        native = self.report(self.native())
        self.assertNotIn("[RAW", native)
        self.assertIn("invalid=[1]", native)
        legacy = self.save("legacy.json", self.labels)
        with self.assertRaisesRegex(ValueError, "scope"):
            self.report(legacy)
        self.assertIn("cov=75.00%", self.report(legacy, scope="raw"))
        self.assertNotIn("[RAW", self.report(legacy, scope="legal"))
        with self.assertRaisesRegex(ValueError, "enforce_bounds"):
            self.report(self.native(), scope="raw")

    def test_missing_types_only_invalidate_conditional_macro(self):
        report = self.report(self.native(count=1))
        self.assertIn("cond=N/A", report)
        self.assertIn("strict=33.33%", report)

    def test_duplicate_both_orders_and_unknown_check_fail(self):
        opposite = dict(self.labels[0], raw="no", label="no")
        for rows in (self.labels + [opposite], [opposite] + self.labels):
            with self.assertRaisesRegex(ValueError, "duplicate"):
                self.report(self.save("duplicate.json", rows), scope="legal")
        for row in (dict(opposite, row_index=999), dict(opposite, kind="range", unit=53)):
            with self.assertRaisesRegex(ValueError, "unknown"):
                self.report(self.save("unknown.json", [row]), scope="legal")

    def test_repeated_runs_require_same_method_keys_and_distinct_files(self):
        a = self.native()
        with self.assertRaisesRegex(ValueError, "distinct"):
            self.report(a, a, a)
        with self.assertRaisesRegex(ValueError, "method"):
            self.report(a, self.native("b.json", "loopweaver"))
        with self.assertRaisesRegex(ValueError, "check IDs"):
            self.report(a, self.native("c.json", count=2))
        self.assertIn("33.33±0.00%", self.report(a, self.native("d.json"), self.native("e.json")))

    def test_truncated_report_and_conflicting_raw_answer(self):
        native = self.native()
        original = json.loads(native.read_text())
        original["per_check_records"].pop()
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            self.report(self.save("truncated.json", original))
        with self.assertRaisesRegex(ValueError, "disagree"):
            self.report(self.save("wrong.json", [dict(self.labels[0], label="no")]), scope="legal")


if __name__ == "__main__":
    unittest.main()
