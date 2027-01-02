"""Generation DPO audit with small, deterministic examples and no model imports."""
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from Generation_Module import DPO_example_use as exporter
from Generation_Module.DPOTrainer import load_and_process_json, preprocessing
from Generation_Module.generation_pairs import filter_generation_pairs


def pair(a, b):
    return {"prompt": "Write a diary", "type": "Week",
            "chosen": {"week_id": "Week 1", "diary_entry": a},
            "rejected": {"week_id": "Week 2", "diary_entry": b}}


def rewarded(score, status="ok"):
    positive = {"week_id": "Week 1", "events": "meeting", "diary_entry": "We met.",
                "generation_status": status, "reward": score}
    mid = {"week_id": "Week 2", "diary_entry": "We traveled.", "reward": 0.6 * score}
    negative = {"week_id": "Week 3", "events": "study", "diary_entry": "We studied.", "reward": 0}
    return {"prompt": "Write a diary", "type": "Week", "is_valid": True, "reward_stats": {},
            "weekly_plan": [positive, mid, negative],
            "max_reward_steps": [positive], "min_reward_steps": [negative]}


class GenerationPairTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_cli_defaults_gap_and_no_reselection_after_failure(self):
        source = self.root / "rewards.json"
        source.write_text(json.dumps([rewarded(0.49), rewarded(0.5), rewarded(1.0, "failed")]))
        outputs = []
        # Stub only the progress bar and the unrelated planning import.
        deps = {"tqdm": SimpleNamespace(tqdm=lambda it, **kw: it),
                "json_repair": SimpleNamespace(repair_json=lambda s: s)}
        for opts in ([], ["--format", "training"]):
            path = self.root / f"out{len(outputs)}.json"
            with patch.dict(sys.modules, deps):
                exporter.main(["--input", str(source), "--output", str(path), *opts])
            records = json.loads(path.read_text())
            self.assertEqual(len(records), 2)
            if not opts:
                self.assertEqual([r["chosen_reward"] for r in records], [0.5, 1.0])
            with self.assertLogs(level="INFO") as logs:
                result = load_and_process_json(path)
            self.assertIn("constructed=2 failed=1", logs.output[0])
            self.assertEqual(len(result), 1)
            self.assertEqual(json.loads(result[0]["chosen"])["diary_entry"], "We met.")
            outputs.append(result)
        self.assertEqual(outputs[0], outputs[1])

    def test_mutually_exclusive_counts_and_empty_training_error(self):
        failed = pair("body", "other")
        failed["rejected"]["generation_status"] = "placeholder"
        missing = pair("x", "other")
        missing["chosen"] = {"week_id": "Week 1", "events": "a plan", "plan": "wrong field"}
        marker = pair("#*# Week 1: *** finished ***", "other")
        identical = pair(" x  ", "x")
        invalid = [failed, missing, marker, identical]
        kept, counts = filter_generation_pairs(invalid + [pair("ok", "other")])
        self.assertEqual(len(kept), 1)
        self.assertEqual(counts, dict(constructed=5, failed=1, missing=1,
                                      marker_only=1, identical=1, retained=1))
        path = self.root / "invalid.json"
        path.write_text(json.dumps(invalid))
        with self.assertRaisesRegex(ValueError, "No usable generation training pairs.*retained=0"):
            load_and_process_json(path)
        self.assertEqual(load_and_process_json(path, split="dev"), [])

    def test_all_task_bodies_and_metadata_removal(self):
        for task, key in (("Week", "diary_entry"), ("Menu Week", "week_menu"),
                          ("Floor", "plan"), ("Block", "plan")):
            row = {"type": task, "prompt": "task",
                   "chosen": {key: "target A", "events": [{"reward": 1, "advantage": 1}],
                              "generation_status": "ok", "reward": 1, "raw_response": "raw"},
                   "rejected": {key: "target B", "advantage": -1}}
            rows, counts = filter_generation_pairs([row])
            self.assertEqual(counts["retained"], 1)
            tokenizer = SimpleNamespace(apply_chat_template=lambda messages, **kw: messages[0]["content"])
            example = preprocessing(rows[0], None, tokenizer)
            self.assertNotIn("target A", example["prompt"])
            self.assertEqual(json.loads(example["chosen"]), {"events": [{}], key: "target A"})
            self.assertEqual(json.loads(example["rejected"]), {key: "target B"})


if __name__ == "__main__":
    unittest.main()
