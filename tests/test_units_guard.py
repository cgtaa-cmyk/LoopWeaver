"""Offline regression tests for assembly, unit matching and filtering."""
import asyncio
import io
import json
import os
import sys
import unittest
from contextlib import redirect_stdout, redirect_stderr
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from evaluation.Constraont_Acc import common
from evaluation import eval_quality


class MatchingTests(unittest.TestCase):
    def test_marker_and_header_only(self):
        for text in ("#*# Menu Week 1:*** finished ****** finished ***",
                     "Week 1 (January 1st - January 7th):", "#*# Floor 1: #*# Floor 2: null",
                     "#*# Block 11 (0, 1): *** finished", "#*# *** started ***"):
            self.assertIsNotNone(eval_quality.classify_exclusion(text), text)
        self.assertIsNone(eval_quality.classify_exclusion("#*# Week 1: A finished meal."))
        self.assertEqual(common.get_units_output_blocks(
            {"type": "Week", "output_blocks": ["Week 1:", "Week 2: *** finished"]}), {})
        self.assertEqual(common.get_units_structured(
            {"type": "Week", "weekly_plan": [{"week_id": "Week 2", "diary_entry": "null"}]},
            "generation"), {})

    def test_continuation_requires_evidence(self):
        for typ, label in [("Week", "Week 1 (January 1st - January 7th)"),
                           ("Menu Week", "Menu Week 1 (January 1st - January 7th)"),
                           ("Floor", "Floor 1"), ("Block", "Block 1 (0, 0)")]:
            prefix = f"#*# {label}:"
            response = f"Birthday.#*# {typ} 2: More text."
            row = dict(type=typ, prefix=prefix, prompt=f"Test\n{prefix}",
                       response=response, output_blocks=response.split("#*#"))
            self.assertEqual(common.first_unit_source(row), "prompt_continuation")
            self.assertEqual(set(common.get_units_output_blocks(row)), {1, 2})
            self.assertEqual(set(common.get_units_output_blocks(dict(row, prompt="other"))), {2})
            for text in (f" #*# {typ} 2: More.", f"Here is the answer.#*# {typ} 2: More.",
                         f"*** finished ***#*# {typ} 2: More.", f"Notes.#*# {typ} 3: More."):
                trial = dict(row, response=text, output_blocks=text.split("#*#"))
                self.assertNotIn(1, common.get_units_output_blocks(trial))
            text = f"Preface.#*# {typ} 2: More.#*# {label}: Actual text."
            trial = dict(row, response=text, output_blocks=text.split("#*#"))
            self.assertEqual(common.first_unit_source(trial), "explicit")
            self.assertIn("Actual text.", common.get_units_output_blocks(trial)[1])

    def test_anchored_ids(self):
        self.assertEqual(common.parse_unit_id("Block", "Block 11 (0,1)"), 11)
        self.assertIsNone(common.parse_unit_id("Block", "Block 10 (0,1)"))
        self.assertIsNone(common.parse_unit_id("Week", "Previously in Week 3 ..."))
        self.assertIsNone(common.parse_unit_id("Week", "Week 2 and Week 4"))
        self.assertEqual(common.parse_unit_id("Week", "Week 2 (January 8th-14th)"), 2)
        self.assertEqual(common.get_units_output_blocks(
            dict(type="Block", output_blocks=["Block 10 (0,1): Body.", "Block 9 (8,0):"])), {})

    def test_no_eligible_judgments(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "input.json"
            out = Path(d) / "report.json"
            p.write_text(json.dumps([{"final_text": "*** finished"}]))
            args = ["eval_quality.py", "--methods", "baseline", "--sample", str(p), "--out", str(out)]
            with patch.object(sys, "argv", args), patch.object(eval_quality, "ENDPOINT", "mock"), \
                    patch.object(eval_quality, "read_key", return_value="unused"), \
                    patch.object(eval_quality, "judge_one") as judge, \
                    redirect_stdout(io.StringIO()) as buf, redirect_stderr(io.StringIO()):
                eval_quality.main()
                summary = json.loads(out.with_suffix(".summary.json").read_text())["baseline"]
                self.assertIsNone(summary["mean"]["Overall"])
                self.assertIn("N/A", buf.getvalue())
                self.assertEqual(summary["strict_mean"]["Overall"], 0)
                p.write_text("[]")
                with self.assertRaises(SystemExit):
                    eval_quality.main()
                judge.assert_not_called()

    def test_filter_conflicts(self):
        for record, expected in [
            (dict(is_valid=True, filter_response="NO"), "conflict"),
            (dict(is_valid=False, filter_response="YES"), "conflict"),
            (dict(filter_decision="reject", filter_response="YES"), "conflict"),
            (dict(filter_decision="failed", is_valid=False, filter_response=""), "failed"),
            (dict(filter_decision="failed", is_valid=False, filter_response="NO"), "conflict"),
            (dict(is_valid=True, filter_response="yesterday"), "failed"),
            (dict(is_valid=True), "accept"), (dict(filter_response="Yes."), "accept"),
            (dict(is_valid=False), "reject"), ({}, "failed"),
        ]:
            self.assertEqual(common.resolve_filter_decision(record), expected, record)


class GenerationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        modules = patch.dict(sys.modules, {"json_repair": SimpleNamespace(repair_json=lambda x: x)})
        modules.start()
        self.addCleanup(modules.stop)
        self.agent = import_module("LoopWaver_model.Agents.GenerationAgent")
        self.sem = asyncio.Semaphore(1)

    async def generate_menu(self, units, reply):
        llm = AsyncMock(return_value=json.dumps(reply))
        row = dict(type="Menu Week", weekly_plan=units, number=52)
        with patch.object(self.agent, "async_call_llm", llm):
            result = await self.agent.GenerationAgent.async_generate("mock", row, self.sem)
        return result, llm

    async def test_missing_duplicate_and_invalid_plan_ids(self):
        row, llm = await self.generate_menu(
            [{"dishes": "Soup"}, "Soup", {"week_id": "Menu Week 53"},
             {"week_id": "Menu Week 1"}, {"week_id": 1}], {"week_menu": "Soup"})
        llm.assert_not_awaited()
        self.assertNotIn("week_id", row["weekly_plan"][0])
        self.assertEqual(row["weekly_plan"][0]["id_source"], "missing")
        self.assertTrue(all(u["generation_status"] == "failed" for u in row["weekly_plan"]))
        self.assertIsNotNone(common.classify_exclusion(row["final_text"]))

    async def test_invalid_response_not_scored(self):
        for reply in ({"week_id": "Menu Week 2", "week_menu": "A good meal."},
                      {"week_menu": "Menu Week 2: Soup."}, {"week_menu": "*** finished ***"}, {"check": "ok"}):
            with self.assertLogs(level="WARNING"):
                row, llm = await self.generate_menu([{"week_id": "Menu Week 1"}], reply)
            self.assertEqual(llm.await_count, 3)
            self.assertEqual(row["weekly_plan"][0]["generation_status"], "failed")
            self.assertIsNotNone(common.classify_exclusion(row["final_text"]))
            self.assertEqual(common.get_units_structured(row, "generation"), {})

    async def test_valid_id_sources(self):
        for reply, source in [({"week_menu": "Soup"}, "plan"),
                              ({"week_id": 2, "week_menu": "Soup"}, "plan_and_response")]:
            row, llm = await self.generate_menu([{"week_id": "Menu Week 2 (January 8-14)"}], reply)
            llm.assert_awaited_once()
            self.assertEqual(row["weekly_plan"][0]["id_source"], source)
            self.assertEqual(set(common.get_units_structured(row, "generation")), {2})
            self.assertIsNone(common.classify_exclusion(row["final_text"]))

    async def test_valid_generation_for_all_types(self):
        with patch.dict(os.environ, {"LOOPWEAVER_DISABLE_REFINE": "1"}):
            for typ in common.FIELD:
                ident = "Block 11 (0,1)" if typ == "Block" else f"{typ} 1"
                unit = {common.ID_KEY[typ]: ident}
                row = {"type": typ, common.FIELD[typ]: [unit]}
                response = json.dumps({**unit, common.BODY["generation"][typ]: "Valid text."})
                with patch.object(self.agent, "async_call_llm", AsyncMock(return_value=response)):
                    result = await self.agent.GenerationAgent.async_generate("mock", row, self.sem)
                self.assertEqual(len(common.get_units_structured(result, "generation")), 1)
                self.assertIn("Valid text.", result["final_text"])
                self.assertNotIn("generation_status", unit)

    async def test_baseline_preserves_raw_output(self):
        base = import_module("LoopWaver_model.BaselineGen")
        text = "My wife celebrated her birthday.#*# Week 2: Rain."
        row = dict(type="Week", prompt="Write\n#*# Week 1:", prefix="#*# Week 1:")
        with patch.object(base, "async_call_llm", AsyncMock(return_value=text)):
            result = await base.BaselineGen.async_generate("mock", row, self.sem)
        self.assertEqual(result["final_text"], text)
        self.assertEqual(result["response"], text)
        self.assertEqual(result["first_unit_source"], "prompt_continuation")
        self.assertEqual(set(common.get_units_output_blocks(result)), {1, 2})

    async def test_legacy_conflict_cannot_load_reward_cache(self):
        rewards = Mock()
        modules = {"tqdm.asyncio": SimpleNamespace(tqdm=None),
                   "LoopWaver_model.Agents.RewardAgent": SimpleNamespace(RolloutRewardAgent=rewards)}
        with patch.dict(sys.modules, modules), TemporaryDirectory() as d:
            old = Path(d) / "reward_checkpoint_old.json"
            old.write_text('{"is_valid":true,"reward_stats":{}}')
            for name in ("Planning_Module", "Generation_Module"):
                api = import_module(name + ".Reward_example_use")
                row = dict(id="old", type="Week", is_valid=True, filter_response="NO")
                with patch("builtins.open", side_effect=AssertionError("read stale checkpoint")):
                    self.assertIs(await api.process_example(row, d), row)
            rewards.rollout_rewards.assert_not_called()


if __name__ == "__main__":
    unittest.main()
