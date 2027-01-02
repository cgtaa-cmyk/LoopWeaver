"""Regression tests for R04 (planning DPO text extraction) and R05 (missing-unit cache guard)."""
import asyncio
import json
import os
import sys
import unittest
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from llms import llms


class R04PlanningDPOTextTests(unittest.TestCase):
    def setUp(self):
        modules = patch.dict(sys.modules, {
            "json_repair": SimpleNamespace(repair_json=lambda s: s),
            "tqdm": SimpleNamespace(tqdm=lambda it, **kwargs: it),
        })
        modules.start()
        self.addCleanup(modules.stop)
        self.agent = import_module("LoopWaver_model.Agents.DPODataAgent").DPODataAgent

    def test_id_only_floor_step_is_rejected_not_kept(self):
        step = {"floor_id": "Floor 12", "reward": 0.9, "advantage": 0.4}
        self.assertEqual(self.agent.extract_content_text(step, "Floor"), "")
        pairs = [{
            "id": "p1",
            "prompt": "Design 100 floors.",
            "type": "Floor",
            "chosen": step,
            "rejected": {"floor_id": "Floor 13", "purpose": "Lobby"},
        }]
        self.assertEqual(self.agent.format_for_training(pairs), [])

    def test_event_dicts_and_menu_fields_are_preserved(self):
        week_step = {
            "week_id": "Week 5",
            "events": [{"event_name": "Birthday", "description": "Family dinner"}],
            "reward": 0.8,
        }
        week_text = self.agent.extract_content_text(week_step, "Week")
        self.assertIn("Week 5", week_text)
        self.assertIn("Birthday", week_text)
        self.assertIn("Family dinner", week_text)
        self.assertNotIn("0.8", week_text)

        menu_step = {
            "week_id": "Menu Week 3",
            "events": "",
            "dishes": ["Fish Fry", "Seasonal Salad"],
        }
        menu_text = self.agent.extract_content_text(menu_step, "Menu Week")
        self.assertIn("Menu Week 3", menu_text)
        self.assertIn("Fish Fry", menu_text)
        self.assertIn("Seasonal Salad", menu_text)

    def test_identical_formatted_pairs_are_dropped(self):
        same = {"floor_id": "Floor 1", "purpose": "Lobby"}
        pairs = [{
            "id": "p2",
            "prompt": "Design 100 floors.",
            "type": "Floor",
            "chosen": dict(same, reward=0.9),
            "rejected": dict(same, reward=0.1),
        }]
        self.assertEqual(self.agent.format_for_training(pairs), [])

    def test_valid_pair_preserves_id_and_content_without_metadata(self):
        pairs = [{
            "id": "p3",
            "prompt": "Design 100 floors.",
            "type": "Floor",
            "chosen": {"floor_id": "Floor 66", "purpose": "Photography studio", "special_features": "North light", "reward": 1.0},
            "rejected": {"floor_id": "Floor 67", "purpose": "Storage room", "reward": 0.1},
        }]
        out = self.agent.format_for_training(pairs)
        self.assertEqual(len(out), 1)
        self.assertIn("Floor 66", out[0]["chosen"])
        self.assertIn("Photography studio", out[0]["chosen"])
        self.assertIn("North light", out[0]["chosen"])
        self.assertNotIn("1.0", out[0]["chosen"])


class R05MissingUnitsCacheGuardTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        env = patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        modules = patch.dict(sys.modules, {
            "json_repair": SimpleNamespace(repair_json=lambda s: s),
            "tqdm.asyncio": SimpleNamespace(tqdm=SimpleNamespace(gather=asyncio.gather)),
            "tqdm": SimpleNamespace(tqdm=lambda it, **kwargs: it),
        })
        modules.start()
        self.addCleanup(modules.stop)
        self.app = import_module("main")
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.sem = asyncio.Semaphore(1)
        self.row = {"prompt": "Write 3 weeks.", "type": "Week", "number": 3}

    def complete_result(self):
        units = [{"week_id": f"Week {i}", "events": word, "diary_entry": word + "."}
                 for i, word in enumerate(("One", "Two", "Three"), 1)]
        text = "".join(f"#*# {u['week_id']}: {u['diary_entry']}" for u in units)
        return dict(self.row, final_text=text, weekly_plan=units)

    async def test_malformed_results_are_neither_saved_nor_resumed(self):
        valid = self.complete_result()
        units = valid["weekly_plan"]
        variants = {
            "missing_plan": dict(self.row, final_text=valid["final_text"]),
            "changed_total": dict(valid, number=1, weekly_plan=units[:1]),
            "changed_type": dict(valid, type="Menu Week"),
            "missing_body": dict(valid, weekly_plan=units[:2] + [{"week_id": "Week 3"}]),
            "marker_only": dict(valid, weekly_plan=units[:2] + [
                dict(units[2], diary_entry="#*# Week 3: *** finished ***")]),
            "duplicate": dict(valid, weekly_plan=units[:2] + [units[1]]),
            "out_of_range": dict(valid, weekly_plan=units[:2] + [
                dict(units[2], week_id="Week 4")]),
        }
        route = self.app._inference_route("loopweaver", None, "/w/p", "/w/g")
        key = llms.checkpoint_key(self.row, route)
        for name, row in variants.items():
            with self.subTest(name=name):
                folder = self.folder / name
                folder.mkdir()
                checkpoint = folder / f"checkpoint_{key}.json"
                checkpoint.write_text(json.dumps(row), encoding="utf-8")
                with patch.object(self.app.LoopWeaver, "async_generate", AsyncMock(
                        side_effect=[row, valid])) as call:
                    for expected in (row, valid, valid):
                        got = await self.app.process_example(
                            None, self.row, self.sem, folder, plan_model="/w/p", gen_model="/w/g")
                        self.assertEqual(got, expected)
                    self.assertEqual(call.await_count, 2)
                self.assertEqual(json.loads(checkpoint.read_text()), valid)
                failures = list((folder / "failures").glob("*.json"))
                self.assertEqual(len(failures), 1)
                self.assertEqual(json.loads(failures[0].read_text())["result"], row)

    async def test_base_can_resume_without_a_plan(self):
        result = dict(self.row, final_text="A complete direct response.")
        with patch.object(self.app.BaselineGen, "async_generate", AsyncMock(
                return_value=result)) as call:
            for _ in range(2):
                output = await self.app.process_example(
                    "/w/base", self.row, self.sem, self.folder, generator_type="base")
                self.assertEqual(output, result)
            call.assert_awaited_once()

    def test_generation_body_is_specific_to_each_task(self):
        for typ, field, id_key, body_key in (
            ("Week", "weekly_plan", "week_id", "diary_entry"),
            ("Menu Week", "weekly_plan", "week_id", "week_menu"),
            ("Floor", "floor_plan", "floor_id", "plan"),
            ("Block", "block_plan", "block_id", "plan"),
        ):
            with self.subTest(typ=typ):
                example = dict(self.row, type=typ, number=1)
                unit = {id_key: f"{typ} 1", body_key: "Some text."}
                result = {**example, "final_text": "Some text.", field: [unit]}
                self.assertIsNone(self.app._failure_reason(result, example))
                unit[body_key] = "  "
                self.assertEqual(self.app._failure_reason(result, example), "failed_units")

    def test_missing_input_count_uses_task_default(self):
        example = {"type": "Week", "prompt": "A full year"}
        result = dict(example, number=1, final_text="One week.",
                      weekly_plan=[{"week_id": "Week 1", "diary_entry": "One week."}])
        self.assertIsNotNone(self.app._failure_reason(result, example))

    async def test_missing_unit_is_saved_as_failure_not_cached(self):
        incomplete = dict(
            self.row,
            final_text="#*# Week 1: One.#*# Week 2: Two.",
            weekly_plan=[
                {"week_id": "Week 1", "events": "One", "diary_entry": "One."},
                {"week_id": "Week 2", "events": "Two", "diary_entry": "Two."},
            ],
        )
        with patch.object(self.app.LoopWeaver, "async_generate", AsyncMock(return_value=incomplete)) as call:
            res = await self.app.process_example(
                None, self.row, self.sem, self.folder, plan_model="/w/p", gen_model="/w/g"
            )
            self.assertEqual(res, incomplete)
            self.assertEqual(list(self.folder.glob("checkpoint_*.json")), [])
            failures = [json.loads(p.read_text()) for p in (self.folder / "failures").glob("*.json")]
            self.assertEqual(len(failures), 1)
            self.assertEqual(failures[0]["reason"], "missing_units")
            call.assert_awaited_once()

    async def test_stale_checkpoint_with_missing_units_is_not_reused(self):
        route = self.app._inference_route("loopweaver", None, "/w/p", "/w/g")
        key = llms.checkpoint_key(self.row, route)
        stale = dict(
            self.row,
            final_text="#*# Week 1: One.#*# Week 2: Two.",
            weekly_plan=[
                {"week_id": "Week 1", "events": "One", "diary_entry": "One."},
                {"week_id": "Week 2", "events": "Two", "diary_entry": "Two."},
            ],
        )
        (self.folder / f"checkpoint_{key}.json").write_text(json.dumps(stale), encoding="utf-8")

        complete = self.complete_result()
        with patch.object(self.app.LoopWeaver, "async_generate", AsyncMock(return_value=complete)) as call:
            out1 = await self.app.process_example(
                None, self.row, self.sem, self.folder, plan_model="/w/p", gen_model="/w/g"
            )
            out2 = await self.app.process_example(
                None, self.row, self.sem, self.folder, plan_model="/w/p", gen_model="/w/g"
            )
            self.assertEqual(out1, complete)
            self.assertEqual(out2, complete)
            call.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
