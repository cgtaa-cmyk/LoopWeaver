"""Offline configuration and checkpoint tests. No SDK, weights or credentials required."""
import asyncio
import json
import os
import sys
import unittest
from contextlib import asynccontextmanager
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from llms import llms


class RoutingGuardTests(unittest.IsolatedAsyncioTestCase):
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
        self.row = {"prompt": "A", "type": "Week", "number": 52}
        self.sem = asyncio.Semaphore(1)

    def complete_result(self):
        units = [{"week_id": f"Week {n}", "diary_entry": "A good week."}
                 for n in range(1, self.row["number"] + 1)]
        text = "".join(f"#*# {u['week_id']}:{u['diary_entry']}" for u in units)
        return dict(self.row, final_text=text, weekly_plan=units)

    async def process(self, plan="/weights/plan", gen="/weights/gen"):
        return await self.app.process_example(
            None, self.row, self.sem, self.folder, plan_model=plan, gen_model=gen
        )

    async def test_checkpoint_conflict_precedes_calls_and_cache_lookup(self):
        valid = self.complete_result()
        with patch.object(self.app.LoopWeaver, "async_generate", AsyncMock(return_value=valid)) as call:
            os.environ["LOOPWEAVER_PLAN_MODEL_ID"] = "wrong"
            with self.assertRaises(llms.ModelConfigError):
                await self.process()
            self.assertEqual(list(self.folder.iterdir()), [])
            call.assert_not_awaited()
            del os.environ["LOOPWEAVER_PLAN_MODEL_ID"]
            self.assertEqual(await self.process(), valid)
            os.environ["LOOPWEAVER_GEN_MODEL_ID"] = "wrong"
            with self.assertRaises(llms.ModelConfigError):
                await self.process()
            call.assert_awaited_once()

    async def test_cache_is_bound_to_input_route_and_runtime_settings(self):
        with patch.object(self.app.LoopWeaver, "async_generate", AsyncMock(
                return_value=self.complete_result())) as call:
            await self.process()
            await self.process()
            call.assert_awaited_once()
            await self.process(plan="/elsewhere/plan")
            os.environ["LOOPWEAVER_GEN_API_BASE"] = "http://localhost:8300/v1"
            await self.process()
            os.environ["LOOPWEAVER_PLAN_MAX_TOKENS"] = "11500"
            await self.process()
            os.environ["LOOPWEAVER_DISABLE_REFINE"] = "1"
            await self.process()
            self.row["checks_once"] = {"3": "A birthday"}
            await self.process()
            self.assertEqual(call.await_count, 6)

    async def test_incomplete_results_are_retained_and_not_resumed(self):
        empty = dict(self.row, final_text="*** finished ***")
        partial = dict(self.row, final_text="Some text.",
                       weekly_plan=[{"generation_status": "failed"}])
        valid = self.complete_result()
        with patch.object(self.app.LoopWeaver, "async_generate",
                          AsyncMock(side_effect=[empty, partial, valid])) as call:
            self.assertEqual(await self.process(), empty)
            self.assertEqual(await self.process(), partial)
            self.assertFalse(list(self.folder.glob("checkpoint_*.json")))
            failures = [json.loads(p.read_text()) for p in (self.folder / "failures").glob("*.json")]
            self.assertEqual({x["reason"] for x in failures}, {"failed_units", "completion_marker_only"})
            self.assertEqual(await self.process(), valid)
            self.assertEqual(await self.process(), valid)
            self.assertEqual(call.await_count, 3)

    async def test_agent_config_errors_do_not_retry(self):
        planning = import_module("LoopWaver_model.Agents.PlanningAgent")
        filtering = import_module("LoopWaver_model.Agents.FilterAgent")
        for module, method, args in (
            (planning, planning.PlanningAgent._request_plan, ("m", "p", self.sem, "weekly_plan")),
            (filtering, filtering.FilterAgent._evaluate_and_mark_plan, ("m", {}, "p", self.sem)),
        ):
            with patch.object(module, "async_call_llm", AsyncMock(side_effect=llms.ModelConfigError())) as call:
                with self.assertRaises(llms.ModelConfigError):
                    await method(*args)
                call.assert_awaited_once()

    async def test_preflight_uses_only_active_roles(self):
        os.environ["LOOPWEAVER_FILTER_MAX_TOKENS"] = "bad"
        os.environ["LOOPWEAVER_PLAN_MODEL_ID"] = "other"
        self.assertTrue(llms.route_fingerprint(base="/weights/base"))
        with self.assertRaises(llms.ModelConfigError):
            llms.route_fingerprint(filter="/weights/filter")
        with self.assertRaises(llms.ModelConfigError):
            await llms.async_call_llm("/weights/plan", "p", role="plan")
        os.environ["LOOPWEAVER_ALLOW_MODEL_ALIAS"] = "1"
        self.assertEqual(llms.resolve_route("/weights/plan", "plan").served, "other")
        os.environ["LOOPWEAVER_API_MODEL_ID"] = "ignore"
        self.assertEqual(llms.resolve_route("Qwen2.5-7B-Instruct", "base").max_tokens, 16384)
        self.assertNotEqual(llms.resolve_route("Qwen2.5-7B-Instruct", "base").served, "ignore")

    async def test_resolved_route_is_the_route_sent_to_the_client(self):
        requested = []

        @asynccontextmanager
        async def fake_client(url, key):
            requested.append((url, key))
            yield object()

        msg = SimpleNamespace(content="test reply")
        reply = SimpleNamespace(choices=[SimpleNamespace(message=msg)])
        os.environ.update(LOOPWEAVER_GEN_MODEL_ID="served-id",
                          LOOPWEAVER_GEN_API_BASE="http://localhost:9001/v1",
                          LOOPWEAVER_GEN_API_KEY="test-only",
                          LOOPWEAVER_GEN_SEGMENT_MAX_TOKENS="780")
        with patch.object(llms, "get_client", fake_client), patch.object(
            llms, "_make_api_call", AsyncMock(return_value=reply)
        ) as call:
            output = await llms.async_call_llm("short-name", "revise this floor plan", role="gen")
            self.assertEqual(output, "test reply")
            self.assertEqual(requested, [("http://localhost:9001/v1", "test-only")])
            self.assertEqual(call.await_args.kwargs["model"], "served-id")
            self.assertEqual(call.await_args.kwargs["max_tokens"], 780)
            self.assertNotIn("test-only", repr(llms.resolve_route("short-name", "gen")))

    async def test_offline_preflight_fails_before_sampling(self):
        filtering = import_module("Planning_Module.Filter_example_use")
        os.environ["LOOPWEAVER_FILTER_MODEL_ID"] = "conflicting"
        with patch.object(filtering.PlanningAgent, "async_create_hierarchy", AsyncMock()) as plan:
            with self.assertRaises(llms.ModelConfigError):
                await filtering.process_example("/weights/plan", self.row, self.sem, self.folder)
            plan.assert_not_awaited()
            self.assertEqual(list(self.folder.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
