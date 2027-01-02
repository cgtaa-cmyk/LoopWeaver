"""Offline checks for planning targets and the inclusive preference cutoff."""
import json
import sys
import unittest
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch


def ranked(high, low):
    units = [{"floor_id": "Floor 1", "purpose": "Museum", "reward": high},
             {"floor_id": "Floor 2", "purpose": "Lobby", "reward": low}]
    return dict(type="Floor", prompt="Plan the floors.", filter_decision="accept",
                floor_plan=units, reward_stats={}, max_reward_steps=units[:1],
                min_reward_steps=units[1:])


class PlanningPairTests(unittest.TestCase):
    def setUp(self):
        modules = patch.dict(sys.modules, {
            "json_repair": SimpleNamespace(repair_json=lambda s: s),
            "tqdm": SimpleNamespace(tqdm=lambda it, **kwargs: it),
        })
        modules.start()
        self.addCleanup(modules.stop)
        self.agent = import_module("LoopWaver_model.Agents.DPODataAgent").DPODataAgent

    def test_coexisting_event_fields_are_retained_once(self):
        event = dict(event="Travel", event_name="Orlando", name="Orlando",
                     description="Family trip", details="Museum", reward=1.0)
        text = self.agent.extract_content_text(dict(week_id="Week 1", events=[event]), "Week")
        for value in ("Week 1", "Travel", "Orlando", "Family trip", "Museum"):
            self.assertEqual(text.count(value), 1)
        self.assertNotIn("reward", text)

    def test_raw_and_wrapped_headings_are_not_targets(self):
        for kind, heading in [
            ("Floor", "Floor 2"), ("Floor", "#*# Floor 2: *** finished ***"),
            ("Week", "Week 4 (January 22 - January 28)"), ("Menu Week", "Menu Week 2:"),
            ("Block", "Block 1 (0, 0)"), ("Block", "(0, 0)"), ("Floor", "2"),
        ]:
            for value in (heading, {"content": heading, "reward": 0.7}):
                with self.subTest(value=value):
                    self.assertEqual(self.agent.extract_content_text(value, kind), "")
            body = heading.split("***")[0].strip() + " Art studio"
            self.assertEqual(self.agent.extract_content_text(body, kind), body)

    def test_id_only_content_with_an_explicit_id_is_rejected(self):
        step = dict(floor_id="Floor 2", purpose="Floor 2", advantage=-1)
        self.assertEqual(self.agent.extract_content_text(step, "Floor"), "")
        self.assertEqual(self.agent.extract_content_text(
            dict(floor_id="Floor 2", raw_response="noise", length_requirement=150), "Floor"), "")

    def test_compact_and_detailed_targets_are_validated_before_training(self):
        with TemporaryDirectory() as td:
            file = Path(td) / "pairs.json"
            compact = dict(type="Floor", prompt="Plan.", chosen="Floor 1: Museum", rejected="Floor 2: Lobby")
            detailed = dict(compact, chosen=dict(floor_id="Floor 1", purpose="Museum", reward=1),
                            rejected=json.dumps(dict(floor_id="Floor 2", purpose="Lobby", advantage=-1)))
            empty = dict(compact, rejected="Floor 2")
            for good in (compact, detailed):
                file.write_text(json.dumps([good, empty]), encoding="utf-8")
                self.assertEqual(self.agent.load_planning_pairs(file), [compact])
            file.write_text(json.dumps([empty]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "No usable planning"):
                self.agent.load_planning_pairs(file)
            self.assertEqual(self.agent.load_planning_pairs(file, split="dev"), [])

    def test_cutoff_is_inclusive_without_rounding_scores(self):
        for cutoff, high, low in [(0.2, 0.7, 0.5), (0.5, 0.7, 0.2)]:
            with self.subTest(cutoff=cutoff):
                inputs = [ranked(high - 1e-10, low), ranked(high, low), ranked(high + 1e-10, low)]
                pairs = self.agent.extract_dpo_pairs(inputs, cutoff)
                self.assertEqual([p["chosen_reward"] for p in pairs], [high, high + 1e-10])
                self.assertEqual([p["rejected_reward"] for p in pairs], [low, low])

    def test_ties_reversed_and_nonfinite_gaps_are_never_preferences(self):
        for value in (0.5, 0.4, float("nan"), float("inf")):
            self.assertEqual(self.agent.extract_dpo_pairs([ranked(value, 0.5)], 0), [])
        for threshold in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                self.agent.extract_dpo_pairs([], threshold)


if __name__ == "__main__":
    unittest.main()
