#!/usr/bin/env python3
"""
Stage 1 Historical Run Self-Check for Red C01, C02, C03.

Point this script at your historical training output root (e.g., training_output/seed_run)
to verify in 5 seconds:
  - C01: whether planning high_quality_pairs.json lacked plan_field (triggering chosen-in-prompt fallback)
  - C02: whether generation high_quality_pairs.json serialized reward/advantage inside chosen/rejected
  - C03: whether generation DPO adapter_config.json initialized from BASE_MODEL_PATH or plan_train_merged
"""

import argparse
import json
import os
from pathlib import Path
from typing import Any

PLAN_FIELDS = ("weekly_plan", "floor_plan", "block_plan", "plan")
FORBIDDEN_KEYS = ("reward", "advantage")


def _contains_forbidden_key(obj: Any) -> bool:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in FORBIDDEN_KEYS or _contains_forbidden_key(v):
                return True
        return False
    if isinstance(obj, list):
        return any(_contains_forbidden_key(v) for v in obj)
    if isinstance(obj, str):
        return ("'reward':" in obj or '"reward":' in obj or "'advantage':" in obj or '"advantage":' in obj)
    return False


def inspect_planning_pairs(path: Path) -> None:
    print(f"\n[C01 Check] Planning pairs: {path}")
    if not path.exists():
        print("  NOT FOUND (pass --plan-pairs explicitly if stored elsewhere)")
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    if not data:
        print("  EMPTY FILE")
        return
    total = len(data)
    with_plan_field = sum(1 for item in data if isinstance(item, dict) and any(k in item for k in PLAN_FIELDS))
    missing_plan_field = total - with_plan_field
    sample_keys = list(data[0].keys()) if isinstance(data[0], dict) else []
    print(f"  total={total}, with_plan_field={with_plan_field}, missing_plan_field={missing_plan_field}, sample[0] keys={sample_keys}")
    if missing_plan_field == 0:
        print("  RESULT: Explicit plan field PRESENT in all records (still verify trainer uses the current prompt template, not legacy YES/NO).")
    else:
        print(f"  RESULT: Explicit plan field ABSENT in {missing_plan_field}/{total} records -> legacy trainer would hit chosen-in-prompt fallback (C01).")


def inspect_generation_pairs(path: Path) -> None:
    print(f"\n[C02 Check] Generation pairs: {path}")
    if not path.exists():
        print("  NOT FOUND (pass --gen-pairs explicitly if stored elsewhere)")
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    if not data:
        print("  EMPTY FILE")
        return
    total = len(data)
    leaked = 0
    for item in data:
        if not isinstance(item, dict):
            continue
        if _contains_forbidden_key(item.get("chosen")) or _contains_forbidden_key(item.get("rejected")):
            leaked += 1
    sample_keys = list(data[0].keys()) if isinstance(data[0], dict) else []
    print(f"  total={total}, records_with_reward_or_advantage_in_target={leaked}, sample[0] keys={sample_keys}")
    if leaked > 0:
        print(
            f"  RESULT: {leaked}/{total} raw pairs contain reward/advantage inside chosen/rejected. "
            "Legacy trainer serialized these directly (C02); Generation_Module/generation_pairs.py strips them recursively and enforces distinct, non-empty prose in sanitized records."
        )
    else:
        print("  RESULT: 0 records contain reward/advantage in chosen/rejected targets.")


def inspect_generation_adapter(path: Path, base_model_path: str = "", plan_merged_path: str = "") -> None:
    print(f"\n[C03 Check] Generation LoRA adapter_config: {path}")
    if not path.exists():
        print("  NOT FOUND (pass --gen-adapter-config explicitly if stored elsewhere)")
        return
    cfg = json.loads(path.read_text(encoding="utf-8"))
    base = str(cfg.get("base_model_name_or_path", "<missing>"))
    norm_base = os.path.normpath(base) if base != "<missing>" else base
    print(f"  base_model_name_or_path = {base}")
    if plan_merged_path and norm_base == os.path.normpath(plan_merged_path):
        print("  RESULT: EXACT MATCH to --plan-merged-path -> chained from planning checkpoint.")
    elif base_model_path and norm_base == os.path.normpath(base_model_path):
        print("  RESULT: EXACT MATCH to --base-model-path -> initialized independently from base checkpoint.")
    else:
        print(
            "  RESULT: Recorded base_model_name_or_path cannot be classified solely by path substring; "
            "pass --base-model-path and --plan-merged-path (or compare model weight SHA-256) to verify chaining."
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Historical training audit for C01, C02, C03 (full-file scan).")
    ap.add_argument("--run-dir", help="Training output root (e.g., training_output/seed_run)")
    ap.add_argument("--plan-pairs", help="Override path to planning high_quality_pairs.json")
    ap.add_argument("--gen-pairs", help="Override path to generation high_quality_pairs.json")
    ap.add_argument("--gen-adapter-config", help="Override path to generation DPO adapter_config.json")
    ap.add_argument("--base-model-path", default="", help="Expected raw base model path for exact C03 comparison")
    ap.add_argument("--plan-merged-path", default="", help="Expected merged planning checkpoint path for exact C03 comparison")
    args = ap.parse_args()

    root = Path(args.run_dir) if args.run_dir else Path(".")
    plan_pairs = Path(args.plan_pairs) if args.plan_pairs else root / "planning" / "train" / "high_quality_pairs.json"
    gen_pairs = Path(args.gen_pairs) if args.gen_pairs else root / "generation" / "train" / "high_quality_pairs.json"
    gen_adapter = Path(args.gen_adapter_config) if args.gen_adapter_config else root / "generation" / "DPO_output" / "adapter_config.json"

    inspect_planning_pairs(plan_pairs)
    inspect_generation_pairs(gen_pairs)
    inspect_generation_adapter(gen_adapter, args.base_model_path, args.plan_merged_path)


if __name__ == "__main__":
    main()
