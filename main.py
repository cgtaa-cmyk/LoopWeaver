import argparse
import logging
from LoopWaver_model.LoopWeaver import LoopWeaver
from LoopWaver_model.BaselineGen import BaselineGen
import json
import asyncio
import tempfile
from copy import deepcopy
from pathlib import Path
from llms.llms import ModelConfigError, checkpoint_key, route_fingerprint
from evaluation.Constraont_Acc.common import (
    BODY,
    DEFAULT_TYPE_LIMITS,
    FIELD,
    ID_KEY,
    classify_exclusion,
    parse_unit_id,
)
import os
from tqdm.asyncio import tqdm


def _inference_route(generator_type, model, plan_model, gen_model):
    if generator_type == "loopweaver":
        return route_fingerprint(plan=plan_model, gen=gen_model)
    if generator_type == "base":
        return route_fingerprint(base=model)
    raise ModelConfigError(f"Unsupported generator {generator_type!r}")


def _expected_unit_count(example):
    """Use the requested count, falling back to the task default only if absent."""
    count = example.get("number")
    if count is None:
        return DEFAULT_TYPE_LIMITS.get(example.get("type"))
    if isinstance(count, str):
        try:
            count = int(count)
        except ValueError:
            return None
    return count if type(count) is int and count > 0 else None


def _failure_reason(row, example=None, generator_type="loopweaver"):
    """Apply the same completeness checks when saving and resuming a run."""
    if not isinstance(row, dict) or row.get("error"):
        return "invalid_result"
    reason = classify_exclusion(row.get("final_text"))
    if reason:
        return reason
    if example is None:
        example = row
    if row.get("prompt") != example.get("prompt"):
        return "invalid_result"
    if generator_type == "base":
        # Direct generation has no structured plan or per-unit generation status.
        return None

    # A malformed checkpoint cannot redefine its own expected type or size.
    plan_type = example.get("type")
    if not isinstance(plan_type, str) or plan_type not in FIELD or row.get("type") != plan_type:
        return "invalid_result"
    expected_count = _expected_unit_count(example)
    if not expected_count or _expected_unit_count(row) != expected_count:
        return "invalid_result"

    units = row.get(FIELD[plan_type])
    if not isinstance(units, list) or not units:
        return "missing_units"
    id_key = ID_KEY[plan_type]
    body_key = BODY["generation"][plan_type]
    valid_ids = set()
    for unit in units:
        if (not isinstance(unit, dict) or unit.get("generation_status", "ok") != "ok"
                or unit.get("is_fallback") or classify_exclusion(unit.get(body_key))):
            return "failed_units"
        uid = parse_unit_id(plan_type, unit.get(id_key))
        if uid is None or not (1 <= uid <= expected_count) or uid in valid_ids:
            return "missing_units"
        valid_ids.add(uid)
    if len(valid_ids) != expected_count:
        return "missing_units"
    return None


def _save_result(directory, key, row, reason):
    """Write failures as separate evidence, never as resumable successes."""
    folder = Path(directory) / "failures" if reason else Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    data = {"reason": reason, "result": row} if reason else row
    with tempfile.NamedTemporaryFile(mode="w", dir=folder, prefix=key + "_",
                                     suffix=".json", encoding="utf-8", delete=False) as f:
        json.dump(data, f, ensure_ascii=False)
    if not reason:
        os.replace(f.name, folder / f"checkpoint_{key}.json")


async def process_example(model, example, semaphore, checkpoint_dir, generator_type="loopweaver",
                          plan_model=None, gen_model=None):
    route = _inference_route(generator_type, model, plan_model, gen_model)
    key = checkpoint_key(example, route)
    checkpoint_file = Path(checkpoint_dir) / f"checkpoint_{key}.json"
    if checkpoint_file.is_file():
        try:
            cached = json.loads(checkpoint_file.read_text(encoding="utf-8"))
            if not _failure_reason(cached, example, generator_type):
                return cached
            logging.warning("Ignoring invalid checkpoint %s", key)
        except (OSError, ValueError) as exc:
            logging.warning("Unreadable checkpoint %s: %s", key, exc)

    for attempt in range(1, 4):
        try:
            # Agents may mutate their inputs. Keep the row used to derive the key intact.
            if generator_type == "loopweaver":
                result = await LoopWeaver.async_generate(plan_model, gen_model, deepcopy(example), semaphore)
            else:
                result = await BaselineGen.async_generate(model, deepcopy(example), semaphore)
            break
        except ModelConfigError:
            raise
        except Exception as exc:
            if attempt == 3:
                _save_result(checkpoint_dir, key, example, type(exc).__name__)
                raise
            logging.warning("Attempt %d failed for %s: %s", attempt, key, type(exc).__name__)
            await asyncio.sleep(attempt)

    # Keep incomplete rows in the output for denominator accounting.
    _save_result(checkpoint_dir, key, result, _failure_reason(result, example, generator_type))
    return result


async def main():
    parser = argparse.ArgumentParser(description="Example script with command-line arguments.")
    
    parser.add_argument("--generator", type=str, choices=["loopweaver", "base"], default="loopweaver",
                      help="'loopweaver' = Plan_train -> Gen_train; 'base' = direct generation (default: loopweaver)")
    parser.add_argument("--model", type=str, default=None,
                      help="base model name (required when generator=base)")
    parser.add_argument("--plan_model", type=str, default=None,
                      help="LoopWeaver planning model name Plan_train (required when generator=loopweaver)")
    parser.add_argument("--gen_model", type=str, default=None,
                      help="LoopWeaver generation model name Gen_train (required when generator=loopweaver)")
    parser.add_argument("--dataset_dir", type=str, help="Specify the dataset directory", required=True)
    parser.add_argument("--output_dir", type=str, help="Specify the output directory", required=True)
    parser.add_argument("--checkpoint_dir", help="Directory for this run's checkpoints. "
                        "Use a fresh directory to generate new outputs.")

    args = parser.parse_args()
    generator_type = args.generator
    model = args.model
    plan_model = args.plan_model
    gen_model = args.gen_model
    dataset_dir = args.dataset_dir

    if generator_type == "loopweaver":
        if not plan_model or not gen_model:
            parser.error("--generator loopweaver requires --plan_model and --gen_model")
    else:
        if not model:
            parser.error("--generator base requires --model")
    
    _inference_route(generator_type, model, plan_model, gen_model)
    dataset = []
    logging.info(f"Loading dataset from {dataset_dir}")
    with open(dataset_dir, 'r', encoding="utf-8") as file:
        dataset = json.load(file)

    print(len(dataset))
    
    dataset_name = os.path.splitext(os.path.basename(dataset_dir))[0]
    if generator_type == "loopweaver":
        model_name = f"{os.path.basename(plan_model)}_{os.path.basename(gen_model)}"
    else:
        model_name = os.path.basename(model)
    checkpoint_dir = args.checkpoint_dir or os.path.join(
        "longGenBench_output", model_name, f"{generator_type}_checkpoints_{dataset_name}"
    )
    os.makedirs(checkpoint_dir, exist_ok=True)

    semaphore = asyncio.Semaphore(100)

    tasks = [process_example(model, example, semaphore, checkpoint_dir, generator_type,
                             plan_model, gen_model) for example in dataset]
    final_outputs = await tqdm.gather(*tasks, desc=f"Processing {dataset_name}")
    
    for output in final_outputs:
        if isinstance(output, Exception):
            raise output
    
    logging.info(f"Writing output to {args.output_dir}")
    with open(args.output_dir, 'w') as file:
        json.dump(final_outputs, file)

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
        ]
    )
    
    asyncio.run(main())
