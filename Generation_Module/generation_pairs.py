"""CPU-only checks on already ranked generation pairs, with no reselection."""
import json
import logging
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.Constraont_Acc.common import BODY, classify_exclusion

logger = logging.getLogger(__name__)

_TARGET_FIELDS = (
    "week_id", "floor_id", "block_id",
    "events", "dishes", "purpose", "use",
    "diary_entry", "week_menu", "plan",
)
_STATUS_FIELDS = ("generation_status", "is_fallback")
_FORBIDDEN = {
    "reward", "advantage", "chosen_reward", "rejected_reward", "chosen_advantage",
    "rejected_advantage", "length_requirement", "raw_response", "fallback_template",
    *_STATUS_FIELDS,
}


def _target(value):
    """Plain text can be a legacy plan summary. Require a verifiable prose field."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return {}
    return value if isinstance(value, dict) else {}


def _strip_metadata(value):
    if isinstance(value, dict):
        return {k: _strip_metadata(v) for k, v in value.items() if k not in _FORBIDDEN}
    if isinstance(value, list):
        return [_strip_metadata(v) for v in value]
    return value


def sanitize_generation_target(target, *, keep_status=False):
    """Keep statuses only in compact on-disk records pending the trainer's checks."""
    target = _target(target)
    keys = _TARGET_FIELDS + _STATUS_FIELDS if keep_status else _TARGET_FIELDS
    clean = {key: _strip_metadata(target[key]) for key in keys if key in target}
    return json.dumps(clean, ensure_ascii=False)


def compact_pair(pair):
    """Preserve generated prose instead of converting a pair to planning targets."""
    record = {key: pair[key] for key in ("id", "type", "prompt") if key in pair}
    for side in ("chosen", "rejected"):
        record[side] = sanitize_generation_target(pair.get(side), keep_status=True)
    return record


def extract_prose_body(target, plan_type=""):
    """Read only the generated field for this task, never the retained plan."""
    target = _target(target)
    key = BODY["generation"].get("Menu Week" if plan_type == "Menu" else plan_type)
    text = target.get(key)
    return text.strip() if isinstance(text, str) else ""


def filter_generation_pairs(data):
    """Assign one exclusion reason per input pair, in the order shown below."""
    if not isinstance(data, list):
        raise ValueError("Expected a JSON list of constructed generation pairs")
    counts = dict(constructed=len(data), failed=0, missing=0, marker_only=0, identical=0, retained=0)
    kept = []
    for i, pair in enumerate(data):
        if not isinstance(pair, dict):
            raise ValueError(f"Expected a generation pair object at index {i}")
        plan_type = str(pair.get("type", ""))
        chosen, rejected = (_target(pair.get(side)) for side in ("chosen", "rejected"))
        if any(t.get("generation_status", "ok") != "ok" or t.get("is_fallback")
               for t in (chosen, rejected)):
            counts["failed"] += 1
            continue
        texts = [extract_prose_body(t, plan_type) for t in (chosen, rejected)]
        excluded = [classify_exclusion(text) for text in texts]
        if "empty" in excluded:
            counts["missing"] += 1
        elif "completion_marker_only" in excluded:
            counts["marker_only"] += 1
        elif texts[0] == texts[1]:
            counts["identical"] += 1
        else:
            kept.append({
                "type": plan_type, "prompt": str(pair.get("prompt", "")),
                "chosen": sanitize_generation_target(chosen),
                "rejected": sanitize_generation_target(rejected),
            })
    counts["retained"] = len(kept)
    return kept, counts


def load_and_process_json(json_path, split="train"):
    """Log counts before loading a model. An empty training split cannot train DPO."""
    with open(json_path, encoding="utf-8") as f:
        kept, counts = filter_generation_pairs(json.load(f))
    summary = " ".join(f"{name}={n}" for name, n in counts.items())
    logger.info("Generation pairs (%s) %s %s", split, json_path, summary)
    if split == "train" and not kept:
        raise ValueError(f"No usable generation training pairs in {json_path}: {summary}. "
                         "Check generation statuses and export structured pairs from reward records.")
    return kept
