#!/usr/bin/env python3
"""
Stage 1 Offline Audit for Red S05 (Out-of-Range Check Keys W53-W55 in Menu Week).

Verifies datasets/test/data.json out-of-range keys (6,322 raw vs 6,316 legal) and,
when given a saved generation file, compares raw vs bounded matchable coverage offline
without calling vLLM.
"""

import argparse
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "evaluation" / "Constraont_Acc"))
import common  # noqa: E402


def audit_dataset(dataset_path: Path) -> None:
    rows = common.load_rows(str(dataset_path))
    raw_summary = common.summarize(rows, [], enforce_bounds=False)
    legal_summary = common.summarize(rows, [], enforce_bounds=True)

    print(f"Dataset: {dataset_path} (n={len(rows)})")
    print(f"  Raw expected checks   : {raw_summary['expected']} (total={sum(raw_summary['expected'].values())})")
    print(f"  Legal expected checks : {legal_summary['expected']} (total={sum(legal_summary['expected'].values())})")
    print(f"  Out-of-range count    : {legal_summary['out_of_range_count']}")
    for item in legal_summary["out_of_range_skipped"]:
        print(
            f"    - Test #{item['row_id_1based']} (idx={item['row_index']}, {item['type']}, "
            f"max={item['number']}): checks_{item['kind']}['{item['key']}']"
        )
    raw_total = sum(raw_summary["expected"].values())
    legal_total = sum(legal_summary["expected"].values())
    if raw_total:
        print(
            f"  Max legal coverage over raw denominator: "
            f"{legal_total}/{raw_total} = {100.0 * legal_total / raw_total:.5f}% (rounds to {100.0 * legal_total / raw_total:.2f}%)"
        )


def audit_sample(sample_path: Path, mode: str) -> None:
    rows = common.load_rows(str(sample_path))

    for label, enforce in [("RAW", False), ("LEGAL", True)]:
        get_units = (
            (lambda r, enforce_bounds=enforce: common.get_units_output_blocks(r, enforce_bounds=enforce_bounds))
            if mode == "baseline"
            else (lambda r, enforce_bounds=enforce: common.get_units_structured(r, stage="generation", enforce_bounds=enforce_bounds))
        )
        prompts, refs = common.build_prompts(rows, get_units, enforce_bounds=enforce)
        fake_labels = [{"kind": kind, "label": "no"} for _, kind, _ in refs]
        summ = common.summarize(rows, fake_labels, enforce_bounds=enforce)
        print(
            f"  [{label}] matchable={summ['n_prompts']}/{sum(summ['expected'].values())} "
            f"coverage={summ['coverage']}"
        )


def _integer_id(value, field):
    if type(value) is int or (isinstance(value, str) and value.isdecimal()):
        return int(value)
    raise ValueError(f"Expected an integer {field}, got {value!r}")


def _load_run(path, raw_keys, legal_keys, scope=None, method_key=None):
    """Validate one native report or an explicitly identified legacy log."""
    records = common.load_rows(path)
    summary = {}
    if len(records) == 1 and isinstance(records[0], dict) and "per_check_records" in records[0]:
        summary = records[0]
        records = summary["per_check_records"]
    if not isinstance(records, list):
        raise ValueError(f"{path}: expected a per_check_records list")
    if scope not in (None, "raw", "legal"):
        raise ValueError("scope must be raw or legal")
    if "enforce_bounds" not in summary and scope is None:
        raise ValueError(f"{path}: missing enforce_bounds; specify --scope raw or --scope legal")
    legal_only = summary.get("enforce_bounds", scope == "legal")
    if type(legal_only) is not bool or (scope is not None and legal_only != (scope == "legal")):
        raise ValueError(f"{path}: invalid or conflicting enforce_bounds")
    method = summary.get("method", method_key)
    if method_key is not None and method != method_key:
        raise ValueError(f"{path}: expected method {method_key!r}, got {method!r}")
    if method is not None and (not isinstance(method, str) or not method.strip()):
        raise ValueError(f"{path}: invalid method key")
    allowed = legal_keys if legal_only else raw_keys
    seen = set()
    labels = {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError(f"{path}: expected a judgment object")
        if record.get("method", method) != method:
            raise ValueError(f"{path}: unexpected method in a per-check record")
        if record.get("enforce_bounds", legal_only) is not legal_only:
            raise ValueError(f"{path}: scope mismatch in a per-check record")
        ri = _integer_id(record.get("row_index", record.get("index")), "row_index")
        if "index" in record and _integer_id(record["index"], "index") != ri:
            raise ValueError(f"{path}: row_index and index disagree in judgment for row {ri}")
        kind = record.get("kind")
        unit = _integer_id(record.get("unit"), "unit")
        key = (ri, kind, unit)
        if kind not in common.KINDS or key not in allowed:
            raise ValueError(f"{path}: unknown or out-of-scope check {key}")
        if key in seen:
            raise ValueError(f"{path}: duplicate check {key}")
        seen.add(key)

        raw = record.get("raw")
        answer = raw if raw is not None else record.get("label")
        judged = record.get("judged", True)
        if type(judged) is not bool or (not judged and answer is not None):
            raise ValueError(f"{path}: inconsistent judged flag for {key}")
        if not judged:
            continue
        if answer is None:
            raise ValueError(f"{path}: missing response for {key}; mark unmatched checks judged=false")
        label = common.parse_yes_no(answer)
        if raw is not None and "label" in record and common.parse_yes_no(record["label"]) != label:
            raise ValueError(f"{path}: raw response and saved label disagree for {key}")
        labels[key] = {"row_index": ri, "kind": kind, "unit": unit, "raw": raw, "label": label}

    return {"legal_only": legal_only, "labels": labels, "method": method, "summary": summary}


def _percent(value):
    return "N/A" if value is None else f"{value:.2f}%"


def _macro_stats(summaries, denominator):
    # A missing category in any run leaves the repeated-run macro undefined.
    if any(not all(s[denominator].values()) for s in summaries):
        return "N/A (SD N/A)"
    values = [common.mean_accuracy(s["yes"], s[denominator]) for s in summaries]
    if len(values) == 1:
        return f"{_percent(values[0])} (SD N/A)"
    return f"{statistics.mean(values):.2f}±{statistics.stdev(values):.2f}%"


def audit_judgments(judgment_paths, dataset_path: Path, scope=None, method_key=None) -> None:
    """Recompute scores on the dataset's canonical checks, respecting each run's bounds."""
    paths = [Path(p) for p in judgment_paths]
    if not paths or any(p.samefile(q) for i, p in enumerate(paths) for q in paths[:i]):
        raise ValueError("provide a distinct judgment file per run")
    dataset_rows = common.load_rows(str(dataset_path))
    raw_keys = set()
    legal_keys = set()
    for ri, row in enumerate(dataset_rows):
        for kind in common.KINDS:
            for key in row["checks_" + kind]:
                check = (ri, kind, int(key))
                if check in raw_keys:
                    raise ValueError(f"duplicate canonical dataset key {check}")
                raw_keys.add(check)
                if common.is_valid_unit_id(int(key), row, enforce_bounds=True):
                    legal_keys.add(check)

    runs = [_load_run(p, raw_keys, legal_keys, scope, method_key) for p in paths]
    traced = common.validate_identities([r["summary"] for r in runs])
    methods = {run["method"] for run in runs}
    if len(runs) > 1 and (None in methods or len(methods) != 1):
        raise ValueError("repeated runs require one method; supply --method-key for unkeyed logs")
    samples = [run["summary"].get("sample") for run in runs]
    if not traced and any(s != samples[0] for s in samples):
        raise ValueError("saved output paths differ across repeated evaluations")
    for path, run in zip(paths, runs):
        original = run["summary"]
        checked = common.summarize(dataset_rows, run["labels"].values(), enforce_bounds=run["legal_only"])
        checked["n_rows"] = len(dataset_rows)
        for name in ("n_rows", "n_prompts", "expected", "judged", "yes", "invalid_count"):
            if name in original and original[name] != checked[name]:
                raise ValueError(f"{path}: inconsistent {name} for this dataset and log")
    # A repeated judgment may change the answer, but not which saved units matched.
    for keys, selected in ((legal_keys, runs), (raw_keys, [r for r in runs if not r["legal_only"]])):
        if len({frozenset(keys.intersection(r["labels"])) for r in selected}) > 1:
            raise ValueError("matched check IDs differ across repeated runs")
    print(f"  Method: {runs[0]['method'] or 'unspecified (single run)'}")
    print('  Responses labeled invalid are counted in judged and treated as failures (label != "yes"). '
          'Duplicate and unknown keys are rejected.')
    if any(run["legal_only"] for run in runs):
        print("  Raw/OOR judgments are not present in legal-only logs (enforce_bounds=True). "
              "Those runs contribute only to LEGAL.")

    for label, enforce, keys in [("RAW", False, raw_keys), ("LEGAL", True, legal_keys)]:
        selected = [(i, run) for i, run in enumerate(runs, 1) if enforce or not run["legal_only"]]
        if not selected:
            continue
        summaries = []
        oor_hits = {}
        for i, run in selected:
            labels = [r for key, r in run["labels"].items() if key in keys]
            summaries.append(common.summarize(dataset_rows, labels, enforce_bounds=enforce))
            if not enforce:
                oor_hits[i] = [r for key, r in run["labels"].items() if key not in legal_keys]

        coverage = statistics.mean(100.0 * s["n_prompts"] / len(keys) for s in summaries) if keys else None
        oor_counts = f"oor_hits={[len(hits) for hits in oor_hits.values()]} " if oor_hits else ""
        print(
            f"  [{label} ({len(keys):,})] runs={len(selected)} expected={len(keys)} "
            f"cov={_percent(coverage)} cond={_macro_stats(summaries, 'judged')} "
            f"strict={_macro_stats(summaries, 'expected')} {oor_counts}"
            f"invalid={[s['invalid_count'] for s in summaries]}"
        )
        for (i, _), summary in zip(selected, summaries):
            for kind in common.KINDS:
                print(
                    f"    run {i} {kind}: expected={summary['expected'][kind]} "
                    f"judged={summary['judged'][kind]} yes={summary['yes'][kind]} "
                    f"cov={_percent(summary['coverage'][kind])} "
                    f"cond={_percent(summary['acc_conditional'][kind])} "
                    f"strict={_percent(summary['acc_strict'][kind])}"
                )
            if oor_hits.get(i):
                print(f"    OOR hit details (run {i}): {oor_hits[i]}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 1 S05 offline audit for out-of-range check keys.")
    ap.add_argument("--dataset", default=str(ROOT / "datasets" / "test" / "data.json"))
    ap.add_argument("--sample", help="Optional saved model output JSON/JSONL to compare raw vs legal structural coverage")
    ap.add_argument("--mode", choices=("baseline", "structured"), default="structured")
    ap.add_argument("--judgments", nargs="+", help="Evaluation summary JSON or per-check JSON array/JSONL files")
    ap.add_argument("--scope", choices=("raw", "legal"), help="Required for logs without enforce_bounds")
    ap.add_argument("--method-key", help="Require this method; identifies unkeyed legacy logs")
    args = ap.parse_args()

    audit_dataset(Path(args.dataset))
    if args.sample:
        print(f"\nSample structural coverage comparison: {args.sample} (mode={args.mode})")
        audit_sample(Path(args.sample), args.mode)
    if args.judgments:
        print(f"\nReal judgment recomputation ({len(args.judgments)} runs):")
        try:
            audit_judgments(args.judgments, Path(args.dataset), scope=args.scope, method_key=args.method_key)
        except (OSError, ValueError) as exc:
            ap.error(str(exc))


if __name__ == "__main__":
    main()
