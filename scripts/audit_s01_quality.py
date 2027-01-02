#!/usr/bin/env python3
"""
Stage 1 Offline Audit for Red S01 (Text Quality Valid Denominators & Dual-Protocol Aggregation).

Usage:
  # Single method across 3 repeated evaluation passes:
  python3 scripts/audit_s01_quality.py \
      --method "Q7 Loop" --method-key loopweaver \
      --runs run1.json run2.json run3.json \
      --total-n 400 --require-three-runs

  # Batch mode via JSON manifest:
  # manifest.json format: {"Q0.5 Base": ["r1.json", "r2.json", "r3.json"], ...}
  python3 scripts/audit_s01_quality.py --manifest manifest.json --total-n 400 --out s01_audit_report.json
"""

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation" / "Constraont_Acc"))
from common import validate_identities

DIMS = (
    "Narrative Continuity",
    "Entity & Memory Persistence",
    "Temporal Groundedness",
    "Affective Consistency",
)
COLS = list(DIMS) + ["Overall"]


def load_json_or_jsonl(path: Path) -> Any:
    text = path.read_text(encoding="utf-8").lstrip()
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def select_method(data: Any, method_key: Optional[str]) -> str:
    """Infer a unique wrapper key once. Unkeyed legacy rows require an explicit key."""
    if method_key is None:
        if not isinstance(data, dict) or len(data) != 1:
            raise ValueError("specify --method-key for multi-method or unkeyed input")
        method_key = next(iter(data))
    if not isinstance(method_key, str) or not method_key.strip():
        raise ValueError("expected a nonempty method key")
    return method_key


def extract_rows(data: Any, method_key: Optional[str] = None) -> List[Dict[str, Any]]:
    """Accept the selected method only, even when the wrapper has just one key."""
    key = select_method(data, method_key)
    rows = data.get(key) if isinstance(data, dict) else data
    if not isinstance(rows, list):
        raise ValueError(f"expected a score list for method {key!r}")
    if any(not isinstance(r, dict) or r.get("method", key) != key for r in rows):
        raise ValueError(f"expected records for method {key!r}")
    return rows


def normalize_row(row: Dict[str, Any], scale: str = "auto") -> Optional[Dict[str, float]]:
    """Return normalized scores for one complete rubric, or None for excluded rows."""
    if not isinstance(row, dict):
        return None
    if "eligible" in row and type(row["eligible"]) is not bool:
        raise ValueError("expected a boolean eligible flag")
    sc = row.get("scores") if isinstance(row.get("scores"), dict) else row
    if row.get("eligible") is False:
        if any(sc.get(d) is not None for d in DIMS):
            raise ValueError("an excluded row contains scores")
        return None
    if not any(d in sc for d in DIMS):
        raise ValueError("missing scores: explicitly mark excluded rows eligible=false")
    raw_vals = [sc.get(d) for d in DIMS]
    if scale in ("auto", "1-5") and all(type(v) is int and 1 <= v <= 5 for v in raw_vals):
        vals = {d: (sc[d] - 1) * 25.0 for d in DIMS}
    elif scale in ("auto", "0-100") and all(
        type(v) in (int, float) and v in (0, 25, 50, 75, 100) for v in raw_vals
    ):
        vals = {d: float(sc[d]) for d in DIMS}
    else:
        raise ValueError(f"invalid scores for scale {scale}: {raw_vals!r}")
    vals["Overall"] = sum(vals[d] for d in DIMS) / len(DIMS)
    return vals


def indexed_rows(rows: List[Dict[str, Any]], path: Path, total_n: int) -> Dict[int, Dict[str, Any]]:
    indexed = {}
    for row in rows:
        idx = row.get("row_index", row.get("index")) if isinstance(row, dict) else None
        if type(idx) is not int or not 0 <= idx < total_n:
            raise ValueError(f"{path}: expected an integer row_index in [0, {total_n}), got {idx!r}")
        if "index" in row and (type(row["index"]) is not int or row["index"] != idx):
            raise ValueError(f"{path}: conflicting row_index and index for row {idx}")
        if idx in indexed:
            raise ValueError(f"{path}: duplicate row_index {idx}")
        indexed[idx] = row
    return indexed


def load_excluded_ids(path: Path, total_n: int, method_key: Optional[str], *, metadata=None) -> set:
    summary = load_json_or_jsonl(path)
    if isinstance(summary, dict) and "excluded_records" not in summary:
        if method_key is None and len(summary) == 1:
            method_key = next(iter(summary))
        summary = summary.get(method_key)
    if not isinstance(summary, dict) or not isinstance(summary.get("excluded_records"), list):
        raise ValueError(f"{path}: expected excluded_records for the selected method")
    if summary.get("method", method_key) != method_key:
        raise ValueError(f"{path}: summary method differs from {method_key!r}")
    excluded = indexed_rows(summary["excluded_records"], path, total_n)
    if any(row.get("method", method_key) != method_key for row in excluded.values()):
        raise ValueError(f"{path}: exclusion method differs from {method_key!r}")
    counts = {"total_n": total_n, "n": total_n - len(excluded), "excluded_n": len(excluded)}
    for name, expected in counts.items():
        if name in summary and (type(summary[name]) is not int or summary[name] != expected):
            raise ValueError(f"{path}: summary {name} differs from {expected}")
    if metadata is not None:
        metadata.update(summary)
    return set(excluded)


def summarize_runs(run_paths: List[Path], total_n: int, method_key: Optional[str] = None,
                   require_three_runs: bool = False, scale: str = "auto",
                   summary_paths: Optional[List[Path]] = None) -> Dict[str, Any]:
    if require_three_runs and len(run_paths) != 3:
        raise ValueError("--require-three-runs requires exactly three runs per method")
    if not run_paths or total_n <= 0:
        raise ValueError("Provide at least one run and a positive total_n")
    run_paths = [Path(p) for p in run_paths]
    if any(p.samefile(other) for i, p in enumerate(run_paths) for other in run_paths[:i]):
        raise ValueError("duplicate run path: each evaluation run must use a distinct file")
    if summary_paths is not None and len(summary_paths) != len(run_paths):
        raise ValueError("provide one summary per run")
    cond_per_run = {c: [] for c in COLS}
    strict_per_run = {c: [] for c in COLS}
    valid_counts = []
    empty_or_invalid_counts = []
    reference_ids = None
    selected_method = method_key
    reports = []

    for i, p in enumerate(run_paths):
        data = load_json_or_jsonl(p)
        if isinstance(data, list) and method_key is None:
            raise ValueError(f"{p}: unkeyed rows require --method-key")
        selected_method = select_method(data, selected_method)
        rows = indexed_rows(extract_rows(data, selected_method), p, total_n)
        valid_rows = {}
        for idx, row in rows.items():
            try:
                scores = normalize_row(row, scale)
            except ValueError as exc:
                raise ValueError(f"{p}: row_index {idx}: {exc}") from exc
            if scores is not None:
                valid_rows[idx] = scores

        valid_ids = set(valid_rows)
        excluded_ids = set(rows) - valid_ids
        if summary_paths is None:
            candidates = (p.with_suffix(".summary.json"), Path(str(p) + ".summary.json"))
            summary_path = next((s for s in candidates if s.is_file()), None)
        else:
            summary_path = summary_paths[i]
        report = {}
        reports.append(report)
        if summary_path is not None:
            recorded = load_excluded_ids(Path(summary_path), total_n, selected_method, metadata=report)
            if not excluded_ids <= recorded:
                raise ValueError(f"{p}: unreported exclusions in {summary_path}")
            excluded_ids = recorded
        for idx in valid_ids:
            if rows[idx].get("run_id") != report.get("run_id"):
                raise ValueError(f"{p}: score run_id does not match the companion summary")
        if valid_ids & excluded_ids:
            raise ValueError(f"{p}: valid and excluded row IDs overlap")
        if len(valid_ids | excluded_ids) != total_n:
            raise ValueError(f"{p}: missing row IDs; supply complete records or an exclusion summary")

        ids = (valid_ids, excluded_ids)
        if reference_ids is None:
            reference_ids = ids
        elif ids != reference_ids:
            raise ValueError(f"{p}: valid or excluded row_index sets differ from {run_paths[0]}")
        valid_n = len(valid_rows)
        valid_counts.append(valid_n)
        empty_or_invalid_counts.append(total_n - valid_n)

        for c in COLS:
            cond_val = statistics.mean(r[c] for r in valid_rows.values()) if valid_n else None
            strict_val = sum(r[c] for r in valid_rows.values()) / total_n
            cond_per_run[c].append(cond_val)
            strict_per_run[c].append(strict_val)

    def mean_sd(xs: List[Optional[float]]) -> Tuple[Optional[float], Optional[float]]:
        if None in xs:
            return None, None
        m = statistics.mean(xs)
        sd = round(statistics.stdev(xs), 2) if len(xs) >= 2 else None
        return round(m, 2), sd

    traced = validate_identities(reports)
    cond_summary = {c: dict(zip(("mean", "sd"), mean_sd(cond_per_run[c]))) for c in COLS}
    strict_summary = {c: dict(zip(("mean", "sd"), mean_sd(strict_per_run[c]))) for c in COLS}

    return {
        "method_key": selected_method,
        "run_ids": [r["run_id"] for r in reports] if traced else None,
        "total_n": total_n,
        "valid_n_per_run": valid_counts,
        "missing_or_empty_per_run": empty_or_invalid_counts,
        "conditional_unrounded_runs": cond_per_run,
        "strict_unrounded_runs": strict_per_run,
        "conditional": cond_summary,
        "strict_full_n": strict_summary,
    }


def fmt_cell(stat: Dict[str, Optional[float]]) -> str:
    if stat["mean"] is None:
        return "N/A (SD N/A)"
    sd = stat["sd"]
    return f"{stat['mean']:.2f}" + (f"±{sd:.2f}" if sd is not None else " (SD N/A)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 1 S01 offline audit for text quality runs.")
    ap.add_argument("--method", help="Display label only. Use --method-key to select a method.")
    ap.add_argument("--method-key", default=None, help="Source key, required for unkeyed or multi-method files")
    ap.add_argument("--runs", nargs="+", help="Paths to repeated evaluation JSON/JSONL files")
    ap.add_argument("--scale", choices=("auto", "1-5", "0-100"), default="auto",
                    help="Input score scale (default: auto-detect per row)")
    ap.add_argument("--summaries", nargs="+", type=Path,
                    help="One exclusion summary per run in input order (default: auto-detect companions)")
    ap.add_argument("--require-three-runs", action="store_true",
                    help="Require exactly three evaluation runs per method")
    ap.add_argument("--manifest", help="JSON mapping {method_name: [run1, run2, run3]}")
    ap.add_argument("--total-n", type=int, default=400, help="Benchmark total prompt count (default: 400)")
    ap.add_argument("--out", help="Optional output JSON report path")
    args = ap.parse_args()

    if args.manifest:
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        jobs = [(name, [Path(x) for x in paths]) for name, paths in manifest.items()]
    elif args.runs:
        jobs = [(args.method or "method", [Path(x) for x in args.runs])]
    else:
        ap.error("Provide either --runs or --manifest")

    if args.summaries and len(args.summaries) != sum(len(paths) for _, paths in jobs):
        ap.error("--summaries requires one summary per run in input order")
    summaries = iter(args.summaries or [])
    results = {}
    print(f"| Method | Source key | Valid n (per run) | Missing | Cond. Avg. | Strict-{args.total_n} Avg. | Strict Narr. | Strict Mem. | Strict Temp. | Strict Aff. |")
    print("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    for name, paths in jobs:
        try:
            res = summarize_runs(paths, args.total_n, method_key=args.method_key,
                                 require_three_runs=args.require_three_runs, scale=args.scale,
                                 summary_paths=[next(summaries) for _ in paths] if args.summaries else None)
        except (OSError, ValueError) as exc:
            ap.error(f"{name}: {exc}")
        results[name] = res
        vn = "/".join(str(x) for x in res["valid_n_per_run"])
        mn = "/".join(str(x) for x in res["missing_or_empty_per_run"])
        c_avg = fmt_cell(res["conditional"]["Overall"])
        s = res["strict_full_n"]
        print(
            f"| {name} | {res['method_key']} | {vn} | {mn} | {c_avg} | {fmt_cell(s['Overall'])} | "
            f"{fmt_cell(s[DIMS[0]])} | {fmt_cell(s[DIMS[1]])} | {fmt_cell(s[DIMS[2]])} | {fmt_cell(s[DIMS[3]])} |"
        )

    if args.out:
        Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved full unrounded audit report to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
