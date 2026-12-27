import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ACC_DIR = HERE / "Constraont_Acc"
METHODS = [
    ("baseline", "eval_baseline.py"),
    ("gen-only", "eval_gen_only.py"),
    ("plan-only", "eval_plan_only.py"),
    ("loopweaver", "eval_loopweaver.py"),
]
KINDS = ("once", "range", "periodic")


def run_one(name, script, sample=None, model=None, out=None):
    cmd = [sys.executable, str(ACC_DIR / script)]
    for option, value in (("--sample", sample), ("--model", model), ("--out", out)):
        if value:
            cmd.extend([option, value])
    proc = subprocess.run(
        cmd,
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        return name, None, proc.stderr.strip()
    line = proc.stdout.strip().splitlines()[-1]
    return name, json.loads(line), None


def main():
    ap = argparse.ArgumentParser(description="Evaluate constraints once per selected method.")
    ap.add_argument("--method", choices=[m[0] for m in METHODS], default=None,
                    help="Evaluate only one method (default: all methods)")
    ap.add_argument("--sample", help="Input JSON or JSONL file for a single method")
    ap.add_argument("--model", help="Judge model path or identifier")
    ap.add_argument("--out", help="Save the single-method summary to JSON")
    args = ap.parse_args()
    if (args.sample or args.out) and not args.method:
        ap.error("--sample and --out require --method")

    methods = METHODS if args.method is None else \
        [(name, script) for name, script in METHODS if name == args.method]

    rows = []
    for name, script in methods:
        name, summary, err = run_one(name, script, args.sample, args.model, args.out)
        if err is not None:
            print(f"[{name}] FAILED:\n{err}", file=sys.stderr)
            continue
        # Keep the original top-level strict scores in the CLI's JSON.
        rows.append({**summary, **summary["acc_strict"]})
        print(f"[{name}] done: n={summary['n_rows']} "
              f"prompts={summary['n_prompts']}", file=sys.stderr)

    if not rows:
        print("no method succeeded", file=sys.stderr)
        sys.exit(1)

    for title, key, last in (("Constraint Accuracy (strict)", "acc_strict", "Avg."),
                             ("Constraint Accuracy (conditional)", "acc_conditional", "Avg."),
                             ("Coverage", "coverage", "overall")):
        columns = (*KINDS, last)
        print(f"\n===== {title} (%, single pass) =====")
        print(f"{'method':<12}" + "".join(f"{k:>12}" for k in columns))
        for row in rows:
            values = [row[key][k] for k in columns]
            print(f"{row['method']:<12}" + "".join(
                f"{v:>12.2f}" if v is not None else f"{'N/A':>12}" for v in values
            ))
    print("\nJSON:")
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
