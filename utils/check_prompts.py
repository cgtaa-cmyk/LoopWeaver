"""Check prompt provenance without loading a model or making API calls."""
import argparse
import json
import unicodedata
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "datasets"


def read_rows(path):
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path} must contain a nonempty JSON list")
    for i, row in enumerate(rows, 1):
        prompt = row.get("prompt") if isinstance(row, dict) else None
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"{path} row {i} has no prompt")
    return rows


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def check_signature(row):
    fields = ("checks_once", "checks_range", "checks_periodic")
    if all(field in row for field in fields):
        return json.dumps([row[k] for k in fields], sort_keys=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=Path, default=DATA / "seed/data.json")
    parser.add_argument("--test", type=Path, default=DATA / "test/data.json")
    parser.add_argument("--plans", type=Path, nargs=2, metavar=("TRAIN", "DEV"))
    parser.add_argument("--pairs", type=Path, nargs=2, metavar=("TRAIN", "DEV"))
    args = parser.parse_args()
    try:
        seeds = read_rows(args.seed)
        test = read_rows(args.test)
        prompts = {r["prompt"] for r in seeds}
        normalized = {normalize(p) for p in prompts}
        if len(normalized) != len(seeds):
            raise ValueError("Seed data contains duplicate normalized prompts")
        overlap = normalized.intersection(normalize(r["prompt"]) for r in test)
        if overlap:
            raise ValueError(f"Seed/test overlap: {len(overlap)} normalized prompts")
        print(f"Seed: {len(seeds)}, test: {len(test)}, shared normalized prompts: 0")

        test_checks = {check_signature(r): i for i, r in enumerate(test, 1)}
        for i, row in enumerate(seeds, 1):
            signature = check_signature(row)
            if signature is not None and signature in test_checks:
                print(f"Review seed row {i} and test row {test_checks[signature]}: "
                      "all three constraint fields match.")

        for path in args.plans or []:
            rows = read_rows(path)
            if len(rows) != len(seeds) or {r["prompt"] for r in rows} != prompts:
                raise ValueError(f"{path} must contain one plan record per seed prompt")
        for path in args.pairs or []:
            rows = read_rows(path)
            if any(r["prompt"] not in prompts for r in rows):
                raise ValueError(f"{path} contains a prompt outside the seed pool")
            print(f"{path}: {len(rows)} preference records with seed prompts")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
