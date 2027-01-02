import argparse
import json
import os
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "Constraont_Acc"))
from common import SAMPLE_PATHS, audit_identity, classify_exclusion, load_rows

RUBRIC = HERE / "Text_Quality" / "judge.txt"
ENDPOINT = os.environ.get("JUDGE_ENDPOINT", "").strip()
MODEL = "gpt-4o-mini"
TEMPERATURE = 0
MAX_TOKENS = 256
TIMEOUT = 180
MAX_ATTEMPTS = 4
DIMS = ("Narrative Continuity", "Entity & Memory Persistence",
        "Temporal Groundedness", "Affective Consistency")
METHODS = ("baseline", "gen-only", "plan-only", "loopweaver")
DEFAULT_KEY_FILE = "/path/to/.judge_key"


def read_key(key_file):
    key = os.environ.get("JUDGE_API_KEY", "").strip()
    if not key and key_file and Path(key_file).exists():
        key = Path(key_file).read_text().strip()
    if not key or any(c.isspace() for c in key):
        raise ValueError("no API key: set JUDGE_API_KEY or provide --key-file")
    return key


def request_payload(rubric, inst, response):
    content = re.sub(r"\$INST\$|\$RESPONSE\$",
                     lambda m: inst if m.group() == "$INST$" else response, rubric)
    return {"model": MODEL, "temperature": TEMPERATURE, "max_tokens": MAX_TOKENS,
            "messages": [{"role": "user", "content": content}]}


def parse_judgment(text):
    text = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text,
                          flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1)
    obj = json.loads(text)
    if not isinstance(obj, dict) or set(obj) != set(DIMS):
        raise ValueError("judge JSON must contain exactly the four dimension keys")
    for dim in DIMS:
        if type(obj[dim]) is not int or not 1 <= obj[dim] <= 5:
            raise ValueError(dim + ": score must be integer 1..5")
    return obj


def to_row(scores):
    converted = {dim: (scores[dim] - 1) * 25 for dim in DIMS}
    converted["Overall"] = statistics.mean(converted[dim] for dim in DIMS)
    return converted


def judge_one(payload, key):
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    last = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        req = urllib.request.Request(ENDPOINT, data=body, method="POST", headers={
            "Content-Type": "application/json", "Authorization": "Bearer " + key})
        try:
            with opener.open(req, timeout=TIMEOUT) as resp:
                raw = resp.read().decode("utf-8")
            envelope = json.loads(raw)
            content = envelope["choices"][0]["message"]["content"]
            return parse_judgment(content)
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8", errors="replace")
            low = raw.lower()
            if "quota_not_enough" in low or "insufficient balance" in low:
                raise RuntimeError("quota exhausted: " + raw[:200])
            last = "HTTP %d: %s" % (e.code, raw[:200])
        except Exception as e:  # noqa: BLE001
            last = str(e)
        time.sleep(1.0 * attempt)
    raise RuntimeError("judge failed after retries: " + (last or ""))


def main():
    ap = argparse.ArgumentParser(description="Score each saved response once for text quality.")
    ap.add_argument("--key-file", default=DEFAULT_KEY_FILE)
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    ap.add_argument("--sample", help="Input JSON or JSONL file for a single method")
    ap.add_argument("--limit", type=int, default=0, help="Only test the first N samples (0=all)")
    ap.add_argument("--out", default=None, help="Save per-prompt scores to JSON")
    args = ap.parse_args()
    if len(set(args.methods)) != len(args.methods):
        ap.error("specify each method only once")
    if args.sample and len(args.methods) != 1:
        ap.error("--sample requires a single method in --methods")
    if not args.sample and any(not SAMPLE_PATHS[m] for m in args.methods):
        ap.error("provide --sample for a single method or configure SAMPLE_PATHS")
    if not ENDPOINT:
        ap.error("set JUDGE_ENDPOINT to the judge's full chat completions URL")

    rubric = RUBRIC.read_text(encoding="utf-8")
    key = read_key(args.key_file)

    report = {}
    all_scores = {}
    for method in args.methods:
        rows = load_rows(args.sample or SAMPLE_PATHS[method])
        if args.limit:
            rows = rows[: args.limit]

        if not rows:
            ap.error(f"{method}: empty evaluation sample")
        identity = audit_identity(rows, ["quality-v5", MODEL, TEMPERATURE, MAX_TOKENS, rubric])
        per_prompt = []
        excluded_records = []
        for idx, row in enumerate(rows):
            final_text = row.get("final_text", "")
            excl_reason = classify_exclusion(final_text)
            if excl_reason is not None:
                excluded_records.append({"row_index": idx, "reason": excl_reason})
                continue
            payload = request_payload(rubric, row["prompt"], final_text)
            scored = to_row(judge_one(payload, key))
            scored["row_index"] = idx
            scored["run_id"] = identity["run_id"]
            per_prompt.append(scored)
        all_scores[method] = per_prompt

        cols = list(DIMS) + ["Overall"]
        total_n = len(rows)
        valid_n = len(per_prompt)
        empty_n = sum(1 for r in excluded_records if r["reason"] == "empty")
        marker_only_n = sum(1 for r in excluded_records if r["reason"] == "completion_marker_only")
        cond_mean = (
            {c: round(statistics.mean(r[c] for r in per_prompt), 2) for c in cols}
            if valid_n else {c: None for c in cols}
        )
        strict_mean = (
            {c: round(sum(r[c] for r in per_prompt) / total_n, 2) for c in cols}
        )
        report[method] = {
            **identity,
            "total_n": total_n,
            "n": valid_n,
            "excluded_n": len(excluded_records),
            "empty_n": empty_n,
            "completion_marker_only_n": marker_only_n,
            "excluded_records": excluded_records,
            "mean": cond_mean,
            "strict_mean": strict_mean,
        }
        print(
            f"[{method}] done: valid_n={valid_n}/{total_n}, empty={empty_n}, marker_only={marker_only_n}",
            file=sys.stderr,
            flush=True,
        )

    if args.out:
        out_path = Path(args.out)
        out_path.write_text(json.dumps(all_scores, ensure_ascii=False, indent=2))
        summary_path = out_path.with_suffix(".summary.json")
        summary_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))

    print("\n===== Text Quality =====")
    cols = list(DIMS) + ["Overall"]
    print(f"{'method':<12}" + "".join(f"{c:>30}" for c in cols))
    for method in args.methods:
        m = report[method]
        values = [m["mean"][c] for c in cols]
        print(f"{method:<12}" + "".join(
            f"{v:>8.2f}" if v is not None else f"{'N/A':>8}" for v in values))
    print("\nJSON:")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
