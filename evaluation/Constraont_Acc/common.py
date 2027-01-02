import json
import hashlib
import uuid
import os
import re

KINDS = ("once", "range", "periodic")
MODEL_PATH = os.environ.get("LOOPWEAVER_JUDGE_MODEL_PATH", "/path/to/Qwen2.5-7B-Instruct")


def default_enforce_bounds():
    return os.environ.get("LOOPWEAVER_ENFORCE_BOUNDS", "1").strip().lower() not in ("0", "false", "no")


DEFAULT_TYPE_LIMITS = {
    "Week": 52,
    "Menu Week": 52,
    "Floor": 100,
    "Block": 100,
}


def is_valid_unit_id(n, row, enforce_bounds=None):
    if enforce_bounds is None:
        enforce_bounds = default_enforce_bounds()
    if not enforce_bounds:
        return True
    limit = row.get("number")
    if limit is None:
        limit = DEFAULT_TYPE_LIMITS.get(row.get("type"))
    if limit is None:
        return n >= 1
    return 1 <= n <= int(limit)

FIELD = {"Week": "weekly_plan", "Menu Week": "weekly_plan",
         "Floor": "floor_plan", "Block": "block_plan"}
ID_KEY = {"Week": "week_id", "Menu Week": "week_id",
          "Floor": "floor_id", "Block": "block_id"}
BODY = {
    "planning":   {"Week": "events", "Menu Week": "dishes",
                   "Floor": "purpose", "Block": "use"},
    "generation": {"Week": "diary_entry", "Menu Week": "week_menu",
                   "Floor": "plan", "Block": "plan"},
}

SAMPLE_PATHS = {
    "baseline": "",
    "gen-only": "",
    "plan-only": "",
    "loopweaver": "",
}


def load_rows(path):
    """Read a JSON array, a single (possibly indented) JSON object, or JSONL."""
    if not path:
        raise ValueError("Provide --sample or configure SAMPLE_PATHS in common.py")
    with open(path, encoding="utf-8") as source:
        text = source.read().lstrip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return data if isinstance(data, list) else [data]


_HEADER_PREFIX = r"^[\s#*>\-\[\]\(\)]*"
_BLOCK_ID = re.compile(
    r"(?:Block\s+)?(\d+\b)?"
    r"(?:[\s*:,\]\-–]*(?:at\s+)?\(([^()\n]*)\))?",
    re.I,
)


def parse_block_id(value, *, header=False):
    """Resolve a block number, zero-based coordinates, or a consistent pair."""
    text = str(value).strip()
    if header:
        # A baseline header needs a label or a coordinate pair, never a bare number.
        prefix = re.match(_HEADER_PREFIX + r"(?=Block\b|\()", text, re.I)
        if not prefix:
            return None
        match = _BLOCK_ID.match(text, prefix.end())
    else:
        match = _BLOCK_ID.fullmatch(text)
    if not match:
        return None
    number, coords = match.groups()
    n = int(number) if number else None
    if coords is not None:
        pair = re.fullmatch(r"\s*([+-]?\d+)\s*,\s*([+-]?\d+)\s*", coords)
        if not pair:
            return None
        x, y = map(int, pair.groups())
        if not (0 <= x < 10 and 0 <= y < 10):
            return None
        expected = 10 * y + x + 1
        if n is not None and n != expected:
            return None
        return expected
    return n if n is not None and 1 <= n <= 100 else None


def parse_unit_id(typ, value):
    """Parse a structured ID, allowing the date suffix used by the planner."""
    if typ == "Block":
        return parse_block_id(value)
    m = re.fullmatch(rf"\s*(?:{re.escape(typ)}\s+)?(\d+)(?:\s*\([^()\n]*\))?\s*",
                     str(value), re.I)
    return int(m[1]) if m and int(m[1]) > 0 else None


# Strip only structural labels and delimiters when testing for empty documents.
# Never strip the actual text sent to the quality judge.
_HEADER = re.compile(
    r"^[ \t>*#\[\]_-]*(?:(?:(?:Menu\s+)?Week|Floor)\s+\d+(?:\s*\([^()\n]*\))?"
    r"|Block\s+\d+(?:\s*(?:at\s*)?\([^()\n]*\))?|\(\s*\d+\s*,\s*\d+\s*\))"
    r"(?!\w)[ \t:*#\]\[=_–-]*", re.I | re.M,
)
_MARKER = r"(?:finished|started|starting|end|none|null)"
_PADDING = r"""[\s"'\x60*#_=:–.-]"""
MARKER_ONLY_RE = re.compile(
    rf"{_PADDING}*{_MARKER}(?:{_PADDING}+{_MARKER})*{_PADDING}*", re.I
)


def classify_exclusion(final_text):
    """Use a single no-prose rule before assembly and in both evaluators."""
    if not isinstance(final_text, str):
        return "empty"
    cleaned = final_text.replace("#*#", "\n").strip()
    # A saved body may repeat its own heading inside the assembled heading.
    for _ in range(2):
        cleaned = _HEADER.sub("", cleaned).strip()
    if not cleaned or not cleaned.strip(" \t\n\r*#_:=–-"):
        return "empty"
    if MARKER_ONLY_RE.fullmatch(cleaned):
        return "completion_marker_only"
    return None


def _split_header(typ, block):
    if not isinstance(block, str):
        return None, ""
    if typ == "Block":
        n = parse_block_id(block, header=True)
        if n is None:
            return None, block
        prefix = re.match(_HEADER_PREFIX + r"(?=Block\b|\()", block, re.I)
        match = _BLOCK_ID.match(block, prefix.end())
    else:
        match = re.match(_HEADER_PREFIX + re.escape(typ) + r"\s+(\d+)\b(?:[ \t]*\([^()\n]*\))?",
                         block, re.I)
        if not match:
            return None, block
        n = int(match[1])
    return n, block[match.end():].lstrip(" \t\r\n:*#-–]_")


def first_unit_source(row):
    """Infer a continuation only with matching prompt, raw response and next ID."""
    typ = row["type"]
    blocks = row.get("output_blocks") or []
    if any(_split_header(typ, b)[0] == 1 for b in blocks):
        return "explicit"
    if len(blocks) < 2:
        return "unassigned"
    prefix = row.get("prefix")
    response = row.get("response", row.get("final_text"))
    if (not isinstance(prefix, str) or not prefix.strip()
            or not isinstance(response, str) or response.split("#*#") != blocks
            or not str(row.get("prompt", "")).rstrip().endswith(prefix.strip())
            or _split_header(typ, prefix) != (1, "")):
        return "unassigned"
    # Never relabel a conflicting/malformed heading, a preamble or a blank.
    first = blocks[0]
    next_id, next_body = _split_header(typ, blocks[1])
    if (next_id != 2 or classify_exclusion(next_body) or classify_exclusion(first)
            or re.match(_HEADER_PREFIX + r"(?:(?:Menu\s+)?Week|Block|Floor|Here\b|Sure\b|\d+\s*[:),])",
                        first, re.I)
            or re.search(r"\*+\s*(?:started|finished)\b", first, re.I)):
        return "unassigned"
    return "prompt_continuation"


def get_units_structured(row, stage="both", enforce_bounds=None):
    typ = row["type"]
    field, id_key = FIELD[typ], ID_KEY[typ]
    body_keys = ["planning", "generation"] if stage == "both" else [stage]
    out = {}
    for u in (row.get(field) or []):
        if not isinstance(u, dict):
            continue
        n = parse_unit_id(typ, u.get(id_key))
        if n is None or not is_valid_unit_id(n, row, enforce_bounds) or n in out:
            continue
        parts = []
        for bk in body_keys:
            if bk == "generation" and u.get("generation_status", "ok") != "ok":
                continue
            b = u.get(BODY[bk][typ])
            if classify_exclusion(b) is None:
                parts.append(b.strip())
        if parts:
            out[n] = f"{typ} {n}: " + " | ".join(parts)
    return out


def get_units_output_blocks(row, enforce_bounds=None):
    typ = row["type"]
    out = {}
    blocks = row.get("output_blocks") or []
    if first_unit_source(row) == "prompt_continuation":
        out[1] = f"{typ} 1: {blocks[0].strip()}"
    for block in blocks:
        n, body = _split_header(typ, block)
        if (n is not None and n not in out and is_valid_unit_id(n, row, enforce_bounds)
                and classify_exclusion(body) is None):
            out[n] = block
    return out


def build_prompts(rows, get_units, enforce_bounds=None):
    if enforce_bounds is None:
        enforce_bounds = default_enforce_bounds()
    prompts, refs = [], []
    for ri, row in enumerate(rows):
        try:
            units = get_units(row, enforce_bounds=enforce_bounds)
        except TypeError:
            units = get_units(row)
        for kind in KINDS:
            for ident, desc in row["checks_" + kind].items():
                n = int(ident)
                if not is_valid_unit_id(n, row, enforce_bounds):
                    continue
                if n in units:
                    prompts.append(
                        f"Context: {units[n]}### Instruction: Does the context above "
                        f"include the {desc}? Please answer with 'yes' or 'no' only."
                    )
                    refs.append((ri, kind, ident))
    return prompts, refs


def percentage(count, total):
    return round(100.0 * count / total, 2) if total else None


def parse_yes_no(text):
    """Accept only a single yes/no answer, with optional final punctuation."""
    if not isinstance(text, str):
        return "invalid"
    match = re.fullmatch(r"(yes|no)[.!]?", text.strip().lower())
    return match.group(1) if match else "invalid"


def resolve_filter_decision(item):
    """Accept only unambiguous evidence. Failed decisions set is_valid=False."""
    if not isinstance(item, dict):
        return "failed"
    explicit = item.get("filter_decision")
    if "filter_decision" in item and explicit not in ("accept", "reject", "failed"):
        return "failed"
    valid = item.get("is_valid")
    if "is_valid" in item and type(valid) is not bool:
        return "failed"
    raw = parse_yes_no(item.get("filter_response"))
    vote = {"yes": "accept", "no": "reject"}.get(raw)
    if explicit is not None and vote is not None and explicit != vote:
        return "conflict"
    decision = explicit or vote
    if decision is not None and valid is not None and valid != (decision == "accept"):
        return "conflict"
    if "filter_response" in item and vote is None:
        return "failed"
    if decision is not None:
        return decision
    if valid is not None:
        return "accept" if valid else "reject"
    return "failed"


def mean_accuracy(passed, totals):
    """Unrounded macro average for repeated-run statistics."""
    if not all(totals[k] for k in KINDS):
        return None
    return sum(100.0 * passed[k] / totals[k] for k in KINDS) / len(KINDS)


def accuracy(passed, totals):
    scores = {k: percentage(passed[k], totals[k]) for k in KINDS}
    avg = mean_accuracy(passed, totals)
    scores["Avg."] = round(avg, 2) if avg is not None else None
    return scores


def summarize(rows, labels, enforce_bounds=None):
    """Compute both denominators from the same set of judgments."""
    if enforce_bounds is None:
        enforce_bounds = default_enforce_bounds()
    expected = {k: 0 for k in KINDS}
    out_of_range_skipped = []
    for ri, r in enumerate(rows):
        for k in KINDS:
            for ident in r["checks_" + k].keys():
                if is_valid_unit_id(int(ident), r, enforce_bounds):
                    expected[k] += 1
                else:
                    out_of_range_skipped.append({
                        "row_index": ri,
                        "row_id_1based": ri + 1,
                        "type": r.get("type"),
                        "number": r.get("number"),
                        "kind": k,
                        "key": ident,
                    })

    labels = list(labels)
    judged = {k: 0 for k in KINDS}
    yes = {k: 0 for k in KINDS}
    for x in labels:
        judged[x["kind"]] += 1
        if x["label"] == "yes":
            yes[x["kind"]] += 1

    coverage = {k: percentage(judged[k], expected[k]) for k in KINDS}
    coverage["overall"] = percentage(sum(judged.values()), sum(expected.values()))
    return {
        "enforce_bounds": enforce_bounds,
        "out_of_range_count": len(out_of_range_skipped),
        "out_of_range_skipped": out_of_range_skipped,
        "n_prompts": sum(judged.values()),
        "per_check_records": labels,
        "invalid_count": sum(x["label"] == "invalid" for x in labels),
        "expected": expected,
        "judged": judged,
        "yes": yes,
        "coverage": coverage,
        "acc_conditional": accuracy(yes, judged),
        "acc_strict": accuracy(yes, expected),
    }


def strict_acc(rows, labels):
    """Return the original per-type scores for existing callers."""
    strict = summarize(rows, labels)["acc_strict"]
    return {k: strict[k] for k in KINDS}


def audit_identity(rows, protocol):
    """Identify a judging invocation and its inputs without logging prompts or credentials."""
    digest = hashlib.sha256()
    for row in rows:
        digest.update(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode())
        digest.update(b"\n")
    return {"run_id": uuid.uuid4().hex, "input_sha256": digest.hexdigest(),
            "protocol_sha256": hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()}


def validate_identities(reports):
    """Legacy exports have no identity. Never silently combine them with traced runs."""
    fields = ("run_id", "input_sha256", "protocol_sha256")
    if not any(k in r for r in reports for k in fields):
        return False
    for r in reports:
        if any(not isinstance(r.get(k), str) or not r[k].strip() for k in fields):
            raise ValueError("incomplete run identity or mixed legacy and current reports")
    if len({r["run_id"] for r in reports}) != len(reports):
        raise ValueError("duplicate run_id: provide separate judging runs")
    for k in fields[1:]:
        if len({r[k] for r in reports}) != 1:
            raise ValueError(f"judging runs disagree on {k}")
    return True


def run(rows, get_units, model_path):
    if not rows:
        raise ValueError("empty evaluation input")
    settings = dict(temperature=0.95, top_p=0.95, max_tokens=10)
    identity = audit_identity(rows, ["constraints-v5", str(model_path), settings, default_enforce_bounds()])
    prompts, refs = build_prompts(rows, get_units)
    if not prompts:
        return {**summarize(rows, []), **identity}

    from vllm import LLM, SamplingParams

    llm = LLM(model=model_path, tensor_parallel_size=1)
    outputs = llm.generate(
        prompts,
        SamplingParams(**settings),
    )
    if len(outputs) != len(refs):
        raise RuntimeError(f"Expected {len(refs)} judgments, received {len(outputs)}")
    records = []
    for output, (ri, kind, ident) in zip(outputs, refs):
        raw = output.outputs[0].text
        records.append({
            "row_index": ri, "kind": kind, "unit": int(ident),
            "raw": raw, "label": parse_yes_no(raw),
        })
    return {**summarize(rows, records), **identity}
