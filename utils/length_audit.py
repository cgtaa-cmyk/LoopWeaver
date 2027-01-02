"""Measure token limits before TRL preprocessing without editing any records."""
import logging


def audit_lengths(split, data, tokenizer, max_prompt, max_total, max_completion=None):
    if min(max_prompt, max_total) <= 0 or (max_completion is not None and max_completion <= 0):
        raise ValueError("Token limits must be positive")
    result = dict(pairs=0, prompt_over=0, completion_over=0, total_over=0,
                  longest_prompt=0, longest_completion=0, longest_total=0)
    for row in data:
        def size(field):
            return len(tokenizer(row[field], add_special_tokens=False)["input_ids"])
        prompt = size("prompt")
        completion = max(size("chosen"), size("rejected")) + 1  # TRL includes EOS.
        result["pairs"] += 1
        result["prompt_over"] += int(prompt > max_prompt)
        result["completion_over"] += int(max_completion is not None and completion > max_completion)
        result["total_over"] += int(prompt + completion > max_total)
        result["longest_prompt"] = max(result["longest_prompt"], prompt)
        result["longest_completion"] = max(result["longest_completion"], completion)
        result["longest_total"] = max(result["longest_total"], prompt + completion)
    warning = any(result[k] for k in ("prompt_over", "completion_over", "total_over"))
    logging.log(logging.WARNING if warning else logging.INFO,
                "%s token lengths before truncation: %s (prompt=%s completion=%s total=%s)",
                split, result, max_prompt, max_completion, max_total)
    return result
