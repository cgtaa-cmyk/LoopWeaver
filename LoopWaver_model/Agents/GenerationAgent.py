import os
import json
import logging
import re
import asyncio
import copy
from collections import Counter
from llms.llms import ModelConfigError, async_call_llm
from evaluation.Constraont_Acc.common import (
    BODY, FIELD, ID_KEY, classify_exclusion, is_valid_unit_id, parse_unit_id,
)
from utils.wordCounter import count_words


def _menu_target_words(prompt):
    match = re.search(
        r"\bat\s+least\s+(\d+)\s+words?\b|\b(\d+)\s*(?:and|to|[-–])\s*\d+\s+words?\b",
        prompt, re.I,
    )
    return int(match.group(1) or match.group(2)) if match else 200


def _extract_prose(response, fields, typ, unit_id):
    """Only a nonempty string in a requested JSON field is model prose."""
    if not isinstance(response, str) or not response.strip():
        return "", False
    fence = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", response, re.I | re.S)
    data = json.loads(fence.group(1) if fence else response)
    if isinstance(data, dict):
        id_key = ID_KEY[typ]
        for key in set(ID_KEY.values()).intersection(data):
            if key != id_key or parse_unit_id(typ, data[key]) != parse_unit_id(typ, unit_id):
                raise ValueError(f"response {key} disagrees with planned {unit_id}")
        for field in fields:
            value = data.get(field)
            if classify_exclusion(value) is None:
                # Also check an explicit unit heading in the returned body.
                heading = re.match(
                    r"^[\s*#]*((?:(?:Menu\s+)?Week|Block|Floor)\s+\d+(?:\s*\([^()\n]*\))?)\s*:",
                    value, re.I,
                )
                if heading and parse_unit_id(typ, heading[1]) != parse_unit_id(typ, unit_id):
                    raise ValueError(f"response heading disagrees with planned {unit_id}")
                return value.strip(), id_key in data
    return "", False


async def _generate_unit(model, semaphore, prompt, unit, unit_id, fields, target_words,
                         fallback_template, *, typ, max_refine_iters=1):
    # Keep the shared plan used by concurrent prompts free of generation metadata.
    unit = unit.copy()
    unit.pop("generation_error", None)
    unit.pop("raw_response", None)
    unit["id_source"] = "plan"
    unit.pop("fallback_template", None)
    field = fields[0]
    unit[field] = ""
    unit["length_requirement"] = target_words
    unit["generation_status"] = "failed"

    for attempt in range(3):
        try:
            async with semaphore:
                response = await async_call_llm(model, prompt, role="gen")
            if response is not None:
                unit["raw_response"] = response
            prose, returned_id = _extract_prose(response, fields, typ, unit_id)
            if prose:
                unit[field] = prose
                unit["generation_status"] = "ok"
                unit.pop("generation_error", None)
                if returned_id:
                    unit["id_source"] = "plan_and_response"
                break
            unit["generation_error"] = "missing_or_marker_only_prose"
            logging.warning("Missing prose for %s on attempt %d", unit_id, attempt + 1)
        except ModelConfigError:
            raise
        except Exception as exc:
            unit["generation_error"] = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
            logging.warning("Generation error for %s on attempt %d: %s", unit_id, attempt + 1, exc)
    else:
        # The LLM wrapper returns an empty string when its retries are exhausted.
        if "raw_response" in unit and not str(unit["raw_response"]).strip():
            unit["generation_status"] = "placeholder"
            unit["fallback_template"] = fallback_template
        return unit

    if os.environ.get("LOOPWEAVER_DISABLE_REFINE") == "1":
        return unit
    try:
        if max_refine_iters is None:
            max_refine_iters = int(os.environ.get("LOOPWEAVER_MAX_REFINE_ITERS", "3"))
        for _ in range(max_refine_iters):
            current_length = count_words(unit[field])
            word_diff = abs(target_words - current_length)
            if word_diff <= target_words * 0.1:
                break
            action = "shorten" if current_length > target_words else "lengthen"
            refinement_prompt = (
                f"You are an expert editor. Please {action} the text by {word_diff} words "
                f"while maintaining its original meaning and coherence.\nText:\n{unit[field]}\n"
                f'Return a JSON object with the refined text in the "{field}" field.'
            )
            async with semaphore:
                response = await async_call_llm(model, refinement_prompt, role="gen")
            refined, _ = _extract_prose(response, fields, typ, unit_id)
            if len(refined) <= 10:
                break
            unit[field] = refined
            unit["raw_response"] = response
    except ModelConfigError:
        raise
    except Exception as exc:
        logging.error("Error during refinement for %s: %s", unit_id, exc)
    return unit


def _prepare_plan(example):
    """Preserve unnumbered input for diagnosis without manufacturing unit IDs."""
    typ = example["type"]
    field = FIELD[typ]
    body_key = BODY["planning"][typ]
    plan = example.get(field)
    if not isinstance(plan, list):
        plan = [plan] if isinstance(plan, (dict, str)) else []
    units = []
    for raw in plan:
        unit = raw.copy() if isinstance(raw, dict) else {body_key: str(raw)}
        unit.setdefault(body_key, "")
        units.append(unit)
    example[field] = units


async def _run_plan(example, generate):
    typ = example["type"]
    units = example[FIELD[typ]]
    numbers = [parse_unit_id(typ, u.get(ID_KEY[typ])) for u in units]
    counts = Counter(numbers)

    async def process(unit, n):
        if n is None or not is_valid_unit_id(n, example, True) or counts[n] > 1:
            # Invalid records remain visible, with no fabricated body or position.
            return {**unit, BODY["generation"][typ]: "", "generation_status": "failed",
                    "id_source": "plan" if ID_KEY[typ] in unit else "missing",
                    "generation_error": "invalid_or_duplicate_plan_id"}
        return await generate(unit)

    return await asyncio.gather(*(process(u, n) for u, n in zip(units, numbers)))


def _final_text(units, id_key, body_key, end_marker):
    parts = []
    for unit in units:
        if not isinstance(unit, dict) or unit.get("generation_status", "ok") != "ok":
            continue
        prose = unit.get(body_key)
        if unit.get(id_key) and classify_exclusion(prose) is None:
            parts.append(f"#*# {unit[id_key]}:{prose}")
    return "".join(parts) + end_marker


class GenerationAgent:

    @staticmethod
    async def async_generate(model, example, semaphore):
        example = copy.deepcopy(example)

        if example['type'] == 'Week':
            example = await GenerationAgent.async_generate_week(model, example, semaphore)
        elif example["type"] == "Floor":
            example = await GenerationAgent.async_generate_floor(model, example, semaphore)
        elif example["type"] == "Menu Week":
            example = await GenerationAgent.async_generate_menu(model, example, semaphore)
        elif example["type"] == "Block":
            example = await GenerationAgent.async_generate_block(model, example, semaphore)
        return example

    @staticmethod
    async def async_generate_week(model, example, semaphore):
        _prepare_plan(example)

        async def process_week(week):
            week_id = week.get('week_id', "Unknown Week")
            events = week.get('events', "")

            if not isinstance(events, str):
                if isinstance(events, list):
                    events = ", ".join([str(event) for event in events])
                else:
                    events = str(events)

            prompt = f"""You are an expert writer.
Write a 200-word weekly diary entry for the week of {week_id}.
The events for this week are: {events}
You should consider the coherence of the diary entry referring to the plan of the whole year:
{example['weekly_plan']}
You should consider the user requirements: {example.get('prompt', '')}
Check from the user requirements if there are any special events that should be included in the diary entry. If there are, include them in the diary entry. If there are no special events, write a general diary entry for the week.
Return the diary entry in the following json format:
{{
    "week_id": "{week_id}",
    "check": "reason and check if the user requirements are met",
    "diary_entry": "Your 200-word diary entry here"
}}
"""
            logging.info(f"Generating initial diary entry for week {week_id}")

            return await _generate_unit(
                model, semaphore, prompt, week, week_id, ("diary_entry",), 200,
                f"Weekly diary for {week_id}.", typ=example["type"], max_refine_iters=None,
            )

        example['weekly_plan'] = await _run_plan(example, process_week)
        example['final_text'] = GenerationAgent.get_final_week_text(example['weekly_plan'])
        return example

    @staticmethod
    def get_final_week_text(weekly_plan):
        return _final_text(weekly_plan, "week_id", "diary_entry", "*** finished ***")

    @staticmethod
    async def async_generate_floor(model, example, semaphore):
        _prepare_plan(example)

        async def process_floor(floor):
            floor_id = floor.get('floor_id', "Unknown Floor")
            purpose = floor.get('purpose', "")

            if not isinstance(purpose, str):
                if isinstance(purpose, list):
                    purpose = ", ".join([str(p) for p in purpose])
                else:
                    purpose = str(purpose)

            prompt = f"""You are an expert disigner.
    Write a 150-word skyscraper floor plan for the floor of {floor_id}.
    The purpose for this floor is: {purpose}
    You should consider the coherence of the floor plan by referring to the plan of the whole skyscraper:
    {example['floor_plan']}

    You should consider the user requirements: {example.get('prompt', '')}
    Check from the user requirements if there are any special requirement that should be included in the floor plan. If there are, include them in the floor plan. If there are no special events, write a general floor plan.
    Return the floor plan for the floor of {floor_id} in the following json format:
    {{
        "floor_id": "{floor_id}",
        "check": "reason and check if the user requirements are met",
        "plan": "Your 150-word floor plan here"
    }}
    """
            logging.info(f"Generating initial floor plan for floor {floor_id}")

            return await _generate_unit(
                model, semaphore, prompt, floor, floor_id, ("plan", "floor_plan", "design"), 150,
                f"Skyscraper floor plan for {floor_id} with purpose: {purpose}", typ=example["type"],
            )

        example['floor_plan'] = await _run_plan(example, process_floor)
        example['final_text'] = GenerationAgent.get_final_floor_text(example['floor_plan'])
        return example

    @staticmethod
    def get_final_floor_text(floor_plan):
        return _final_text(floor_plan, "floor_id", "plan", "*** finished")

    @staticmethod
    async def async_generate_menu(model, example, semaphore):
        _prepare_plan(example)

        target_words = _menu_target_words(example.get('prompt') or "")

        async def process_menu(week):
            week_id = week.get('week_id', "Unknown Menu Week")
            dishes = week.get('dishes', [])

            dishes_str = ""
            if isinstance(dishes, list):
                dishes_str = ", ".join([str(dish) for dish in dishes])
            else:
                dishes_str = str(dishes)

            prompt = f"""You are an expert chef.
    Write a {target_words}-word weekly menu plan for the week of {week_id}.
    The dishes for this week are: {dishes_str}
    You should consider the coherence of the menu plan referring to the plan of the whole year:
    {example['weekly_plan']}
    You should consider the user requirements: {example.get('prompt', '')}
    Check from the user requirements if there are any special dishes that should be included in the menu plan. If there are, include them in the menu plan. If there are no special dishes, write a general menu plan for the week.
    Return the menu plan in the following json format:
    {{
        "week_id": "{week_id}",
        "check": "reason and check if the user requirements are met",
        "week_menu": "Your {target_words}-word menu plan here"
    }}
    """
            logging.info(f"Generating initial menu plan for week {week_id}")

            return await _generate_unit(
                model, semaphore, prompt, week, week_id, ("week_menu",), target_words,
                f"Weekly menu for {week_id} featuring {dishes_str}", typ=example["type"], max_refine_iters=0,
            )

        example['weekly_plan'] = await _run_plan(example, process_menu)
        example['final_text'] = GenerationAgent.get_final_menu_text(example['weekly_plan'])
        return example

    @staticmethod
    def get_final_menu_text(weekly_plan):
        return _final_text(weekly_plan, "week_id", "week_menu", "*** finished ***")

    @staticmethod
    async def async_generate_block(model, example, semaphore):
        _prepare_plan(example)

        async def process_block(block):
            block_id = block.get('block_id', "Unknown Block")
            use = block.get('use', "")

            if not isinstance(use, str):
                if isinstance(use, list):
                    use = ", ".join([str(item) for item in use])
                else:
                    use = str(use)

            prompt = f"""You are an expert disigner.
    Write a 150-word city block plan for the block of {block_id}.
    The use for this block is: {use}
    You should consider the coherence of the block plan by referring to the plan of the whole city:
    {example['block_plan']}

    You should consider the user requirements: {example.get('prompt', '')}
    Check from the user requirements if there are any special requirement that should be included in the block plan. If there are, include them in the block plan. If there are no special events, write a general block plan.
    Return the block plan for the block of {block_id} in the following json format:
    {{
        "block_id": "{block_id}",
        "check": "reason and check if the user requirements are met",
        "plan": "Your 150-word block plan here"
    }}
    """
            logging.info(f"Generating initial block plan for block {block_id}")

            return await _generate_unit(
                model, semaphore, prompt, block, block_id, ("plan", "design", "block_plan"), 150,
                f"City block plan for {block_id} with use: {use}", typ=example["type"],
            )

        example['block_plan'] = await _run_plan(example, process_block)
        example['final_text'] = GenerationAgent.get_final_block_text(example['block_plan'])
        return example

    @staticmethod
    def get_final_block_text(block_plan):
        return _final_text(block_plan, "block_id", "plan", "*** finished")
