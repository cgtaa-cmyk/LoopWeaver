import json
import logging
import re
from llms.llms import ModelConfigError, async_call_llm
from json_repair import repair_json
import asyncio

class PlanningAgent:
    @staticmethod
    async def _request_plan(model, prompt, semaphore, key):
        """Bound both LLM failures and malformed replies for each planning stage."""
        max_attempts = 3
        for attempt in range(1, max_attempts + 1):
            try:
                async with semaphore:
                    response = await async_call_llm(model, prompt, role="plan")
            except ModelConfigError:
                raise
            except Exception as exc:
                logging.warning("%s request %d/%d failed: %s", key, attempt, max_attempts, exc)
                if attempt < max_attempts:
                    await asyncio.sleep(attempt)
                continue

            try:
                match = re.search(r"\{.*\}", repair_json(response), re.DOTALL)
                if not match:
                    raise ValueError("no JSON object")
                plan = json.loads(match.group()).get(key)
                if not isinstance(plan, list) or not plan:
                    raise ValueError(f"missing or empty {key}")
                return plan
            except (ValueError, TypeError) as exc:
                logging.warning("Invalid %s response %d/%d: %s", key, attempt, max_attempts, exc)

        logging.error("No valid %s after %d attempts", key, max_attempts)
        return []

    @staticmethod
    async def async_create_hierarchy(model, example, semaphore):
        if example["type"] == "Week":
            example = await PlanningAgent.async_create_week_plan(model, example, semaphore)
        elif example["type"] == "Floor":
            example = await PlanningAgent.async_create_floor_plan(model, example, semaphore)
        elif example["type"] == "Menu Week":
            example = await PlanningAgent.async_create_menu_plan(model, example, semaphore)
        elif example["type"] == "Block":
            example = await PlanningAgent.async_create_block_plan(model, example, semaphore)

        return example

    @staticmethod
    async def async_create_week_plan(model, example, semaphore):
        plan_prompt = f"""
You are an expert writer, and your task is to create a weekly plan containing 52 weeks.
User requirements:
{example['prompt']}

Think step by step. Analyse the user requirements to identify special events and their exact week and list them in "special_events". If the event is periodic, list them seperately by number and specify which weeks they will be in (e.g. 1st [event_name]). Then follow your analysis to create a weekly plan for each week.
Here is an example of the output format:
{{
    "analysis": "",
    "special_events": [ 
        {{
            "event_name": "Husband's Birthday",
            "week_numb": "May 13th, Week 19"
        }}
        ...
    ],
    "weekly_plan": [
        {{
            "week_id": "Week 1 (January 1st - January 7th)",
            "events": "New Year celebrations and family gathering"
        }},
        ...
    ]
}}
Return your analysis and plan in ONLY this exact json format:
{{
    "analysis": "",
    "special_events": [ 
        {{
            "event_name": "event_name",
            "week_numb": "date and week number",
        }}
    ],
    # Strictly follow the special_events for specific weeks
    "weekly_plan": [
        {{
            "week_id": "Week 1 (January 1st - January 7th)",
            "events": "Brifly list special events of this week"
        }},
        ...
    ]
}}"""
        
        print(plan_prompt)
        example["weekly_plan"] = await PlanningAgent._request_plan(model, plan_prompt, semaphore, "weekly_plan")
        if not example["weekly_plan"]:
            return example

        revise_prompt = f"""
You are an expert writer, and your task is to revise a weekly plan containing 52 weeks.
Current weekly plan:
{example['weekly_plan']}

User requirements:
{example['prompt']}

Think step by step. The current week plan may contain some wrong infomation. 
Refer to the user requirements to identify special events and their exact date and list them in "special_events". If the event is periodic, list them seperately and specify which weeks they will be in (e.g. 1st [event_name]). 
Then follow your analysis to revise the weekly plan for each week.
Return your analysis and revised plan in ONLY this exact json format:
{{
    "analysis": "",
    "revised_weekly_plan": [
        {{
            "week_id": "Week 1 (January 1st - January 7th)",
            "events": "Brifly list special events of this week"
        }},
        ...
    ]
}}"""

        print(revise_prompt)

        revised = await PlanningAgent._request_plan(model, revise_prompt, semaphore, "revised_weekly_plan")
        if revised:
            example["weekly_plan"] = revised

        return example

    @staticmethod
    async def async_create_floor_plan(model, example, semaphore):
        plan_prompt = f"""
You are an expert architect, and your task is to write a plan for constructing a skyscraper with 100 floors.
User requirements:
{example['prompt']}

Think step by step. Analyse the user requirements to identify special requirements and their exact floor number and list them in "special_floors" list. If the facility is periodic, list them seperately by number and specify which floors they will be in. Then follow your analysis to create the floor-by-floor plan.
Here is an example of the output format:
{{
    "analysis": "",
    "special_floors": [
        {{
            "special_purpose": "Graphic design studio"
            "floor_number": "Floor 51",
        }}
        ...
    ],
    "floor_plan": [
        {{
            "floor_id": "Floor 1",
            "purpose": "The primary lobby and reception area of the skyscraper"
        }}
        ...
    ]
}}

Return your analysis and plan in ONLY the following exact JSON format:
{{
    "analysis": "",
    "special_floors": [
        {{
            "special_purpose": "special purpose"
            "floor_number": "Floor number",
        }},
        ...
    ],
    # Strictly follow the special_floors for specific floors
    "floor_plan": [
        {{
            "floor_id": "Floor 1",
            "purpose": "Briefly describe the purpose of this floor"
        }},
        ...
    ]
}}"""

        print(plan_prompt)
        example["floor_plan"] = await PlanningAgent._request_plan(model, plan_prompt, semaphore, "floor_plan")
        if not example["floor_plan"]:
            return example

        revise_prompt = f"""
You are an expert architect. You have a skyscraper floor plan as follows:
{example['floor_plan']}

Now, please revise this floor plan based on the user's requirements again:
{example['prompt']}

Think step by step:
- If any details are incorrect, missing, or inconsistent, correct them.
- Floor assignments should align strictly with the user's specification.

Return your analysis and the final revised plan in ONLY this exact JSON format:
{{
    "analysis": "",
    "revised_floor_plan": [
        {{
            "floor_id": "Floor 1",
            "purpose": "Briefly describe the purpose of this floor"
        }},
        ...
    ]
}}
"""

        print(revise_prompt)
        revised = await PlanningAgent._request_plan(model, revise_prompt, semaphore, "revised_floor_plan")
        if revised:
            example["floor_plan"] = revised

        return example
    
    @staticmethod
    async def async_create_menu_plan(model, example, semaphore):
        plan_prompt = f"""
You are an expert chef, and your task is to create a weekly menu plan containing 52 weeks.
User requirements:
{example['prompt']}

Think step by step. Analyse the user requirements to identify special dishes and their exact week and list them in "special_dishes". If the dish is periodic, list them seperately by number and specify which weeks they will be in (e.g. 1st [dish_name]). Then follow your analysis to create a weekly menu plan for each week.
Here is an example of the output format:
{{
    "analysis": "",
    "special_dishes": [ 
        {{
            "dish_name": "Winter Solstice Feast featuring Venison Stew",
            "week_numb": "05-13, Week 19"
        }}
        ...
    ],
    "weekly_plan": [
        {{
            "week_id": "Menu Week 1 (January 1st - January 7th)",
            "dishes": "Australia Day BBQ featuring Lamb Chops"
        }},
        ...
    ]
}}
Return your analysis and plan in ONLY this exact json format:
{{
    "analysis": "",
    "special_dishes": [ 
        {{
            "dish_name": "dish_name",
            "week_numb": "date and week number",
        }}
    ],
    # Strictly follow the special_dishes for specific weeks
    "weekly_plan": [
        {{
            "week_id": "Menu Week 1 (January 1st - January 7th)",
            "dishes": "Australia Day BBQ featuring Lamb Chops"
        }},
        ...
    ]
}}"""
        
        print(f"Input Prompt: {plan_prompt}")
        example["weekly_plan"] = await PlanningAgent._request_plan(model, plan_prompt, semaphore, "weekly_plan")
        if not example["weekly_plan"]:
            return example

        revise_prompt = f"""
You are an expert writer, and your task is to revise a weekly plan containing 52 weeks.
Current weekly plan:
{example['weekly_plan']}

User requirements:
{example['prompt']}

Think step by step. The current week plan may contain some wrong infomation. 
Refer to the user requirements to identify special dishes and their exact date and list them in "special_dishes". If the dish is periodic, list them seperately and specify which weeks they will be in (e.g. 1st [dish_name]). 
Then follow your analysis to revise the weekly plan for each week.
Return your analysis and revised plan in ONLY this exact json format:
{{
    "analysis": "",
    "revised_weekly_plan": [
        {{
            "week_id": "Menu Week 1 (January 1st - January 7th)",
            "dishes": "Australia Day BBQ featuring Lamb Chops"
        }},
        ...
    ]
}}"""

        print(f"Input Prompt: {revise_prompt}")

        revised = await PlanningAgent._request_plan(model, revise_prompt, semaphore, "revised_weekly_plan")
        if revised:
            example["weekly_plan"] = revised

        return example


    @staticmethod
    async def async_create_block_plan(model, example, semaphore):
        plan_prompt = f"""
You are an urban planner. Design all 100 blocks of a city on a 10x10 grid.
Use zero-based coordinates (x, y) and number each block as 10 * y + x + 1.
User requirements:
{example['prompt']}

Think step by step. Analyse the user requirements to identify special requirements and their exact block number and list them in "special_blocks" list. If the requirement is periodic, list them seperately by number and specify which blocks they will be in. Then follow your analysis to create the block-by-block plan.
Here is an example of the output format:
{{
    "analysis": "",
    "special_blocks": [
        {{
            "special_use": "library use",
            "block_number": "Block 11 (0, 1)"
        }}
    ],
    "block_plan": [
        {{
            "block_id": "Block 1 (0, 0)",
            "use": "Central civic plaza and transit hub"
        }}
    ]
}}

Include one entry per block in "block_plan" and follow the assignments in "special_blocks".
Return your analysis and plan in ONLY the following exact JSON format:
{{
    "analysis": "",
    "special_blocks": [
        {{
            "special_use": "special use",
            "block_number": "block number"
        }}
    ],
    "block_plan": [
        {{
            "block_id": "Block 1 (0, 0)",
            "use": "Central civic plaza and transit hub"
        }}
    ]
}}"""

        print(plan_prompt)
        example["block_plan"] = await PlanningAgent._request_plan(model, plan_prompt, semaphore, "block_plan")
        if not example["block_plan"]:
            return example

        revise_prompt = f"""
You are an urban planner. Review the following city block plan.
{example['block_plan']}

Now, please revise this block plan based on the user's requirements again:
{example['prompt']}

Think step by step:
- If any details are incorrect, missing, or inconsistent, correct them.
- Include all 100 blocks and align their assignments with the user's requirements.

Return your analysis and the final revised plan in ONLY this exact JSON format:
{{
    "analysis": "your analysis",
    "revised_block_plan": [
        {{
            "block_id": "Block 1 (0, 0)",
            "use": "Central civic plaza and transit hub"
        }}
    ]
}}
"""

        print(revise_prompt)
        revised = await PlanningAgent._request_plan(model, revise_prompt, semaphore, "revised_block_plan")
        if revised:
            example["block_plan"] = revised

        return example
