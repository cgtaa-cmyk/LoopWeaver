import json
import logging
import math
import os
import random

from tqdm import tqdm

from evaluation.Constraont_Acc.common import classify_exclusion, resolve_filter_decision


class DPODataAgent:
    """Agent that generates DPO training data pairs from reward scoring results.
    High-reward steps are used as positive samples and low-reward steps as negative samples to form preference pairs."""

    @staticmethod
    def read_json(file_path):
        """Read a JSON file."""
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    @staticmethod
    def save_jsonl(data, file_path):
        """Save data as JSONL."""
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        with open(file_path, 'w', encoding='utf-8') as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')

    @staticmethod
    def save_json(data, file_path):
        """Save data as JSON."""
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    _METADATA_KEYS = frozenset({
        'reward', 'advantage', 'week_id', 'floor_id', 'block_id',
        'id_source', 'generation_status', 'diary_entry', 'week_menu',
        'plan', 'check', 'is_valid', 'filter_decision', 'filter_response',
        'id', 'unit_id', 'raw_response', 'generation_error', 'length_requirement',
        'fallback_template', 'is_fallback', 'chosen_reward', 'rejected_reward',
        'chosen_advantage', 'rejected_advantage',
    })

    @classmethod
    def _format_field_value(cls, value):
        if value is None:
            return ""
        if isinstance(value, str):
            return value.strip()
        if isinstance(value, list):
            parts = [cls._format_field_value(item) for item in value]
            return "\n".join(p for p in parts if p)
        if isinstance(value, dict):
            # A single event may have both a generic label and a scored name.
            # Preserve distinct values in a deterministic order, including details.
            keys = ('event', 'event_name', 'dish_name', 'name', 'title',
                    'details', 'description', 'content')
            fields = (cls._format_field_value(value[k]) for k in keys if k in value)
            unique_fields = dict.fromkeys(text for text in fields if text)
            if unique_fields:
                return ": ".join(unique_fields)
            parts = []
            for k, v in value.items():
                if k in cls._METADATA_KEYS:
                    continue
                text = cls._format_field_value(v)
                if text:
                    parts.append(f"{k}: {text}")
            return "; ".join(parts)
        return str(value).strip()

    @staticmethod
    def extract_content_text(step, plan_type):
        """Extract clean content text with unit identifier preserved and zero reward/advantage leakage.

        Returns empty string when the step lacks substantive content beyond a bare unit identifier.
        """
        if isinstance(step, str) and step.lstrip().startswith(("{", "[")):
            # A detailed pair may have been serialized before it reached the trainer.
            try:
                step = json.loads(step)
            except json.JSONDecodeError:
                pass  # Plain text can also start with a bracket.
        if not isinstance(step, dict):
            # RewardAgent wraps raw plan entries as {"content": ...}.
            # Apply the same validation to raw and wrapped entries.
            step = {"content": step}

        plan_type = str(plan_type or "")
        if plan_type == 'Week' or plan_type.startswith('Menu'):
            id_key = 'week_id'
            primary_keys = (
                'events', 'event', 'event_name', 'dishes', 'dish_name',
                'special_events', 'special_dishes',
                'activities', 'menu', 'description', 'details', 'content',
            )
        elif plan_type == 'Floor':
            id_key = 'floor_id'
            primary_keys = (
                'purpose', 'special_features', 'features', 'facilities',
                'description', 'details', 'content',
            )
        elif plan_type == 'Block':
            id_key = 'block_id'
            primary_keys = (
                'use', 'purpose', 'special_features', 'features', 'facilities',
                'description', 'details', 'content',
            )
        else:
            id_key = None
            primary_keys = ()

        unit_id = str(step.get(id_key, '') or '').strip() if id_key else ''
        body_parts = []
        seen_keys = set()
        for key in primary_keys:
            if key in step:
                seen_keys.add(key)
                text = DPODataAgent._format_field_value(step.get(key))
                if text:
                    body_parts.append(text)

        if not body_parts:
            for key, val in step.items():
                if key in DPODataAgent._METADATA_KEYS or key in seen_keys:
                    continue
                text = DPODataAgent._format_field_value(val)
                if text:
                    body_parts.append(text)

        body = "\n".join(body_parts).strip()
        # Validate before adding the ID. A title or completion marker is not a target.
        if body.isdecimal() or classify_exclusion(body) is not None:
            return ""
        return f"{unit_id}: {body}" if unit_id else body

    @staticmethod
    def extract_dpo_pairs(reward_results, min_reward_diff=0.2):
        """Extract positive/negative sample pairs from reward scores."""
        if not math.isfinite(min_reward_diff) or min_reward_diff < 0:
            raise ValueError("min_reward_diff must be finite and nonnegative")
        dpo_pairs = []
        valid_count = 0

        for item in tqdm(reward_results, desc="Extracting DPO pairs"):
            if resolve_filter_decision(item) != 'accept':
                continue
            if 'reward_stats' not in item:
                continue

            valid_count += 1

            plan_type = item.get('type', '')

            plan_key = None
            for key in ["weekly_plan", "floor_plan", "block_plan",
                       "filtered_weekly_plan", "filtered_floor_plan", "filtered_block_plan"]:
                if key in item and isinstance(item[key], list) and item[key]:
                    plan_key = key
                    break

            if not plan_key:
                continue

            max_steps = item.get('max_reward_steps', [])
            min_steps = item.get('min_reward_steps', [])

            if not max_steps or not min_steps:
                continue

            reward_diff = max_steps[0].get('reward', 0) - min_steps[0].get('reward', 0)
            # Scores are in [0, 1]. Allow floating-point round-off at the
            # inclusive cutoff (e.g. 0.7 - 0.5), without rounding the scores.
            if not math.isfinite(reward_diff) or reward_diff <= 0:
                continue
            if reward_diff < min_reward_diff and not math.isclose(
                reward_diff, min_reward_diff, rel_tol=0.0, abs_tol=1e-15
            ):
                logging.debug(f"Skipping pair with small reward diff: {reward_diff}")
                continue

            chosen_step = random.choice(max_steps)
            rejected_step = random.choice(min_steps)

            dpo_sample = {
                'id': item.get('id', f"{plan_type}_{valid_count}"),
                'prompt': item.get('prompt', ''),
                'type': plan_type,
                'chosen': chosen_step,
                'rejected': rejected_step,
                'chosen_reward': float(chosen_step.get('reward', 0)),
                'rejected_reward': float(rejected_step.get('reward', 0)),
                'chosen_advantage': float(chosen_step.get('advantage', 0)),
                'rejected_advantage': float(rejected_step.get('advantage', 0))
            }

            for check_key in ['checks_once', 'checks_range', 'checks_periodic']:
                if check_key in item:
                    dpo_sample[check_key] = item[check_key]

            dpo_pairs.append(dpo_sample)

        logging.info(f"Generated {len(dpo_pairs)} valid DPO pairs from {valid_count} valid plans")
        return dpo_pairs

    @staticmethod
    def format_for_training(dpo_pairs):
        """Format DPO pairs into the training format, dropping empty, ID-only, or identical pairs."""
        training_data = []

        for pair in dpo_pairs:
            chosen_text = DPODataAgent.extract_content_text(pair['chosen'], pair['type']).strip()
            rejected_text = DPODataAgent.extract_content_text(pair['rejected'], pair['type']).strip()

            if not chosen_text or not rejected_text:
                logging.warning("Skipping DPO pair %s with empty or ID-only content", pair.get('id'))
                continue
            if chosen_text == rejected_text:
                logging.warning("Skipping DPO pair %s with identical chosen/rejected text", pair.get('id'))
                continue

            sample = {
                'prompt': pair['prompt'],
                'chosen': chosen_text,
                'rejected': rejected_text,
                'type': pair['type']
            }
            if 'id' in pair:
                sample['id'] = pair['id']
            training_data.append(sample)

        return training_data

    @classmethod
    def load_planning_pairs(cls, path, split="train"):
        """Apply the planning export checks to compact and detailed pairs on disk."""
        data = cls.read_json(path)
        if not isinstance(data, list):
            raise ValueError("Expected a JSON list of planning preference pairs")
        records = cls.format_for_training(data)
        logging.info("Planning %s pairs: input=%d retained=%d", split, len(data), len(records))
        if split == "train" and not records:
            raise ValueError("No usable planning training pairs after validation")
        return records

    @staticmethod
    def generate_dpo_data(reward_file, output_file, format_type='training', min_reward_diff=0.2):
        """
        Main entry function to generate DPO training data.

        Args:
        - reward_file: path to the reward results file
        - output_file: output file path
        - format_type: output format, 'pairs' for detailed info, 'training' for the training format
        - min_reward_diff: minimum reward difference, pairs below this are filtered

        Returns:
        - the list of generated DPO data
        """
        try:
            reward_results = DPODataAgent.read_json(reward_file)
            logging.info(f"Loaded {len(reward_results)} examples from {reward_file}")
        except Exception as e:
            logging.error(f"Error reading reward file: {e}")
            raise

        dpo_pairs = DPODataAgent.extract_dpo_pairs(reward_results, min_reward_diff)

        if format_type == 'training':
            training_data = DPODataAgent.format_for_training(dpo_pairs)
            output_file = output_file.replace('.jsonl', '.json')
            DPODataAgent.save_json(training_data, output_file)
            logging.info(f"Saved {len(training_data)} training examples to {output_file}")
            return training_data
        else:
            output_file = output_file.replace('.jsonl', '.json')
            DPODataAgent.save_json(dpo_pairs, output_file)
            logging.info(f"Saved {len(dpo_pairs)} detailed DPO pairs to {output_file}")
            return dpo_pairs

    @staticmethod
    async def async_generate_dpo_data(reward_file, output_file, format_type='training', min_reward_diff=0.2):
        """Asynchronous version of the DPO data generation function."""
        return DPODataAgent.generate_dpo_data(reward_file, output_file, format_type, min_reward_diff)
