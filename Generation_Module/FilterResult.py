#!/usr/bin/env python3
import argparse
import json
import os
import sys

if not __package__:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.Constraont_Acc.common import resolve_filter_decision


def filter_planning_results(input_path, output_path):
    """
    Keep only plans with an unambiguous acceptance.

    Args:
        input_path: input JSON file path
        output_path: output JSON file path
    """
    try:
        with open(input_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        original_count = len(data)
        print(f"Original data contains {original_count} items")

        filtered_data = [item for item in data if resolve_filter_decision(item) == "accept"]

        filtered_count = len(filtered_data)
        print(f"Filtered data contains {filtered_count} items")
        print(f"Removed {original_count - filtered_count} items without a clear acceptance")

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(filtered_data, f, ensure_ascii=False, indent=2)

        print(f"Filtered data saved to {output_path}")

    except Exception as e:
        print(f"Error processing file: {e}")
        raise

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", type=str, required=True)
    parser.add_argument("--output_file", type=str, required=True,
                      help="Specify the output directory (default: reward_results)")

    args = parser.parse_args()
    input_file = args.input_file
    output_file = args.output_file

    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)

    filter_planning_results(input_file, output_file)
