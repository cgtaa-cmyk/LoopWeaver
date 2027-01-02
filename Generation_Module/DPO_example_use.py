import logging
import argparse
import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from Generation_Module.generation_pairs import compact_pair


def parse_args(argv=None):
    """Follow the same generation-stage defaults as train_pipeline.sh."""

    parser = argparse.ArgumentParser(description="Generate DPO training data from reward results")
    parser.add_argument("--input", type=str, default="reward_results/reward_results.json",
                      help="Path to reward results JSON file")
    parser.add_argument("--output", type=str, default="dpo_data/dpo_pairs.json",
                      help="Output path for DPO training data")
    parser.add_argument("--format", type=str, choices=['pairs', 'training'], default='pairs',
                      help="Detailed pairs (default), or compact training records retaining generated prose")
    parser.add_argument("--min_diff", type=float, default=0.5,
                      help="Minimum reward difference between chosen and rejected examples")
    args = parser.parse_args(argv)
    if not math.isfinite(args.min_diff) or args.min_diff < 0:
        parser.error("--min_diff must be finite and nonnegative")
    return args


def main(argv=None):
    args = parse_args(argv)
    from LoopWaver_model.Agents.DPODataAgent import DPODataAgent

    rewards = DPODataAgent.read_json(args.input)
    # Rank once, before the trainer checks either generated body.
    results = DPODataAgent.extract_dpo_pairs(rewards, args.min_diff)
    if args.format == "training":
        results = [compact_pair(pair) for pair in results]
    DPODataAgent.save_json(results, os.path.abspath(args.output))

    logging.info("=" * 50)
    logging.info("DPO DATA GENERATION SUMMARY")
    logging.info("=" * 50)
    logging.info(f"Input file: {args.input}")
    logging.info(f"Output file: {args.output}")
    logging.info(f"Format: {args.format}")
    logging.info(f"Minimum required gap: {args.min_diff}")
    logging.info(f"Constructed pairs before prose filtering: {len(results)}")

    if results:
        if args.format == 'pairs':
            reward_diffs = [item['chosen_reward'] - item['rejected_reward'] for item in results]
            avg_diff = sum(reward_diffs) / len(reward_diffs)
            max_diff = max(reward_diffs)
            min_diff = min(reward_diffs)

            logging.info(f"Average reward difference: {avg_diff:.2f}")
            logging.info(f"Max reward difference: {max_diff:.2f}")
            logging.info(f"Min reward difference: {min_diff:.2f}")

        type_counts = {}
        for item in results:
            item_type = item.get('type', 'unknown')
            type_counts[item_type] = type_counts.get(item_type, 0) + 1

        logging.info("\nData distribution by type:")
        for type_name, count in type_counts.items():
            logging.info(f"  {type_name}: {count} pairs ({count/len(results)*100:.1f}%)")

    logging.info("=" * 50)
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    try:
        main()
    except Exception as e:
        logging.critical(f"An unexpected error occurred: {e}")
        raise
