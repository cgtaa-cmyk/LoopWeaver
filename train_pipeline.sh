#!/usr/bin/env bash
#
# LoopWeaver one-click training script: run the planning training (Plan_train) and
# generation training (Gen_train) pipelines in sequence.
#
# Both passes start from the same seed prompts. Generate the planning and
# generation preference pairs locally. The dev pass shares prompts with train.
#
# Usage:
#   bash train_pipeline.sh            # run all (planning + generation)
#   bash train_pipeline.sh planning   # planning training only
#   bash train_pipeline.sh generation # generation training only
#
# Both stages inherit the updated defaults from their DPOTrainer.py scripts (pass explicit flags to reproduce the archived 7B settings in Appendix G.1).
# Adjust the config section below as needed before running.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ============================ Config ============================
# Model name (used by Filter/Reward/Generate steps that go through llms.py, e.g. Qwen2.5-7B-Instruct / gpt-4o-mini)
MODEL_NAME="${MODEL_NAME:-Qwen2.5-7B-Instruct}"
# Base model path (used by DPO training / LoRA merge, the real from_pretrained path)
BASE_MODEL_PATH="${BASE_MODEL_PATH:-/path/to/model}"

# Use a fresh output root for each run. Both stages use this same root.
SEED_DATA="${SEED_DATA:-$ROOT/datasets/seed/data.json}"
OUT="${OUT:-$ROOT/training_output/seed_run}"
[[ "$OUT" = /* ]] || OUT="$PWD/$OUT"

# GPUs used by DPO training (data generation steps go through the vLLM service)
GPU_PLAN="${GPU_PLAN:-0}"
GPU_GEN="${GPU_GEN:-1}"
# ================================================================

log() { echo "[$(date '+%F %T')] $*"; }

# Check provenance before using saved plans or passing preference pairs to DPO.
check_prompts() {
    python "$ROOT/utils/check_prompts.py" --seed "$SEED_DATA" "$@"
}

# Keep each stage and its audit files separate from earlier runs.
start_stage() {
    mkdir -p "$OUT"
    if ! mkdir "$1"; then
        echo "Cannot create $1. Use a fresh OUT directory for a new run." >&2
        exit 1
    fi
}

# Merge LoRA into the base model to produce a directly usable model
merge_lora() {
    local base="$1" lora="$2" out="$3"
    python "$ROOT/Generation_Module/merge_lora_model.py" \
        --base_model_path "$base" \
        --lora_weights_path "$lora" \
        --output_path "$out"
}

# ------------------- Planning training (Plan_train) -------------------
run_planning() {
    local p="$OUT/planning"

    check_prompts
    start_stage "$p"
    local pass
    for pass in train dev; do
        log "=== [Planning] Sample and filter plans ($pass) ==="
        python "$ROOT/Planning_Module/Filter_example_use.py" \
            --model "$MODEL_NAME" --examples_file "$SEED_DATA" --sample_count 0 \
            --output_dir "$p/${pass}_output"

        log "=== [Planning] Score plans and build preference pairs ($pass) ==="
        python "$ROOT/Planning_Module/Reward_example_use.py" \
            --input_file "$p/${pass}_output/planning_results.json" --output_dir "$p/reward_$pass"
        python "$ROOT/Planning_Module/DPO_example_use.py" \
            --input "$p/reward_$pass/reward_results.json" --output "$p/$pass/high_quality_pairs.json"
    done

    check_prompts --plans "$p/train_output/planning_results.json" "$p/dev_output/planning_results.json" \
        --pairs "$p/train/high_quality_pairs.json" "$p/dev/high_quality_pairs.json"
    log "=== [Planning] DPO training ==="
    (cd "$ROOT/Planning_Module" && CUDA_VISIBLE_DEVICES="$GPU_PLAN" python DPOTrainer.py \
        --model_name_or_path "$BASE_MODEL_PATH" \
        --train_data_path "$p/train/high_quality_pairs.json" \
        --eval_data_path "$p/dev/high_quality_pairs.json" \
        --output_dir "$p/DPO_output" \
        --logging_dir "$p/DPO_logs" \
        --per_device_train_batch_size 1 \
        --save_steps 1000 \
        --eval_steps 200 \
        --logging_steps 10 \
        --use_lora true \
        --bf16 true \
        --optim "adamw_torch")

    log "=== [Planning] Merge LoRA -> plan_train ==="
    merge_lora "$BASE_MODEL_PATH" "$p/DPO_output" "$p/plan_train_merged"
    log "=== [Planning] done: Plan_train at $p/plan_train_merged ==="
}

# ------------------- Generation training (Gen_train) -------------------
run_generation() {
    local g="$OUT/generation"
    local p="$OUT/planning"

    check_prompts --plans "$p/train_output/planning_results.json" "$p/dev_output/planning_results.json"
    start_stage "$g"
    local pass
    for pass in train dev; do
        log "=== [Generation] Filter plans and generate content ($pass) ==="
        python "$ROOT/Generation_Module/FilterResult.py" \
            --input_file "$p/${pass}_output/planning_results.json" \
            --output_file "$g/filter/$pass.json"
        python "$ROOT/Generation_Module/Generate.py" \
            --model "$MODEL_NAME" --input_file "$g/filter/$pass.json" --output_dir "$g/generate_$pass"

        log "=== [Generation] Score outputs and build preference pairs ($pass) ==="
        python "$ROOT/Generation_Module/Reward_example_use.py" \
            --input_file "$g/generate_$pass/generated_$pass.json" --output_dir "$g/reward_$pass"
        python "$ROOT/Generation_Module/DPO_example_use.py" \
            --input "$g/reward_$pass/reward_results.json" --output "$g/$pass/high_quality_pairs.json" \
            --format pairs --min_diff 0.5
    done

    check_prompts --pairs "$g/train/high_quality_pairs.json" "$g/dev/high_quality_pairs.json"
    log "=== [Generation] DPO training ==="
    (cd "$ROOT/Generation_Module" && CUDA_VISIBLE_DEVICES="$GPU_GEN" python DPOTrainer.py \
        --model_name_or_path "$BASE_MODEL_PATH" \
        --train_data_path "$g/train/high_quality_pairs.json" \
        --eval_data_path "$g/dev/high_quality_pairs.json" \
        --output_dir "$g/DPO_output" \
        --logging_dir "$g/DPO_logs" \
        --per_device_train_batch_size 1 \
        --save_steps 1000 \
        --eval_steps 200 \
        --logging_steps 10 \
        --use_lora true \
        --bf16 true \
        --optim "adamw_torch")

    log "=== [Generation] Merge LoRA -> gen_train ==="
    merge_lora "$BASE_MODEL_PATH" "$g/DPO_output" "$g/gen_train_merged"
    log "=== [Generation] done: Gen_train at $g/gen_train_merged ==="
}

# ------------------- Main flow -------------------
case "${1:-all}" in
    planning)   run_planning ;;
    generation) run_generation ;;
    all)        run_planning; run_generation ;;
    *) echo "Usage: $0 [planning|generation|all]"; exit 1 ;;
esac
