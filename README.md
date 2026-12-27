# LoopWeaver

Official resources of "LoopWeaver: Weaving Feedback Loops into Hierarchical Generation under Constraints". Yifan Zhu, Guanting Chen, Bing Wei, Haoran Luo. **NeurIPS 2026**.

## Overview

<div align="center">
  <img src="fig/fig_3_01.png" width="80%"/>
</div>

Specifically, LoopWeaver first constructs and refines a constraint-aware hierarchical plan, followed by feasibility filtering to eliminate invalid plans. It then employs a  deterministic reward mechanism to construct preference pairs for two sequential DPO stages, optimizing planning and generation separately. At inference time, the trained policies are composed into a feed-forward "plan–filter–generate" workflow, enabling segment-by-segment generation conditioned on the corresponding sub-plans and running narrative.

## Implementation

### Install Environment

```bash
conda create -n LoopWeaver python=3.12 -y
conda activate LoopWeaver

# Install CUDA-specific packages first (match your CUDA version)
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
pip install vllm==0.7.1
# pip install deepspeed            # optional: multi-GPU DPO training

# Install the remaining dependencies
pip install -r requirements.txt
```

Start a vLLM server serving the base (or trained) model before running inference or data-generation steps.

### Training

Generate the preference data locally from [400 seed prompts](datasets/seed/data.json). The training script samples plans twice from this pool and writes the results to separate directories. Each pass produces its own filtered plans, rewards and preference pairs. The generation stage uses the corresponding pass's plans.

| Pass | Input to each DPO trainer | Use |
|---|---|---|
| `train` | `--train_data_path` | Update the model on the generated preference pairs. |
| `dev` | `--eval_data_path` | Supply a second set of pairs for diagnostics on the same prompts. |

The two passes can produce identical outputs or pairs. A dev metric measures performance on familiar prompts and cannot establish generalization to unseen prompts. Use [the benchmark](datasets/test/data.json) for evaluation.

#### Run the pipeline

Set `MODEL_NAME`, `BASE_MODEL_PATH`, `GPU_PLAN` and `GPU_GEN` in [train_pipeline.sh](train_pipeline.sh). Start the model server, then run these commands from the repository root.

```bash
export SEED_DATA="$PWD/datasets/seed/data.json"
export OUT="$PWD/training_output/run_01"
python utils/check_prompts.py --seed "$SEED_DATA"
bash train_pipeline.sh
```

To run the stages separately, use the following commands in place of the last command above. Keep the same `SEED_DATA` and `OUT` for both stages.

```bash
bash train_pipeline.sh planning
bash train_pipeline.sh generation
```

Choose a fresh `OUT` for each new run. The script refuses to overwrite a stage directory because the intermediate checkpoints use example indices. The generation stage requires both sets of planning results from the same run.

#### How the pairs are generated

1. **Planning.** For each pass, `Planning_Module/Filter_example_use.py` reads the full seed pool (`--sample_count 0`), generates plans and filters them. `Reward_example_use.py` scores the plans and `DPO_example_use.py` constructs preference pairs.
2. **Generation.** For each pass, `Generation_Module/FilterResult.py` selects plans, `Generate.py` generates the content, and the reward and DPO scripts build pairs with `--format pairs --min_diff 0.5`.
3. **Training within each stage.** The stage's `DPOTrainer.py` receives the two pair files below. The script then merges the LoRA weights. Filtering can leave different numbers of pairs in each pass.

| Output under `$OUT` | Contents |
|---|---|
| `planning/{train,dev}_output/planning_results.json` | Sampled plans and filtering results |
| `planning/{train,dev}/high_quality_pairs.json` | Planning preferences |
| `generation/{train,dev}/high_quality_pairs.json` | Generation preferences |
| `planning/plan_train_merged`, `generation/gen_train_merged` | Merged models |

## Dataset Preparation

The repository provides two JSON lists. [Seed](datasets/seed/data.json) contains the prompts and constraints used to generate local training data. [Test](datasets/test/data.json) contains 400 benchmark examples. Only the overlap check reads the test file during the training workflow. The model receives only seed prompts and their generated records in these stages.

To use a custom seed pool, set `SEED_DATA` to a JSON file with the fields below. Run `python utils/check_prompts.py --seed "$SEED_DATA"` to check for repeated seed prompts and seed/test overlap. The check applies Unicode NFKC normalization, case folding and whitespace normalization. It flags matching constraint fields for manual review. It does not check semantic similarity.

| Field | Description |
|---|---|
| `prompt` | The generation instruction (task description + constraints). |
| `type` | Task type: `Week`, `Menu Week`, `Floor`, or `Block`. |
| `number` | Number of units (e.g. 52 weeks). |
| `prefix` | The starting prefix of the output. |
| `checks_once` | One-time constraints, keyed by unit index. |
| `checks_range` | Range constraints (span multiple units), keyed by unit index. |
| `checks_periodic` | Periodic constraints, keyed by unit index. |

### Data version note

In [revision 94ea682](https://github.com/cgtaa-cmyk/LoopWeaver/tree/94ea682e2002a31d8c1585dfb6405a1302258362/datasets), the published script read separate train and dev files. Rows 401–500 of that dev file were identical to test rows 1–100 (all 100 Week examples, counting from 1). This revision removes the static dev file and renames the unchanged train file to `datasets/seed/data.json`. The test file is unchanged.

The seed and test files have no identical normalized prompts. One Week example (seed row 43, test row 1) shares all three sets of checks and differs only in the minimum length per entry (200 versus 100 words).

## Quick Start

### Inference: LoopWeaver mode

```bash
python main.py \
  --generator loopweaver \
  --plan_model <planning_model_name> \
  --gen_model <generation_model_name> \
  --dataset_dir datasets/test/data.json \
  --output_dir /path/to/output.json
```

### Inference: base mode

```bash
python main.py \
  --generator base \
  --model <model_name> \
  --dataset_dir datasets/test/data.json \
  --output_dir /path/to/output.json
```

| Argument | Description |
|---|---|
| `--generator` | `loopweaver` (plan → generate) or `base` (direct). Default `loopweaver`. |
| `--plan_model` | Planning model name (required for `loopweaver`). |
| `--gen_model` | Generation model name (required for `loopweaver`). |
| `--model` | Base model name (required for `base`). |
| `--dataset_dir` | Path to the input JSON file. Use `datasets/test/data.json` for the benchmark. |
| `--output_dir` | Path to write the generated output. |

## Evaluation

### Constraint accuracy

```bash
python evaluation/eval_acc.py                       # all four methods
# python evaluation/eval_acc.py --method loopweaver # single method
# python evaluation/eval_acc.py --method baseline
# python evaluation/eval_acc.py --method gen-only
# python evaluation/eval_acc.py --method plan-only
```

Constraint accuracy is the fraction of task constraints satisfied in the output, judged by an LLM with a strict denominator (a missing unit counts as failure).

### Text quality

```bash
python evaluation/eval_quality.py                     # all four methods
# python evaluation/eval_quality.py --methods loopweaver
```

Text quality is judged on four dimensions — Narrative Continuity, Entity & Memory Persistence, Temporal Groundedness, and Affective Consistency — and converted to a 0–100 score via `(native 1..5 - 1) * 25`. Requires an API key (see `JUDGE_API_KEY`).
