# LoopWeaver

Official resources of "LoopWeaver: Weaving Feedback Loops into Hierarchical Generation under Constraints". Yifan Zhu, Guanting Chen, Bing Wei, Haoran Luo. **NeurIPS 2026**.

> **Audit & Reproducibility Notes**
> - **Independent Two-Stage Initialization**: In the reported experiments and `train_pipeline.sh`, the planning DPO and generation DPO stages initialize independently from `BASE_MODEL_PATH` (coupled via the shared deterministic reward and feed-forward inference rather than chaining merged weights). `Generation_Module/merge_lora_model.py` saves the tokenizer alongside merged weights.
> - **Evaluation Protocol**: Reported `mean ± std` values reflect three repeated judge evaluation runs over a single generation run (evaluator variability). `evaluation/eval_quality.py` excludes both empty and completion/start-marker-only outputs (including repeated markers, logged in `excluded_records[].reason`) and outputs strict full-set scores. In `evaluation/Constraont_Acc/common.py`, `LOOPWEAVER_ENFORCE_BOUNDS=1` (default) filters 6 out-of-range Menu Week keys (W53–W55 across test IDs 343, 380, 385, 397; 6,316 in-range checks vs. 6,322 raw checks) and falls back to task-type limits (`52`/`100`) if `number` is absent; online evaluation and offline audit share the same strict `parse_yes_no()` parser.
> - **Explicit Role Routing, Budgets, and Control Flow**: `llms/llms.py` explicitly routes `role="base" | "plan" | "gen" | "filter"` calls (passed by `BaselineGen.py`, `PlanningAgent.py`, `GenerationAgent.py`, and `FilterAgent.py`) via independent `LOOPWEAVER_{BASE,PLAN,GEN,FILTER}_{API_BASE,API_KEY,MODEL_ID}` and `LOOPWEAVER_{BASE,PLAN,GEN_SEGMENT,FILTER}_MAX_TOKENS` settings (not silently overridden by `LOOPWEAVER_API_MODEL_ID` when `role` is explicit). `GenerationAgent.py` exits the Floor retry loop on parse success (`break`), initializes `length_requirement` outside the loop, and bounds diary length refinement (`LOOPWEAVER_MAX_REFINE_ITERS=3`); logged Floor runtimes in the paper reflect pre-fix measured runs.
> - **Training & Reward Implementation**: (1) `Planning_Module/DPOTrainer.py` builds prompts strictly from `(type, prompt)` without injecting `chosen` and passes `max_length`/`max_prompt_length` to `DPOConfig`; (2) `Generation_Module/DPOTrainer.py` strips `reward`/`advantage` metadata via an explicit target whitelist and uses segment-generation instructions; (3) `RewardAgent.py` supports both single-integer and hyphenated block-range keys (with or without explicit coordinates); and (4) diary birthday partial credit is strictly scoped to the matching week and specific member identifier. Final benchmark evaluation uses the independent evaluator in `evaluation/`.

## Overview

<div align="center">
  <img src="fig/fig_3_01.png" width="80%"/>
</div>

LoopWeaver applies the [feasibility filter](Planning_Module/Filter_example_use.py) only when constructing preference data offline. A shared deterministic reward ranks units to form preference pairs for two sequential DPO stages, one for planning and one for generation.

At [inference time](LoopWaver_model/LoopWeaver.py), the planner drafts and revises a complete hierarchical plan based on the prompt and its constraints, then passes the revised plan directly to the generator. The generator uses the prompt, the full plan, and the corresponding sub-plan to write each segment. It can generate segments concurrently and returns them in plan order.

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

### Model routing

[llms.py](llms/llms.py) selects the vLLM deployment independently for each role.

| Role | Caller | Served model ID |
|---|---|---|
| `base` | Direct generation (`--model`) | `LOOPWEAVER_BASE_MODEL_ID` |
| `plan` | Planning (`--plan_model`) | `LOOPWEAVER_PLAN_MODEL_ID` |
| `gen` | Generation (`--gen_model`) | `LOOPWEAVER_GEN_MODEL_ID` |
| `filter` | Offline feasibility filtering | `LOOPWEAVER_FILTER_MODEL_ID` |

1. A role's model ID takes precedence over a short alias such as `Qwen2.5-7B-Instruct`. A caller value containing a path separator or starting with `.` specifies a checkpoint. If it differs from the role's model ID after path normalization, the call raises `ValueError`. Unset the role's ID, match it to the checkpoint, or set `LOOPWEAVER_ALLOW_MODEL_ALIAS=1` to deliberately use the role's ID.
2. Without a role-specific ID, the caller's checkpoint path passes through unchanged. For known aliases, explicit roles use the built-in mapping. Only calls that omit the role consult `LOOPWEAVER_API_MODEL_ID` before that mapping, after checking the inferred `plan` or `gen` role's ID.

Each role's `LOOPWEAVER_{ROLE}_API_BASE` and `LOOPWEAVER_{ROLE}_API_KEY` take precedence over `LOOPWEAVER_API_BASE` and `LOOPWEAVER_API_KEY`, respectively. The defaults are `http://127.0.0.1:8004/v1` and `EMPTY`. The `gpt-4o-mini` client uses separate `GPT4O_*` settings.

Table 3(b) uses a `Llama-3.1-8B-Instruct` deployment. The default in [train_pipeline.sh](train_pipeline.sh) is a separate `Qwen2.5-7B-Instruct` deployment. To reproduce Table 3(b), configure the model name, base checkpoint and serving endpoints for the Llama run.

### Training

Generate the preference data locally from [400 seed prompts](datasets/seed/data.json). The training script samples plans twice from this pool and writes the results to separate directories. Each pass produces its own filtered plans, rewards and preference pairs. The generation stage uses the corresponding pass's plans.

| Pass | Input to each DPO trainer | Use |
|---|---|---|
| `train` | `--train_data_path` | Update the model on the generated preference pairs. |
| `dev` | `--eval_data_path` | Supply a second set of pairs for diagnostics on the same prompts. |

Periodic evaluation is off by default. Set --evaluation_strategy steps on the trainer to enable it. The two passes can produce identical outputs or pairs. A dev metric measures performance on familiar prompts and cannot establish generalization to unseen prompts. Use [the benchmark](datasets/test/data.json) for evaluation.

#### DPO training settings

For new runs, both [planning](Planning_Module/DPOTrainer.py) and [generation](Generation_Module/DPOTrainer.py) default to the updated trainer settings in the first column below (whereas Appendix G.1 Tables 5–6 document the archived Qwen2.5-7B run settings in the two right-hand columns). Both stages use AdamW, learning rate `5e-6`, DPO beta `0.1`, label smoothing `0.05`, LoRA alpha `32` and bfloat16.

| Trainer argument | Default for both stages | Archived 7B planning | Archived 7B generation |
|---|---:|---:|---:|
| `--lora_rank` | 16 | 8 | 8 |
| `--num_train_epochs` | 3 | 10 | 1 |
| `--lora_dropout` | 0.05 | 0.1 | 0.05 |
| `--disable_dropout` | false | true | true |
| `--per_device_train_batch_size` | 1 | 1 | 2 |
| `--gradient_accumulation_steps` | 16 | 1 | 1 |
| `--warmup_ratio` | 0.1 | 0 | 0 |

The two archive columns describe one Qwen2.5-7B training run from October 2026 (2,140 planning steps and 107 generation steps). The saved training arguments disabled dropout in both stages despite the dropout rates in the adapter configurations.

The [previous pipeline](https://github.com/cgtaa-cmyk/LoopWeaver/blob/18fc57ef2e5825fd988b8b609227e0e7e9a12ddd/train_pipeline.sh) used rank 8 and requested 10 epochs for both stages. When reproducing a specific checkpoint, pass its recorded settings to the corresponding trainer.

#### Run the pipeline

Export or set `MODEL_NAME`, `BASE_MODEL_PATH`, `GPU_PLAN` and `GPU_GEN` in [train_pipeline.sh](train_pipeline.sh). Start the model server, then run these commands from the repository root.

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

Choose a fresh `OUT` for each new run. The script refuses to overwrite a stage directory to keep intermediate files from different runs separate. The generation stage requires both sets of planning results from the same run.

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
| `--checkpoint_dir` | Optional directory for this run's checkpoints. By default, inference resumes from a directory based on the model, generator and dataset name. |

To generate fresh responses, choose an empty checkpoint directory and a new output file. Changing only `--output_dir` can reuse cached responses. To resume an interrupted run, reuse its checkpoint directory.

## Evaluation

Each command scores a saved output file once per selected method. It does not regenerate responses or average across runs. Evaluating the same file again measures variation in judging. For an average across independent generations, keep a separate output file and evaluation report for each generation.

The scripts leave randomness to the underlying libraries. Repeated calls can return identical results. The `seed` directory and the prompt checker's `--seed` argument refer to training data.

Use the examples below for one method. For a single pass over all four methods, configure `SAMPLE_PATHS` in [common.py](evaluation/Constraont_Acc/common.py) and omit the method and sample arguments.

### Constraint accuracy

```bash
python evaluation/eval_acc.py --method loopweaver \
  --sample /path/to/output.json --model /path/to/Qwen2.5-7B-Instruct \
  --out accuracy.json
```

Choose `baseline`, `gen-only`, `plan-only` or `loopweaver`. Supply all 400 benchmark rows for a full evaluation. The script counts scheduled checks in the supplied rows, including checks for missing units. It sends each matched check to the judge once. The same judgments produce all three percentages below.

| Field | Per constraint type | Overall |
|---|---|---|
| `acc_conditional` | Passed / judged | Mean of the three unrounded type scores |
| `coverage` | Judged / scheduled | Total judged / total scheduled |
| `acc_strict` | Passed / scheduled, counting missing units as failures | Mean of the three unrounded type scores |

The report includes the counts `yes`, `judged` and `expected` for Once, Range and Periodic. A zero denominator gives `null` (displayed as `N/A`). An accuracy average requires all three type scores.

Earlier releases rounded each strict score before averaging. Both averages now use full precision before rounding to two decimal places, which can change the last displayed digit of the strict average.

### Text quality

Set `JUDGE_ENDPOINT` to the full chat completions URL of your judge and provide the credential via `JUDGE_API_KEY` or `--key-file`.

```bash
python evaluation/eval_quality.py --methods loopweaver \
  --sample /path/to/output.json --out quality.json
```

The judge scores Narrative Continuity, Entity & Memory Persistence, Temporal Groundedness and Affective Consistency at temperature 0. Each score is converted to a 0–100 scale via `(score - 1) * 25`. The script saves per-response scores and prints their means. Failed requests may be retried, with only one successful judgment counted per response.

## Replaying a run with this revision

The included generators implement Base and LoopWeaver. For the planning ablation, pass a trained planning checkpoint and a base generator to main.py. For the generation ablation, reverse those roles. For Full, use both trained checkpoints. The ablation evaluators read saved responses. External CogWriter and LongWriter generators, historical judge logs and checkpoint manifests are outside this package.

### Input and output integrity

* Before a cache lookup, the pipeline validates the routes used by the selected mode. Configure served IDs explicitly for local deployments. Built-in paths under /path/to are examples. For GPT-4o-mini generation set GPT4O_BASE_URL and GPT4O_API_KEY.
* Inference caches depend on the complete input and routing settings including the requested and served models, endpoint, budgets and refinement settings. For a new run, new credentials or changed weights served under an unchanged ID, use a fresh directory. Empty outputs and failed units remain in the output for accounting. Their audit copies go to the failures subdirectory and cannot be resumed as successes. Keep the original full run when reporting results.
* When saving or resuming a LoopWeaver response, the input task and unit count determine the required plan and IDs. Every requested unit must have a successful status and a nonempty generated body for that task. The check rejects conflicting metadata, duplicate or missing IDs, and heading-only or marker-only bodies. Direct Base responses do not require a plan.
* Missing, conflicting, repeated or out-of-bounds plan identifiers fail validation. A generated ID must agree with the plan if present. The id_source field distinguishes plan and plan_and_response. Both evaluators reject empty, heading-only and marker-only prose. A baseline continuation is assigned to unit 1 only when the prompt supplies its heading, the raw split agrees, a body precedes an explicit unit 2 with text and no explicit unit 1 is present. This is a heuristic. Inspect first_unit_source alongside the unmodified response.
* Scoring uses stored keys. A prompt can mention several events under one key. In particular, 14 named menu events across 13 prompts lack a separate Once check. Block IDs are 10y+x+1 for zero-based (x,y). Range wording and column intervals can differ from the stored grid direction. Keep the check keys fixed for comparisons.
* Raw coverage uses 6,322 scheduled checks. To request that scope, set LOOPWEAVER_ENFORCE_BOUNDS=0 before collecting judgments. The default legal scope has 6,316 checks. A legal export cannot recover the missing out-of-range judgments. A matched, unparseable answer counts as a judged failure. With no valid quality responses, conditional quality is undefined and strict quality is zero for a nonempty test set.

### Offline audit commands

Save each evaluation in a fresh file. Use one fixed output file for the three judging runs. Keep the quality summary alongside its score file. Example commands for saved LoopWeaver runs are below.

    python scripts/audit_s01_quality.py --method-key loopweaver --total-n 400 --require-three-runs --runs q1.json q2.json q3.json
    python scripts/audit_s05_coverage.py --method-key loopweaver --judgments a1.json a2.json a3.json
    python -B -m unittest discover -s tests -v

Native reports record a unique run_id and digests of the input and judging settings. A repeated ID, input change, protocol change or mixture of traced and legacy runs is rejected. The ID identifies a local invocation. It cannot authenticate an external service or historical results. Equal scores alone are permitted. For legacy logs retain the original task records. Quality rows without a wrapper require --method-key. Every row ID must be scored or explicitly excluded. For legacy check lists use --scope raw or --scope legal and identify the method with --method-key. The quality option --method is only a display label.

### Training checks

* The filter isolates failed and conflicting decisions, including contradictory legacy values. The minimum reward gaps are 0.2 for planning and 0.5 for generation. The comparison is inclusive with an absolute tolerance of 1e-15 for subtraction round-off. Equal scores never form a pair. Stored scores are unchanged.
* The planning exporter and training loader preserve distinct event names, labels and details. They exclude empty, heading-only, marker-only and identical targets. The loader validates both training and development files, including detailed pairs. Re-export planning pairs from the saved reward records to recover fields omitted by an older exporter.
* Generation exports structured pairs. Generation ranks once and counts constructed pairs before removing failed, missing, marker-only and identical targets. It logs each reason and the retained total. Re-export older plan-only targets from the original reward records before generation training.
* The trainers log pre-truncation token counts for each split. The planning defaults are 1,256 prompt tokens and 1,270 total, with an optional --max_passage_length for completions. Generation defaults are 512 prompt, 1,536 completion and 2,048 total. The counts describe potential overflows under the selected tokenizer. Review them before interpreting training results. The limits are passed to TRL and can truncate inputs. Set them explicitly for the intended context and record the settings.
* For reproducibility, retain the input, checkpoint IDs, service configuration excluding keys, all generated responses, judgment files, exclusions, pair counts and training arguments. Report changed protocols as separate runs.
