import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                          PreTrainedModel,AutoConfig)
from functools import partial
import logging
from trl import DPOTrainer, DPOConfig
import transformers
from dataclasses import dataclass, field
from typing import Dict, Optional
from datasets import load_dataset, Dataset
import torch
import transformers
import torch.nn as nn
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple, Union
from peft import LoraConfig, TaskType

logger = logging.getLogger(__name__)


@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default=None)
    cache_dir: str = field(default="tmp")


@dataclass
class DataArguments:
    train_data_path: str = field(
        default=None,
        metadata={"help": "Path to the training data."},
    )
    eval_data_path: str = field(
        default=None,
        metadata={"help": "Path to the generated dev preference pairs."},
    )

    max_length: int = field(default=1270,metadata={"help":"Maximum all sequence length."},)
    max_prompt_length: int = field(default=1256,metadata={"help":"Maximum prompt prompt length."},)
    max_passage_length: Optional[int] = field(default=None, metadata={"help":"Optional limit on a plan completion."})


@dataclass
class TrainingArguments:
    """Command-line options for this training script."""
    optim: str = field(default="adamw_torch", metadata={"help": "The optimizer to use."})
    use_lora: bool = field(default=True)
    output_dir : str = field(default=None)
    save_steps : int = field(default=1000)
    eval_steps : int = field(default=200)
    per_device_train_batch_size: int = field(default=1)
    evaluation_strategy: str = field(default='no')
    logging_steps : int = field(default=10)
    logging_dir : str = field(default=None)
    bf16 : bool = field(default=True)
    fp16 : bool = field(default=False)
    # Defaults for new runs. Appendix G.1 describes the archived setup.
    num_train_epochs: int = field(default=3)
    lora_rank: int = field(default=16)
    lora_dropout: float = field(default=0.05)
    disable_dropout: bool = field(default=False)
    gradient_accumulation_steps: int = field(default=16)
    warmup_ratio: float = field(default=0.1)


def load_model_and_tokenizer(
    model_path: str,
    bf16: bool = False,
    fp16: bool = False,
):
    """load model and tokenizer"""

    assert not (bf16 and fp16), "bf16 or fp16, not both"
    if bf16:
        dtype = torch.bfloat16
    elif fp16:
        dtype = torch.float16
    else:
        dtype = torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer

def preprocessing(example, args, tokenizer):
    """Build planning DPO prompt strictly from (type, prompt) without referencing chosen/rejected."""
    one_item = {}

    plan_type = example.get("type", "")

    if plan_type == "Week":
        role_desc = "an expert planner"
        plan_name = "52-week plan"
    elif plan_type == "Floor":
        role_desc = "an expert architect and planner"
        plan_name = "100-floor plan"
    elif plan_type == "Menu Week" or plan_type == "Menu":
        role_desc = "an expert chef and planner"
        plan_name = "52-week menu plan"
    elif plan_type == "Block":
        role_desc = "an expert urban planner"
        plan_name = "100-block city plan"
    else:
        role_desc = "an expert planner"
        plan_name = "structured plan"

    user_requirements = str(example.get("prompt", ""))
    new_prompt = (
        f"You are {role_desc}. Create a precise {plan_name} that satisfies all user requirements.\n\n"
        f"User requirements:\n{user_requirements}\n\n"
        f"Produce the structured {plan_name} units satisfying all constraints."
    )

    messages = [
        {"role": "user", "content": new_prompt}
    ]

    item_input_ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

    one_item["prompt"] = item_input_ids
    one_item["chosen"] = str(example.get("chosen", ""))
    one_item["rejected"] = str(example.get("rejected", ""))

    return one_item


if __name__ == "__main__":
    parser = transformers.HfArgumentParser(
        (ModelArguments, DataArguments, TrainingArguments)
    )

    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s -   %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO
    )
    logger.info("Training/evaluation parameters %s", training_args)
    logger.info("MODEL parameters %s", model_args)
    logger.info("DATA parameters %s", data_args)

    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from LoopWaver_model.Agents.DPODataAgent import DPODataAgent
    from utils.length_audit import audit_lengths

    # Validate both splits before loading weights. Old or detailed exports must
    # satisfy the same target checks as newly exported planning pairs.
    train_data = DPODataAgent.load_planning_pairs(data_args.train_data_path)
    eval_data = (DPODataAgent.load_planning_pairs(data_args.eval_data_path, split="dev")
                 if data_args.eval_data_path else [])
    model, tokenizer = load_model_and_tokenizer(
        model_path=model_args.model_name_or_path,
        bf16=training_args.bf16,
        fp16=training_args.fp16,
    )
    partial_preprocess = partial(preprocessing, args=data_args, tokenizer=tokenizer)
    train_dataset = Dataset.from_list(train_data).map(partial_preprocess)
    eval_dataset = Dataset.from_list(eval_data).map(partial_preprocess) if eval_data else None

    for split, records in [("train", train_dataset), ("dev", eval_dataset)]:
        if records is not None:
            audit_lengths(split, records, tokenizer, data_args.max_prompt_length,
                          data_args.max_length, data_args.max_passage_length)

    dpo_config = DPOConfig(
        output_dir=training_args.output_dir,
        beta=0.1,
        loss_type='sigmoid',
        label_smoothing=0.05,
        disable_dropout=training_args.disable_dropout,
        sync_ref_model=False,
        ref_model_sync_steps=200,
        ref_model_mixup_alpha=0.5,
        per_device_train_batch_size=training_args.per_device_train_batch_size,
        num_train_epochs=training_args.num_train_epochs,
        gradient_accumulation_steps=training_args.gradient_accumulation_steps,
        warmup_ratio=training_args.warmup_ratio,
        optim=training_args.optim,
        bf16=training_args.bf16,
        fp16=training_args.fp16,
        learning_rate=5e-6,
        logging_steps=training_args.logging_steps,
        logging_dir=training_args.logging_dir,
        eval_strategy=training_args.evaluation_strategy if eval_dataset is not None else "no",
        save_steps=training_args.save_steps,
        eval_steps=training_args.eval_steps,
        max_length=data_args.max_length,
        max_prompt_length=data_args.max_prompt_length,
        max_completion_length=data_args.max_passage_length,
        label_names=["chosen", "rejected"],
        ddp_find_unused_parameters=False
    )

    # Let TRL attach the adapter once, using the same settings in both stages.
    lora_config = None
    if training_args.use_lora:
        lora_config = LoraConfig(
            r=training_args.lora_rank,
            lora_alpha=32,
            lora_dropout=training_args.lora_dropout,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            target_modules=["q_proj", "v_proj"],
        )

    dpo_trainer = DPOTrainer(
        model=model,
        args=dpo_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=lora_config,
    )

    dpo_trainer.train()
    dpo_trainer.save_model()
