import json
import logging
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Optional

import datasets
import pandas as pd
import torch
import transformers
from configs import SFTConfig
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, set_seed
from transformers.trainer_utils import get_last_checkpoint
from trl import ModelConfig, ScriptArguments, TrlParser, get_peft_config
from utils.callbacks import get_callbacks

logger = logging.getLogger(__name__)

try:
    from trl.trainer.utils import RepeatSampler as _has_new_trl

    _TRL_STRIP_LEGACY = True
except ImportError:
    _TRL_STRIP_LEGACY = False
if _TRL_STRIP_LEGACY:
    pass

DEFAULT_SFT_SYSTEM = (
    "You are working as an assistant of a chemist user. Follow the chemist's instruction "
    "and provide the final molecule as a SMILES string."
)
COT_SYSTEM_PROMPT = (
    "A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant "
    "first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning "
    "process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., "
    "<think> reasoning process here </think><answer> answer here </answer>"
)
from cot_v2_prompts import (
    S_CODON_ANSWER_V1,
    S_CODON_TRACE_V1,
    S_COT_V5_NOOPS,
    S_COT_V5_WITHOPS,
    S_MUMO_EXPLANATORY_V1,
    S_MUMO_EXPLANATORY_V2,
    S_MUMO_SFTB_ALIGNED_V2,
    S_RNA_SEQ_V1,
    S_RNA_SFTB_V1,
    S_SITE_MOTIF_LOCAL_DIFF_V2,
    S_SITE_MOTIF_MINUS_GOAL,
    S_SITE_MOTIF_MINUS_SAFEGUARDS,
    S_SITE_MOTIF_ACTION_ONLY,
    S_SITE_MOTIF_NOOPS,
    S_TDC_REDESIGN_V1,
    S_TDC_SFTB_ALIGNED_V1,
    S_TDC_SMILES_V1,
    S_TDC_MUMOLIKE_V1,
    S_TDC_EXPLANATORY_V2,
    S_TDC_EXPLANATORY_V2_COMPACT,
    S_TDC_DESIGN_CONTROL_V1,
)

_SYSTEM_PRESETS = {
    "smiles": DEFAULT_SFT_SYSTEM,
    "cot": COT_SYSTEM_PROMPT,
    "cot_v5_noops": S_COT_V5_NOOPS,
    "cot_v5_withops": S_COT_V5_WITHOPS,
    "site_motif_noops": S_SITE_MOTIF_NOOPS,
    "site_motif_local_diff_v2": S_SITE_MOTIF_LOCAL_DIFF_V2,
    "minus_goal": S_SITE_MOTIF_MINUS_GOAL,
    "minus_safeguards": S_SITE_MOTIF_MINUS_SAFEGUARDS,
    "action_only": S_SITE_MOTIF_ACTION_ONLY,
    "mumo_explanatory_v1": S_MUMO_EXPLANATORY_V1,
    "mumo_explanatory_v2": S_MUMO_EXPLANATORY_V2,
    "mumo_sftb_aligned_v2": S_MUMO_SFTB_ALIGNED_V2,
    "tdc_redesign_v1": S_TDC_REDESIGN_V1,
    "tdc_sftb_aligned_v1": S_TDC_SFTB_ALIGNED_V1,
    "tdc_smiles_v1": S_TDC_SMILES_V1,
    "tdc_mumolike_v1": S_TDC_MUMOLIKE_V1,
    "tdc_explanatory_v2": S_TDC_EXPLANATORY_V2,
    "tdc_explanatory_v2_compact": S_TDC_EXPLANATORY_V2_COMPACT,
    "tdc_design_control_v1": S_TDC_DESIGN_CONTROL_V1,
    "rna_seq_v1": S_RNA_SEQ_V1,
    "rna_sftb_v1": S_RNA_SFTB_V1,
    "codon_answer_v1": S_CODON_ANSWER_V1,
    "codon_trace_v1": S_CODON_TRACE_V1,
    "none": "",
}


@dataclass
class SFTScriptArguments(ScriptArguments):
    data_scale: str = field(default="light")
    subtask_selection: str = field(default="LogP,MR,QED")
    sft_data_path: Optional[str] = field(default=None)
    sft_answer_format: str = field(
        default="plain",
        metadata={"help": "plain | answer_tag | smiles_tag"},
    )
    sft_max_length: int = field(default=2048)
    sft_system_preset: str = field(
        default="smiles",
        metadata={
            "help": "default system when data has no 'system' field: smiles | cot | cot_v5_noops | cot_v5_withops | site_motif_noops | site_motif_local_diff_v2 | mumo_explanatory_v1 | mumo_explanatory_v2 | mumo_sftb_aligned_v2 | tdc_redesign_v1 | tdc_sftb_aligned_v1 | tdc_smiles_v1 | tdc_mumolike_v1 | tdc_explanatory_v2 | tdc_design_control_v1 | rna_seq_v1 | rna_sftb_v1 | codon_answer_v1 | codon_trace_v1 | none"
        },
    )
    sft_system: Optional[str] = field(default=None)
    sft_answer_loss_weight: float = field(
        default=1.0,
        metadata={
            "help": "Loss multiplier for tokens in the <answer>...</answer> block. 1.0 keeps standard SFT."
        },
    )


def init_wandb_training(training_args):
    env_run_name = os.environ.get("WANDB_RUN_NAME") or os.environ.get("WANDB_NAME")
    if env_run_name:
        training_args.run_name = env_run_name
        os.environ["WANDB_NAME"] = env_run_name
    elif getattr(training_args, "run_name", None) == getattr(
        training_args, "output_dir", None
    ):
        run_name = os.path.basename(os.path.normpath(training_args.output_dir))
        training_args.run_name = run_name
        os.environ["WANDB_NAME"] = run_name

    if training_args.wandb_entity is not None:
        os.environ["WANDB_ENTITY"] = training_args.wandb_entity
    if training_args.wandb_project is not None:
        os.environ["WANDB_PROJECT"] = training_args.wandb_project


def _is_subtask_selection(value, expected):
    if isinstance(value, str) and "," in value:
        return [item.strip() for item in value.split(",") if item.strip()] == list(
            expected
        )
    if isinstance(value, str):
        return value == expected
    return list(value) == list(expected)


def _load_records(script_args):
    if script_args.sft_data_path:
        path = script_args.sft_data_path
        if path.endswith(".csv"):
            records = pd.read_csv(path).to_dict("records")
        elif path.endswith(".jsonl"):
            with open(path, "r", encoding="utf-8") as f:
                records = [json.loads(line) for line in f if line.strip()]
        else:
            with open(path, "r", encoding="utf-8") as f:
                records = json.load(f)
        sft_system_literal = getattr(script_args, "sft_system", None)
        if sft_system_literal:
            default_system = sft_system_literal
        else:
            default_system = _SYSTEM_PRESETS.get(
                getattr(script_args, "sft_system_preset", "smiles"), DEFAULT_SFT_SYSTEM
            )
        return [
            {
                "instruction": item.get("instruction")
                or item.get("Instruction")
                or item.get("problem")
                or item.get("prompt"),
                "output": item.get("completion")
                or item.get("output")
                or item.get("molecule")
                or item.get("solution"),
                "system": item["system"] if "system" in item else default_system,
            }
            for item in records
        ]

    selection = script_args.subtask_selection
    if _is_subtask_selection(selection, ["LogP", "MR", "QED"]):
        path = f"data/OpenMolIns/{script_args.data_scale}/train.csv"
        df = pd.read_csv(path)
        df = df[df["SubTask"].isin(["LogP", "MR", "QED"])]
        return [
            {
                "instruction": row["Instruction"],
                "output": row["molecule"],
                "system": DEFAULT_SFT_SYSTEM,
            }
            for _, row in df.iterrows()
        ]

    if _is_subtask_selection(
        selection, ["AddComponent", "SubComponent", "DelComponent"]
    ):
        with open("data/structural_opt_light.json", "r", encoding="utf-8") as f:
            records = json.load(f)
        return [
            {
                "instruction": item["instruction"],
                "output": item["output"],
                "system": DEFAULT_SFT_SYSTEM,
            }
            for item in records
        ]

    if selection in {"bbbp+drd2+plogp", "bbbp+drd2+qed", "bbbp+plogp+qed"}:
        with open(
            f"data/TRAIN_multi_prop/IND_sft_train_data_{selection}.json",
            "r",
            encoding="utf-8",
        ) as f:
            records = json.load(f)
        return [
            {
                "instruction": item["instruction"],
                "output": item["output"],
                "system": DEFAULT_SFT_SYSTEM,
            }
            for item in records
        ]

    raise ValueError(f"Unsupported SFT data selection: {selection}")


def _format_prompt(tokenizer, system, instruction):
    if system is None:
        system = DEFAULT_SFT_SYSTEM
    messages = []
    if str(system).strip():
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": instruction})
    if (
        hasattr(tokenizer, "apply_chat_template")
        and tokenizer.chat_template is not None
    ):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    if str(system).strip():
        return f"{system}\n\nUser: {instruction}\nAssistant:"
    return f"User: {instruction}\nAssistant:"


def _format_completion(solution, answer_format):
    solution = str(solution).strip()
    if answer_format == "answer_tag":
        return f"<answer>{solution}</answer>"
    if answer_format == "smiles_tag":
        return f"<SMILES>{solution}</SMILES>"
    if answer_format != "plain":
        raise ValueError(f"Unsupported sft_answer_format={answer_format}")
    return solution


def _completion_ids_weights_and_stats(tokenizer, completion, answer_loss_weight):
    enc_kwargs = {"add_special_tokens": False}
    if answer_loss_weight != 1.0:
        enc_kwargs["return_offsets_mapping"] = True
    enc = tokenizer(completion, **enc_kwargs)
    ids = enc.input_ids

    if answer_loss_weight == 1.0:
        return ids, [1.0] * len(ids), 0, len(ids)

    match = re.search(r"<answer>.*?</answer>", completion, re.DOTALL | re.IGNORECASE)
    if not match:
        return ids, [1.0] * len(ids), 0, len(ids)

    offsets = enc.get("offset_mapping")
    if offsets is None:
        logger.warning(
            "Tokenizer did not return offset_mapping; falling back to ordinary SFT weights."
        )
        return ids, [1.0] * len(ids), 0, len(ids)

    answer_start, answer_end = match.span()
    weights = []
    answer_tokens = 0
    for start, end in offsets:
        is_answer = start < answer_end and end > answer_start
        weights.append(float(answer_loss_weight) if is_answer else 1.0)
        if is_answer:
            answer_tokens += 1
    return ids, weights, answer_tokens, len(ids)


def _build_tokenized_dataset(
    records, tokenizer, max_length, answer_format, answer_loss_weight
):
    ds = Dataset.from_list(records)
    eos = tokenizer.eos_token or ""
    strict = os.environ.get("SFT_STRICT_NO_TRUNCATE", "0") == "1"
    stats = {
        "truncated": 0,
        "max_seen": 0,
        "n": 0,
        "completion_tokens": 0,
        "answer_tokens": 0,
        "weighted_completion_tokens": 0.0,
        "weighted_answer_tokens": 0.0,
    }

    def tokenize_batch(batch):
        input_ids, attention_mask, labels, loss_weights = [], [], [], []
        for instruction, output, system in zip(
            batch["instruction"], batch["output"], batch["system"]
        ):
            prompt = _format_prompt(tokenizer, system, instruction)
            completion = _format_completion(output, answer_format) + eos
            prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
            (
                completion_ids,
                completion_weights,
                answer_tokens,
                completion_token_count,
            ) = _completion_ids_weights_and_stats(
                tokenizer, completion, answer_loss_weight
            )
            if len(completion_ids) != len(completion_weights):
                raise ValueError(
                    "Internal error: completion_ids and completion_weights length mismatch"
                )

            total = len(prompt_ids) + len(completion_ids)
            stats["n"] += 1
            stats["max_seen"] = max(stats["max_seen"], total)
            stats["completion_tokens"] += completion_token_count
            stats["answer_tokens"] += answer_tokens
            stats["weighted_completion_tokens"] += sum(completion_weights)
            stats["weighted_answer_tokens"] += answer_tokens * float(answer_loss_weight)
            if total > max_length:
                stats["truncated"] += 1
                if strict:
                    raise ValueError(
                        f"SFT sample exceeds sft_max_length={max_length} (needs {total}); "
                        "raise sft_max_length or fix the data (SFT_STRICT_NO_TRUNCATE=1)."
                    )
            if len(completion_ids) >= max_length:
                completion_ids = completion_ids[:max_length]
                completion_weights = completion_weights[:max_length]
                prompt_ids = []
            elif len(prompt_ids) + len(completion_ids) > max_length:
                prompt_ids = prompt_ids[: max_length - len(completion_ids)]

            ids = prompt_ids + completion_ids
            input_ids.append(ids)
            attention_mask.append([1] * len(ids))
            labels.append([-100] * len(prompt_ids) + completion_ids)
            loss_weights.append([0.0] * len(prompt_ids) + completion_weights)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "loss_weights": loss_weights,
        }

    out = ds.map(tokenize_batch, batched=True, remove_columns=ds.column_names)
    if stats["truncated"]:
        logger.warning(
            "SFT TRUNCATION: %d/%d samples exceeded sft_max_length=%d (max seen=%d tokens). "
            "These were clipped — raise sft_max_length to avoid corrupting samples.",
            stats["truncated"],
            stats["n"],
            max_length,
            stats["max_seen"],
        )
    else:
        logger.info(
            "SFT no truncation: all %d samples <= sft_max_length=%d (max seen=%d).",
            stats["n"],
            max_length,
            stats["max_seen"],
        )
    if stats["completion_tokens"]:
        logger.info(
            "SFT answer loss weighting: weight=%.2f answer_tokens=%d/%d raw_share=%.4f effective_share=%.4f",
            answer_loss_weight,
            stats["answer_tokens"],
            stats["completion_tokens"],
            stats["answer_tokens"] / max(1, stats["completion_tokens"]),
            stats["weighted_answer_tokens"]
            / max(1.0, stats["weighted_completion_tokens"]),
        )
    return out


class CausalLMCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features):
        max_len = max(len(item["input_ids"]) for item in features)
        pad_id = self.tokenizer.pad_token_id
        batch = {
            "input_ids": [],
            "attention_mask": [],
            "labels": [],
            "loss_weights": [],
        }
        for item in features:
            pad_len = max_len - len(item["input_ids"])
            batch["input_ids"].append(item["input_ids"] + [pad_id] * pad_len)
            batch["attention_mask"].append(item["attention_mask"] + [0] * pad_len)
            batch["labels"].append(item["labels"] + [-100] * pad_len)
            item_weights = item.get("loss_weights")
            if item_weights is None:
                item_weights = [
                    1.0 if label != -100 else 0.0 for label in item["labels"]
                ]
            batch["loss_weights"].append(item_weights + [0.0] * pad_len)
        return {
            "input_ids": torch.tensor(batch["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(batch["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(batch["labels"], dtype=torch.long),
            "loss_weights": torch.tensor(batch["loss_weights"], dtype=torch.float32),
        }


class AnswerWeightedTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model_accepts_loss_kwargs = False

    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        loss_weights = inputs.pop("loss_weights", None)
        if loss_weights is None:
            return super().compute_loss(
                model,
                inputs,
                return_outputs=return_outputs,
                num_items_in_batch=num_items_in_batch,
            )

        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        shift_weights = loss_weights[..., 1:].contiguous().to(shift_logits.dtype)

        vocab_size = shift_logits.shape[-1]
        loss_per_token = torch.nn.functional.cross_entropy(
            shift_logits.view(-1, vocab_size),
            shift_labels.view(-1),
            reduction="none",
            ignore_index=-100,
        ).view_as(shift_labels)
        label_mask = (shift_labels != -100).to(shift_logits.dtype)
        token_weights = shift_weights * label_mask
        loss = (loss_per_token * token_weights).sum() / token_weights.sum().clamp_min(
            1.0
        )
        return (loss, outputs) if return_outputs else loss


def _resolve_torch_dtype(torch_dtype):
    if torch_dtype in (None, "auto"):
        return torch_dtype
    if isinstance(torch_dtype, torch.dtype):
        return torch_dtype
    return getattr(torch, str(torch_dtype))


def main(script_args, training_args, model_args):
    set_seed(training_args.seed)
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    log_level = training_args.get_process_log_level()
    logger.setLevel(log_level)
    datasets.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()

    if "wandb" in training_args.report_to:
        init_wandb_training(training_args)

    last_checkpoint = None
    if os.path.isdir(training_args.output_dir):
        last_checkpoint = get_last_checkpoint(training_args.output_dir)

    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    _dtype_str = getattr(model_args, "torch_dtype", None) or getattr(
        model_args, "dtype", None
    )
    model_kwargs = {
        "revision": model_args.model_revision,
        "trust_remote_code": model_args.trust_remote_code,
        "torch_dtype": _resolve_torch_dtype(_dtype_str),
    }
    if model_args.attn_implementation:
        model_kwargs["attn_implementation"] = model_args.attn_implementation

    model = AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path, **model_kwargs
    )
    if getattr(training_args, "gradient_checkpointing", False):
        model.config.use_cache = False

    peft_config = get_peft_config(model_args)
    if peft_config is not None:
        from peft import get_peft_model

        model = get_peft_model(model, peft_config)

    records = _load_records(script_args)
    logger.info(f"Loaded {len(records)} SFT records")
    train_dataset = _build_tokenized_dataset(
        records=records,
        tokenizer=tokenizer,
        max_length=int(script_args.sft_max_length),
        answer_format=script_args.sft_answer_format,
        answer_loss_weight=float(script_args.sft_answer_loss_weight),
    )

    if getattr(training_args, "remove_unused_columns", None) is not False:
        logger.info(
            "Setting remove_unused_columns=False so custom loss_weights reach the collator."
        )
        training_args.remove_unused_columns = False

    trainer = AnswerWeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        tokenizer=tokenizer,
        data_collator=CausalLMCollator(tokenizer),
        callbacks=get_callbacks(training_args, model_args),
    )

    checkpoint = training_args.resume_from_checkpoint or last_checkpoint
    train_result = trainer.train(resume_from_checkpoint=checkpoint)
    trainer.log_metrics("train", train_result.metrics)
    trainer.save_metrics("train", train_result.metrics)
    trainer.save_state()

    if os.environ.get("REPO_SKIP_FINAL_SAVE", "0") == "1":
        logger.info("*** Skip final model save because REPO_SKIP_FINAL_SAVE=1 ***")
    else:
        trainer.save_model(training_args.output_dir)
        tokenizer.save_pretrained(training_args.output_dir)


def run():
    parser = TrlParser((SFTScriptArguments, SFTConfig, ModelConfig))
    try:
        script_args, training_args, model_args = parser.parse_args_and_config(
            fail_with_unknown_args=False
        )
    except TypeError:
        script_args, training_args, model_args = parser.parse_args_and_config()
    main(script_args, training_args, model_args)


if __name__ == "__main__":
    run()
