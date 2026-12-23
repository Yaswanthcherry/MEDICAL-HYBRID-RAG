"""
GPU-Optional LoRA / QLoRA Fine-Tuning Script for Medical Clinical SFT (Day 17).

Loads `data/medical_sft.jsonl` via HuggingFace `datasets`, validates formatting into
instruction/input -> `StructuredMedicalResponse` JSON supervision prompts, builds
`LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, ...)` (plus optional 4-bit NF4
QLoRA when `--use-qlora` is passed), and writes LoRA adapters to
`artifacts/medical_lora_adapter/`.

Supports `--dry-run` so dataset loading, prompt formatting, token-length audit, and
LoRA config setup execute cleanly on CPU without requiring GPU or bitsandbytes/peft/trl.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from typing import Any, Dict, List

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from datasets import load_dataset  # noqa: E402

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
APP_DIR = os.path.join(ROOT_DIR, "app")
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from schemas.clinical_output import StructuredMedicalResponse  # noqa: E402


def format_sft_prompt(example: Dict[str, Any]) -> str:
    """Format an SFT JSONL record into clean instruction + input + target JSON supervision text."""
    return (
        f"### Instruction:\n{example['instruction']}\n\n"
        f"### Clinical Context & Question:\n{example['input']}\n\n"
        f"### Structured JSON Response:\n{example['output']}"
    )


def build_lora_spec(
    *,
    base_model: str,
    use_qlora: bool,
    r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
) -> Dict[str, Any]:
    spec: Dict[str, Any] = {
        "base_model": base_model,
        "use_qlora": bool(use_qlora),
        "lora_config": {
            "r": r,
            "lora_alpha": lora_alpha,
            "lora_dropout": lora_dropout,
            "bias": "none",
            "task_type": "CAUSAL_LM",
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        },
        "sft_config": {
            "num_train_epochs": 3,
            "per_device_train_batch_size": 2,
            "gradient_accumulation_steps": 4,
            "learning_rate": 2e-4,
            "max_seq_length": 1024,
            "fp16_or_bf16": True,
        },
    }
    if use_qlora:
        spec["bnb_4bit_config"] = {
            "load_in_4bit": True,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_use_double_quant": True,
            "bnb_4bit_compute_dtype": "bfloat16",
        }
    return spec


def run_dry_run(
    train_file: str,
    eval_file: str,
    base_model: str,
    use_qlora: bool,
    output_dir: str,
) -> Dict[str, Any]:
    ds_dict = load_dataset(
        "json",
        data_files={"train": train_file, "eval": eval_file},
    )
    train_ds = ds_dict["train"]
    eval_ds = ds_dict["eval"]

    formatted_lengths: List[int] = []
    schema_errors: List[str] = []
    for idx, row in enumerate(train_ds):
        txt = format_sft_prompt(row)
        formatted_lengths.append(len(txt))
        try:
            StructuredMedicalResponse.model_validate_json(row["output"])
        except Exception as exc:
            schema_errors.append(f"train[{idx}]: {exc}")

    for idx, row in enumerate(eval_ds):
        try:
            StructuredMedicalResponse.model_validate_json(row["output"])
        except Exception as exc:
            schema_errors.append(f"eval[{idx}]: {exc}")

    spec = build_lora_spec(base_model=base_model, use_qlora=use_qlora)
    pkg_status = {
        pkg: bool(importlib.util.find_spec(pkg))
        for pkg in ("torch", "transformers", "datasets", "peft", "trl", "bitsandbytes")
    }

    summary = {
        "mode": "dry_run",
        "train_examples": len(train_ds),
        "eval_examples": len(eval_ds),
        "schema_valid_all": len(schema_errors) == 0,
        "schema_errors": schema_errors,
        "avg_prompt_chars": round(sum(formatted_lengths) / max(1, len(formatted_lengths)), 1),
        "max_prompt_chars": max(formatted_lengths) if formatted_lengths else 0,
        "output_dir": output_dir,
        "packages_detected": pkg_status,
        "lora_spec": spec,
    }
    print(json.dumps(summary, indent=2))
    if schema_errors:
        raise RuntimeError(f"SFT dataset validation failed with {len(schema_errors)} error(s).")
    return summary


def run_training(
    train_file: str,
    eval_file: str,
    base_model: str,
    use_qlora: bool,
    output_dir: str,
) -> None:
    missing = [p for p in ("peft", "trl") if not importlib.util.find_spec(p)]
    if use_qlora and not importlib.util.find_spec("bitsandbytes"):
        missing.append("bitsandbytes")
    if missing:
        raise RuntimeError(
            f"GPU training requires missing packages {missing}. "
            f"Install in a GPU/Colab environment: pip install peft trl"
            + (" bitsandbytes" if use_qlora else "")
        )

    import torch
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    ds = load_dataset("json", data_files={"train": train_file, "eval": eval_file})
    spec = build_lora_spec(base_model=base_model, use_qlora=use_qlora)

    model_kwargs: Dict[str, Any] = {"device_map": "auto"}
    if use_qlora:
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(base_model, **model_kwargs)
    lora_cfg = LoraConfig(**spec["lora_config"])
    sft_cfg = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=3,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        logging_steps=5,
        save_strategy="epoch",
        eval_strategy="epoch",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_cfg,
        train_dataset=ds["train"].map(lambda ex: {"text": format_sft_prompt(ex)}),
        eval_dataset=ds["eval"].map(lambda ex: {"text": format_sft_prompt(ex)}),
        peft_config=lora_cfg,
        processing_class=tokenizer,
    )
    trainer.train()
    os.makedirs(output_dir, exist_ok=True)
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Saved LoRA adapter -> {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Medical Hybrid RAG Day 17 LoRA/QLoRA Trainer")
    parser.add_argument(
        "--train-file",
        default=os.path.join(ROOT_DIR, "data", "medical_sft.jsonl"),
        help="Path to training JSONL dataset",
    )
    parser.add_argument(
        "--eval-file",
        default=os.path.join(ROOT_DIR, "data", "medical_sft_eval.jsonl"),
        help="Path to held-out eval JSONL dataset",
    )
    parser.add_argument(
        "--base-model",
        default="Qwen/Qwen2.5-1.5B-Instruct",
        help="HuggingFace causal LM identifier for LoRA fine-tuning",
    )
    parser.add_argument(
        "--output-dir",
        default=os.path.join(ROOT_DIR, "artifacts", "medical_lora_adapter"),
        help="Adapter checkpoint output directory",
    )
    parser.add_argument("--use-qlora", action="store_true", help="Enable 4-bit NF4 bitsandbytes quantization")
    parser.add_argument("--dry-run", action="store_true", help="Validate dataset, prompts & LoRA config on CPU")
    args = parser.parse_args()

    if args.dry_run:
        run_dry_run(
            train_file=args.train_file,
            eval_file=args.eval_file,
            base_model=args.base_model,
            use_qlora=args.use_qlora,
            output_dir=args.output_dir,
        )
    else:
        run_training(
            train_file=args.train_file,
            eval_file=args.eval_file,
            base_model=args.base_model,
            use_qlora=args.use_qlora,
            output_dir=args.output_dir,
        )


if __name__ == "__main__":
    main()
