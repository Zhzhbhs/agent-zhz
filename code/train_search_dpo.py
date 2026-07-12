from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

from common.io_utils import read_text, write_json
from common.path_utils import resolve_cli_path


REQUIRED_PACKAGES = ["torch", "transformers", "datasets", "peft", "trl", "accelerate"]


def _package_status() -> dict[str, bool]:
    return {name: importlib.util.find_spec(name) is not None for name in REQUIRED_PACKAGES}


def _read_jsonl(path: Path) -> list[dict]:
    records = []
    for line in read_text(path).splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def _validate_dataset(path: Path) -> dict:
    records = _read_jsonl(path)
    if not records:
        raise ValueError(f"dataset is empty: {path}")
    sample = records[0]
    for key in ("prompt", "chosen", "rejected"):
        if key not in sample or not isinstance(sample[key], list):
            raise ValueError(f"preference records must contain list field: {key}")
    return {
        "record_count": len(records),
        "first_id": sample.get("id"),
        "has_metadata": isinstance(sample.get("metadata"), dict),
    }


def _write_plan(args: argparse.Namespace, dataset_info: dict, package_status: dict[str, bool]) -> Path:
    outdir = resolve_cli_path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    missing = [name for name, ok in package_status.items() if not ok]
    plan = {
        "method": "mini_rlvr_to_dpo",
        "model_path": args.model_path,
        "initial_adapter_path": args.initial_adapter_path,
        "dataset": str(resolve_cli_path(args.dataset)),
        "outdir": str(outdir),
        "dataset_info": dataset_info,
        "package_status": package_status,
        "missing_packages": missing,
        "dpo_config": {
            "beta": args.beta,
            "epochs": args.epochs,
            "max_steps": args.max_steps,
            "learning_rate": args.learning_rate,
            "per_device_train_batch_size": args.batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "max_length": args.max_length,
            "eval_ratio": args.eval_ratio,
            "fp16": True,
        },
        "lora_config": {
            "r": args.lora_r,
            "alpha": args.lora_alpha,
            "dropout": args.lora_dropout,
            "target_modules": args.target_modules.split(","),
        },
    }
    target = outdir / "search_dpo_training_plan.json"
    write_json(plan, target)
    return target


def _format_tool_calls(tool_calls: list[dict]) -> str:
    compact_calls = []
    for call in tool_calls:
        if call.get("type") == "function" and isinstance(call.get("function"), dict):
            function = call["function"]
            try:
                arguments = json.loads(function.get("arguments") or "{}")
            except json.JSONDecodeError:
                arguments = function.get("arguments") or "{}"
            compact_calls.append({"id": call.get("id"), "name": function.get("name"), "args": arguments})
        else:
            compact_calls.append(call)
    return json.dumps(compact_calls, ensure_ascii=False, separators=(",", ":"))


def _format_messages(messages: list[dict]) -> str:
    chunks = []
    for message in messages:
        role = message.get("role", "unknown")
        content = message.get("content", "")
        chunks.append(f"<|im_start|>{role}\n{content}")
        tool_calls = message.get("tool_calls") or []
        if tool_calls:
            chunks.append("<tool_calls>\n" + _format_tool_calls(tool_calls) + "\n</tool_calls>")
        if role == "tool":
            chunks.append(
                f"<tool_meta name=\"{message.get('name')}\" tool_call_id=\"{message.get('tool_call_id')}\" />"
            )
        chunks.append("<|im_end|>")
    return "\n".join(chunks)


def _run_training(args: argparse.Namespace) -> None:
    import torch
    from datasets import load_dataset
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer

    dataset_path = str(resolve_cli_path(args.dataset))
    outdir = str(resolve_cli_path(args.outdir))
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    if args.initial_adapter_path:
        adapter_path = resolve_cli_path(args.initial_adapter_path)
        if not adapter_path.exists():
            raise FileNotFoundError(f"initial adapter path does not exist: {adapter_path}")
        model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=True)
        peft_config = None
    else:
        peft_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[item.strip() for item in args.target_modules.split(",") if item.strip()],
        )

    dataset = load_dataset("json", data_files=dataset_path, split="train")

    def convert(example: dict) -> dict:
        return {
            "prompt_text": _format_messages(example["prompt"]),
            "chosen_text": _format_messages(example["chosen"]),
            "rejected_text": _format_messages(example["rejected"]),
        }

    dataset = dataset.map(convert, remove_columns=dataset.column_names, desc="Formatting DPO dataset")
    dataset = dataset.rename_columns({"prompt_text": "prompt", "chosen_text": "chosen", "rejected_text": "rejected"})
    split = None
    eval_dataset = None
    eval_ratio = max(0.0, min(0.5, args.eval_ratio))
    if eval_ratio > 0 and len(dataset) >= 10:
        split = dataset.train_test_split(test_size=eval_ratio, seed=42, shuffle=True)
        train_dataset = split["train"]
        eval_dataset = split["test"]
    else:
        train_dataset = dataset

    dpo_args = DPOConfig(
        output_dir=outdir,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        logging_steps=1,
        save_strategy="epoch",
        save_total_limit=2,
        fp16=True,
        report_to=[],
        eval_strategy="epoch" if eval_dataset is not None else "no",
        gradient_checkpointing=True,
        max_length=args.max_length,
        beta=args.beta,
    )
    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model(outdir)
    write_json(
        {
            "train_record_count": len(train_dataset),
            "eval_record_count": len(eval_dataset) if eval_dataset is not None else 0,
            "split": {"eval_ratio": eval_ratio, "seed": 42} if split is not None else None,
        },
        Path(outdir) / "search_dpo_dataset_split.json",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a mini RLVR-to-DPO LoRA adapter from verifier preference pairs.")
    parser.add_argument("--dataset", default="../outputs/search_post_training_lab_serpapi_150/sft/search_preference_pairs.jsonl")
    parser.add_argument("--model_path", default="/data/shixun/models/qwen/Qwen3.5-4B")
    parser.add_argument("--initial_adapter_path", default="../outputs/search_tool_lora_serpapi_150_lora")
    parser.add_argument("--outdir", default="../outputs/search_tool_dpo_serpapi_150_lora")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--learning_rate", type=float, default=5e-7)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--max_length", type=int, default=1536)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--eval_ratio", type=float, default=0.1)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument(
        "--target_modules",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    )
    parser.add_argument("--run", action="store_true", help="Actually start DPO training. Without this flag, only validate and write a plan.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    dataset = resolve_cli_path(args.dataset)
    dataset_info = _validate_dataset(dataset)
    package_status = _package_status()
    plan_path = _write_plan(args, dataset_info, package_status)
    print(plan_path)
    if not args.run:
        return 0
    missing = [name for name, ok in package_status.items() if not ok]
    if missing:
        print("missing packages: " + ", ".join(missing))
        return 2
    _run_training(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
