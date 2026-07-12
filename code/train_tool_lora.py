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
    if "messages" not in sample or not isinstance(sample["messages"], list):
        raise ValueError("dataset records must contain a messages list")
    tool_samples = sum(
        1
        for record in records
        if any(message.get("role") == "assistant" and message.get("tool_calls") for message in record.get("messages", []))
    )
    return {"record_count": len(records), "tool_call_sample_count": tool_samples, "first_id": sample.get("id")}


def _write_plan(args: argparse.Namespace, dataset_info: dict, package_status: dict[str, bool]) -> Path:
    outdir = resolve_cli_path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    missing = [name for name, ok in package_status.items() if not ok]
    plan = {
        "model_path": args.model_path,
        "dataset": str(resolve_cli_path(args.dataset)),
        "eval_dataset": str(resolve_cli_path(args.eval_dataset)) if args.eval_dataset else None,
        "outdir": str(outdir),
        "dataset_info": dataset_info,
        "package_status": package_status,
        "missing_packages": missing,
        "recommended_command": (
            "accelerate launch code/train_tool_lora.py "
            f"--dataset {args.dataset} --model_path {args.model_path} --outdir {args.outdir} --run"
        ),
        "lora_config": {
            "r": args.lora_r,
            "alpha": args.lora_alpha,
            "dropout": args.lora_dropout,
            "target_modules": args.target_modules.split(","),
        },
        "training_config": {
            "epochs": args.epochs,
            "max_steps": args.max_steps,
            "learning_rate": args.learning_rate,
            "per_device_train_batch_size": args.batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "max_seq_length": args.max_seq_length,
            "fp16": True,
        },
    }
    target = outdir / "tool_lora_training_plan.json"
    write_json(plan, target)
    return target


def _run_training(args: argparse.Namespace) -> None:
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
    from trl import SFTConfig, SFTTrainer

    dataset_path = str(resolve_cli_path(args.dataset))
    outdir = str(resolve_cli_path(args.outdir))
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        torch_dtype="auto",
        device_map="auto",
    )
    dataset = load_dataset("json", data_files=dataset_path, split="train")
    eval_dataset = None
    if args.eval_dataset:
        eval_dataset = load_dataset("json", data_files=str(resolve_cli_path(args.eval_dataset)), split="train")

    def _format_tool_calls(tool_calls: list[dict]) -> str:
        compact_calls = []
        for call in tool_calls:
            if call.get("type") == "function" and isinstance(call.get("function"), dict):
                function = call["function"]
                try:
                    arguments = json.loads(function.get("arguments") or "{}")
                except json.JSONDecodeError:
                    arguments = function.get("arguments") or "{}"
                compact_calls.append(
                    {
                        "id": call.get("id"),
                        "name": function.get("name"),
                        "args": arguments,
                    }
                )
            else:
                compact_calls.append(call)
        return json.dumps(compact_calls, ensure_ascii=False, separators=(",", ":"))

    def formatting_func(example: dict) -> str:
        messages = example["messages"]
        chunks = []
        for message in messages:
            role = message.get("role", "unknown")
            content = message.get("content", "")
            chunks.append(f"<|im_start|>{role}\n{content}")
            tool_calls = message.get("tool_calls") or []
            if tool_calls:
                chunks.append("<tool_calls>\n" + _format_tool_calls(tool_calls) + "\n</tool_calls>")
            if role == "tool":
                tool_name = message.get("name")
                tool_call_id = message.get("tool_call_id")
                chunks.append(f"<tool_meta name=\"{tool_name}\" tool_call_id=\"{tool_call_id}\" />")
            chunks.append("<|im_end|>")
        return "\n".join(chunks)

    dataset = dataset.map(
        lambda example: {"text": formatting_func(example)},
        remove_columns=dataset.column_names,
        desc="Formatting train dataset",
    )
    if eval_dataset is not None:
        eval_dataset = eval_dataset.map(
            lambda example: {"text": formatting_func(example)},
            remove_columns=eval_dataset.column_names,
            desc="Formatting eval dataset",
        )

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[item.strip() for item in args.target_modules.split(",") if item.strip()],
    )
    common_args = dict(
        output_dir=outdir,
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_steps=args.max_steps,
        logging_steps=1,
        save_strategy="epoch",
        fp16=True,
        report_to=[],
        eval_strategy="epoch" if eval_dataset is not None else "no",
        save_total_limit=2,
        gradient_checkpointing=True,
    )
    try:
        training_args = SFTConfig(
            **common_args,
            max_length=args.max_seq_length,
            dataset_text_field="text",
        )
    except TypeError:
        training_args = TrainingArguments(**common_args)
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        eval_dataset=eval_dataset,
        args=training_args,
        peft_config=lora_config,
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(outdir)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Optional LoRA SFT entrypoint for B2/B3 tool-use data.")
    parser.add_argument("--dataset", default="../outputs/post_training_lab/sft/tool_sft_openai_messages.jsonl")
    parser.add_argument("--eval_dataset", default="")
    parser.add_argument("--model_path", default="/data/shixun/models/qwen/Qwen3.5-4B")
    parser.add_argument("--outdir", default="../outputs/tool_lora_sft")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--max_seq_length", type=int, default=2048)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument(
        "--target_modules",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    )
    parser.add_argument("--run", action="store_true", help="Actually start LoRA SFT. Without this flag, only validate and write a plan.")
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
