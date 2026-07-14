from __future__ import annotations

import argparse
from pathlib import Path

import b3_tool_layer
from b1_agent_runtime import run_agent
from common.io_utils import read_json, write_json
from common.path_utils import bootstrap_project_root, resolve_cli_path


PROJECT_ROOT = bootstrap_project_root()


def run_checkpoint_demo(args: argparse.Namespace) -> dict:
    outdir = resolve_cli_path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    runtime_path = outdir / "runtime_checkpoint_input.json"
    write_json(
        {
            "conversation_id": "b1_checkpoint_evidence",
            "execution_mode": "integrated",
            "user_input": "请使用 file_reader 读取 docs/agent_intro.txt，并总结三个要点。",
            "system_prompt_path": str(PROJECT_ROOT / "prompts" / "local_tool_agent.txt"),
            "selected_memory_ids": [],
            "use_global_memory": False,
            "auto_recall_memory": False,
            "entity_retrieval_enabled": False,
            "toolset": "basic_tools",
            "max_turns": 3,
            "save_memory": "none",
            "reflection_enabled": False,
        },
        runtime_path,
    )

    tools_config = str(resolve_cli_path(args.tools_config))
    memory_config = str(resolve_cli_path(args.memory_config))
    model_config = str(resolve_cli_path(args.model_config))
    original_execute = b3_tool_layer.execute_tool_calls
    interrupted = False

    def interrupt_after_b4(*_args, **_kwargs):
        raise KeyboardInterrupt("intentional checkpoint evidence interruption")

    b3_tool_layer.execute_tool_calls = interrupt_after_b4
    try:
        run_agent(
            str(runtime_path),
            tools_config,
            memory_config,
            model_config,
            str(outdir),
            "mock",
        )
    except KeyboardInterrupt:
        interrupted = True
    finally:
        b3_tool_layer.execute_tool_calls = original_execute

    checkpoint_path = outdir / "checkpoint.json"
    checkpoint = read_json(checkpoint_path)
    pending = checkpoint.get("pending_tool_calls") if isinstance(checkpoint, dict) else None
    if not interrupted or checkpoint.get("status") != "running" or not isinstance(pending, list) or not pending:
        raise RuntimeError("failed to capture the intended B4-to-B3 checkpoint")
    write_json(checkpoint, outdir / "interrupted_checkpoint_snapshot.json")

    resumed = run_agent(
        str(runtime_path),
        tools_config,
        memory_config,
        model_config,
        str(outdir),
        "mock",
        str(checkpoint_path),
    )
    final_checkpoint = read_json(checkpoint_path)
    trace = read_json(outdir / "trace.json")
    summary = {
        "status": "success" if resumed.get("status") == "success" else "error",
        "intentional_interruption_observed": interrupted,
        "resume_boundary": "after B4 AIMessage and before B3 tool execution",
        "pending_tool_calls_before_resume": len(pending),
        "pending_tool_calls_after_resume": len(final_checkpoint.get("pending_tool_calls", [])),
        "final_status": resumed.get("status"),
        "tool_rounds_used": trace.get("tool_rounds_used"),
        "llm_call_count": trace.get("llm_call_count"),
        "checkpoint_path": str(checkpoint_path),
        "interrupted_snapshot_path": str(outdir / "interrupted_checkpoint_snapshot.json"),
        "trace_path": str(outdir / "trace.json"),
        "final_answer_path": str(outdir / "final_answer.md"),
    }
    if (
        summary["status"] != "success"
        or summary["pending_tool_calls_after_resume"] != 0
        or int(summary["tool_rounds_used"] or 0) < 1
        or int(summary["llm_call_count"] or 0) < 2
    ):
        summary["status"] = "error"
    write_json(summary, outdir / "checkpoint_resume_evidence.json")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate B1 checkpoint/resume evidence without loading a model.")
    parser.add_argument("--tools_config", default="../configs/tools.yaml")
    parser.add_argument("--memory_config", default="../configs/memory.yaml")
    parser.add_argument("--model_config", default="../configs/model.yaml")
    parser.add_argument("--outdir", required=True)
    return parser


def main() -> int:
    try:
        result = run_checkpoint_demo(build_parser().parse_args())
        print(result["checkpoint_path"])
        return 0 if result["status"] == "success" else 1
    except Exception as exc:
        print(f"fatal: {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
