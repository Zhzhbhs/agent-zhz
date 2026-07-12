from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from b1_agent_runtime import run_agent
from b5_20236493_adapter import save_long_term_memory
from common.io_utils import read_json, write_json
from common.logging_utils import now_iso
from common.path_utils import resolve_cli_path
from trace_report import generate_trace_html


def _split_ids(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def _print_turn_summary(turn_dir: Path) -> None:
    trace = read_json(turn_dir / "trace.json")
    tool_names = []
    for turn in trace.get("turns", []):
        ai_message = turn.get("ai_message") or {}
        for call in ai_message.get("tool_calls", []):
            tool_names.append(call.get("name", "unknown"))
    if tool_names:
        print("Agent tools:", ", ".join(tool_names))
    print(f"Trace HTML: {turn_dir / 'agent_trace.html'}")


def _tool_names(trace: dict) -> list[str]:
    names = []
    for turn in trace.get("turns", []):
        for call in (turn.get("ai_message") or {}).get("tool_calls", []):
            name = call.get("name")
            if isinstance(name, str) and name:
                names.append(name)
    return names


def run_chat(args: argparse.Namespace) -> None:
    if args.memory_top_k < 1 or args.session_memory_window < 1:
        raise ValueError("memory_top_k and session_memory_window must be positive")
    outdir = resolve_cli_path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    tools_config = resolve_cli_path(args.tools_config)
    memory_config = resolve_cli_path(args.memory_config)
    model_config = resolve_cli_path(args.model_config)
    system_prompt = resolve_cli_path(args.system_prompt_path)
    try:
        runtime_timezone = ZoneInfo(args.timezone)
    except Exception as exc:
        raise ValueError(f"invalid timezone: {args.timezone}") from exc
    base_system_prompt = system_prompt.read_text(encoding="utf-8")
    selected_memory_ids = _split_ids(args.selected_memory_ids)
    generated_suffix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    session_id = args.session_id or f"{args.conversation_id}_{generated_suffix}"
    session_records = []
    last_auto_recalled: list[str] = []

    print("Local Agent Chat")
    print("Type /exit to quit. Type /memory to show selected memory ids.")
    print(f"session_id={session_id}")
    print(f"llm_mode={args.llm_mode}, auto_recall={args.auto_recall_memory}, output={outdir}")

    turn_index = 1
    while True:
        try:
            user_input = input("\nUser> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_input:
            continue
        if user_input in {"/exit", "exit", "quit"}:
            break
        if user_input == "/memory":
            print("Selected memory ids:", selected_memory_ids or "(none)")
            print("Last auto-recalled ids:", last_auto_recalled or "(none)")
            continue

        conversation_id = f"{session_id}_turn_{turn_index:03d}"
        turn_dir = outdir / f"turn_{turn_index:03d}"
        turn_dir.mkdir(parents=True, exist_ok=True)
        runtime_now = datetime.now(runtime_timezone)
        runtime_prompt = turn_dir / "runtime_system_prompt.txt"
        runtime_prompt.write_text(
            base_system_prompt.rstrip()
            + "\n\nRuntime temporal context (authoritative):\n"
            + f"- Current date: {runtime_now.date().isoformat()}\n"
            + f"- Current time zone: {args.timezone}\n"
            + "- Resolve relative terms such as today, current, this year, 今天, 当前, and 今年 from this date.\n"
            + "- An explicit date or year in the latest user message overrides older conversation or memory content.\n",
            encoding="utf-8",
        )
        runtime_input = {
            "conversation_id": conversation_id,
            "user_input": user_input,
            "system_prompt_path": str(runtime_prompt),
            "selected_memory_ids": selected_memory_ids,
            "use_global_memory": args.use_global_memory,
            "auto_recall_memory": args.auto_recall_memory,
            "memory_top_k": args.memory_top_k,
            "toolset": args.toolset,
            "max_turns": args.max_turns,
            "save_memory": args.save_memory,
        }
        runtime_path = turn_dir / "runtime_input.json"
        write_json(runtime_input, runtime_path)

        print("Agent> running...")
        try:
            result = run_agent(
                str(runtime_path),
                str(tools_config),
                str(memory_config),
                str(model_config),
                str(turn_dir),
                args.llm_mode,
            )
            generate_trace_html(turn_dir, turn_dir / "agent_trace.html", f"Chat Turn {turn_index}")
            answer = result.get("final_answer", "").strip()
            print("\nAgent>")
            print(answer if answer else "(empty answer)")
            _print_turn_summary(turn_dir)
            selected = result.get("selected_memory") or {}
            last_auto_recalled = list((selected.get("auto_recall") or {}).get("recalled_ids") or [])
            if last_auto_recalled:
                print("Auto-recalled memory:", ", ".join(last_auto_recalled))
            saved = result.get("saved_memory") or {}
            conversation_memory_id = saved.get("memory_id")
            if args.long_term_memory:
                trace = read_json(turn_dir / "trace.json")
                record = {
                    "conversation_id": conversation_id,
                    "user_input": user_input,
                    "final_answer": answer,
                    "tool_names": _tool_names(trace),
                    "timestamp": now_iso(),
                }
                session_records.append(record)
                long_term = save_long_term_memory(
                    str(memory_config),
                    session_id,
                    [record],
                    str(outdir),
                )
                print("Long-term memory:", long_term.get("memory_id"), long_term.get("path"))
                session_memory_id = long_term.get("memory_id")
                if session_memory_id:
                    selected_memory_ids = [
                        session_memory_id,
                        *[
                            item
                            for item in selected_memory_ids
                            if item != session_memory_id
                            and item != conversation_memory_id
                            and not item.startswith("mem_long_term_" + session_id)
                        ],
                    ][: args.session_memory_window]
            elif conversation_memory_id:
                selected_memory_ids = [
                    conversation_memory_id,
                    *[item for item in selected_memory_ids if item != conversation_memory_id],
                ][: args.session_memory_window]
        except Exception as exc:
            print(f"Agent error: {type(exc).__name__}: {exc}")
        turn_index += 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Interactive command-line chat for the local Agent.")
    parser.add_argument("--tools_config", default="../configs/tools.yaml")
    parser.add_argument("--memory_config", default="../configs/memory.yaml")
    parser.add_argument("--model_config", default="../configs/model.yaml")
    parser.add_argument("--system_prompt_path", default="../prompts/local_tool_agent.txt")
    parser.add_argument("--llm_mode", choices=["mock", "prompt_json", "native_tools"], default="mock")
    parser.add_argument("--toolset", default="basic_tools")
    parser.add_argument("--conversation_id", default="chat_demo")
    parser.add_argument("--session_id", default=None, help="Stable id for resuming one chat session; generated when omitted.")
    parser.add_argument("--selected_memory_ids", default="")
    parser.add_argument("--use_global_memory", action="store_true", default=True)
    parser.add_argument("--no_global_memory", dest="use_global_memory", action="store_false")
    parser.add_argument("--auto_recall_memory", action="store_true", default=True)
    parser.add_argument("--no_auto_recall_memory", dest="auto_recall_memory", action="store_false")
    parser.add_argument("--memory_top_k", type=int, default=4)
    parser.add_argument("--session_memory_window", type=int, default=3)
    parser.add_argument("--timezone", default="Asia/Shanghai")
    parser.add_argument("--long_term_memory", action="store_true", default=True)
    parser.add_argument("--no_long_term_memory", dest="long_term_memory", action="store_false")
    parser.add_argument("--max_turns", type=int, default=3)
    parser.add_argument("--save_memory", choices=["none", "conversation", "global"], default="conversation")
    parser.add_argument("--outdir", default="../outputs/chat_demo")
    return parser


def main(argv: list[str] | None = None) -> int:
    run_chat(build_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
