from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import threading
import uuid
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse
from zoneinfo import ZoneInfo

from b1_agent_runtime import run_agent
from b3_tool_layer import get_tools_schema
from b5_20236493_adapter import save_long_term_memory
from common.io_utils import read_json, read_yaml, write_json, write_text
from common.logging_utils import now_iso
from trace_report import generate_trace_html


SESSION_ID_RE = re.compile(r"^chat_[A-Za-z0-9_-]{6,80}$")
MAX_REQUEST_BYTES = 64 * 1024


def _inside(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _tool_names(trace: dict) -> list[str]:
    names: list[str] = []
    for turn in trace.get("turns", []):
        for call in (turn.get("ai_message") or {}).get("tool_calls", []):
            name = call.get("name")
            if isinstance(name, str) and name and name not in names:
                names.append(name)
    return names


def _reflection_summaries(trace: dict) -> list[dict]:
    summaries = []
    for record in trace.get("reflections", []):
        if not isinstance(record, dict):
            continue
        reflection = record.get("reflection")
        failure = record.get("failure_event")
        if not isinstance(reflection, dict):
            continue
        failure = failure if isinstance(failure, dict) else {}
        next_action = reflection.get("next_action")
        next_action = next_action if isinstance(next_action, dict) else {}
        hints = next_action.get("required_args_hint")
        summaries.append(
            {
                "failure_type": reflection.get("failure_type") or failure.get("failure_type") or "UNKNOWN",
                "message": failure.get("message", ""),
                "root_cause": reflection.get("root_cause", ""),
                "repair_strategy": reflection.get("repair_strategy", ""),
                "next_action": {
                    "type": next_action.get("type", ""),
                    "preferred_tool": next_action.get("preferred_tool"),
                    "required_args_hint": hints if isinstance(hints, dict) else {},
                },
                "enforced": bool(record.get("enforced", False)),
            }
        )
    return summaries


class AgentWebState:
    def __init__(self, args: argparse.Namespace) -> None:
        self.project_root = Path(args.project_root).resolve()
        self.static_root = Path(args.static_root).resolve()
        self.output_root = Path(args.outdir).resolve()
        self.sessions_root = self.output_root / "sessions"
        self.sessions_root.mkdir(parents=True, exist_ok=True)
        self.tools_config = Path(args.tools_config).resolve()
        self.memory_config = Path(args.memory_config).resolve()
        self.model_config = Path(args.model_config).resolve()
        self.system_prompt_path = Path(args.system_prompt_path).resolve()
        self.base_system_prompt = self.system_prompt_path.read_text(encoding="utf-8")
        self.llm_mode = args.llm_mode
        self.toolset = args.toolset
        self.max_turns = args.max_turns
        self.memory_top_k = args.memory_top_k
        self.session_memory_window = args.session_memory_window
        self.save_memory = args.save_memory
        self.long_term_memory = args.long_term_memory
        self.auto_recall_memory = args.auto_recall_memory
        self.timezone_name = args.timezone
        self.timezone = ZoneInfo(args.timezone)
        self.chat_lock = threading.RLock()

        system_artifacts = self.output_root / "system"
        self.tools_schema = get_tools_schema(str(self.tools_config), self.toolset, str(system_artifacts))
        model_payload = self._read_model_config()
        model = model_payload.get("model", {}) if isinstance(model_payload, dict) else {}
        self.model_name = str(model.get("model_name_or_path", "Qwen3.5-4B"))
        self.adapter_path = str(model.get("lora_adapter_path", ""))

    def _read_model_config(self) -> dict:
        try:
            payload = read_yaml(self.model_config)
            return payload if isinstance(payload, dict) else {}
        except Exception:
            return {}

    def _session_dir(self, session_id: str) -> Path:
        if not SESSION_ID_RE.fullmatch(session_id):
            raise ValueError("invalid session id")
        path = (self.sessions_root / session_id).resolve()
        if not _inside(path, self.sessions_root):
            raise ValueError("unsafe session path")
        return path

    def _session_path(self, session_id: str) -> Path:
        return self._session_dir(session_id) / "session.json"

    def create_session(self) -> dict:
        timestamp = datetime.now(self.timezone).strftime("%Y%m%d_%H%M%S")
        session_id = f"chat_{timestamp}_{uuid.uuid4().hex[:6]}"
        created = now_iso()
        payload = {
            "session_id": session_id,
            "title": "新对话",
            "created_at": created,
            "updated_at": created,
            "turn_count": 0,
            "messages": [],
            "selected_memory_ids": [],
        }
        directory = self._session_dir(session_id)
        directory.mkdir(parents=True, exist_ok=False)
        write_json(payload, directory / "session.json")
        write_text(str(directory) + "\n", self.output_root / "LATEST_SESSION.txt")
        return payload

    def get_session(self, session_id: str) -> dict:
        path = self._session_path(session_id)
        if not path.exists():
            raise FileNotFoundError("session not found")
        payload = read_json(path)
        if not isinstance(payload, dict):
            raise ValueError("session file must contain an object")
        return payload

    def list_sessions(self) -> list[dict]:
        sessions = []
        for path in self.sessions_root.glob("chat_*/session.json"):
            try:
                payload = read_json(path)
            except Exception:
                continue
            if not isinstance(payload, dict):
                continue
            sessions.append(
                {
                    "session_id": payload.get("session_id"),
                    "title": payload.get("title", "新对话"),
                    "created_at": payload.get("created_at"),
                    "updated_at": payload.get("updated_at"),
                    "turn_count": payload.get("turn_count", 0),
                    "preview": next(
                        (
                            str(item.get("content", ""))[:90]
                            for item in reversed(payload.get("messages", []))
                            if item.get("role") == "assistant"
                        ),
                        "",
                    ),
                }
            )
        return sorted(sessions, key=lambda item: str(item.get("updated_at", "")), reverse=True)

    def _runtime_prompt(self, turn_dir: Path) -> Path:
        runtime_now = datetime.now(self.timezone)
        path = turn_dir / "runtime_system_prompt.txt"
        path.write_text(
            self.base_system_prompt.rstrip()
            + "\n\nRuntime temporal context (authoritative):\n"
            + f"- Current date: {runtime_now.date().isoformat()}\n"
            + f"- Current time zone: {self.timezone_name}\n"
            + "- Resolve relative terms such as today, current, this year, 今天, 当前, and 今年 from this date.\n"
            + "- An explicit date or year in the latest user message overrides older conversation or memory content.\n",
            encoding="utf-8",
        )
        return path

    def send_message(self, session_id: str, user_text: str) -> dict:
        text = user_text.strip()
        if not text:
            raise ValueError("message cannot be empty")
        if len(text) > 12000:
            raise ValueError("message is too long")

        with self.chat_lock:
            session = self.get_session(session_id)
            turn_index = int(session.get("turn_count", 0)) + 1
            turn_name = f"turn_{turn_index:03d}"
            session_dir = self._session_dir(session_id)
            turn_dir = session_dir / "turns" / turn_name
            turn_dir.mkdir(parents=True, exist_ok=False)
            timestamp = now_iso()
            session.setdefault("messages", []).append(
                {"id": f"user_{turn_index:03d}", "role": "user", "content": text, "timestamp": timestamp}
            )
            if session.get("title") == "新对话":
                session["title"] = text.replace("\n", " ")[:28] or "新对话"
            session["updated_at"] = timestamp
            write_json(session, session_dir / "session.json")

            runtime_prompt = self._runtime_prompt(turn_dir)
            conversation_id = f"{session_id}_turn_{turn_index:03d}"
            runtime_input = {
                "conversation_id": conversation_id,
                "user_input": text,
                "system_prompt_path": str(runtime_prompt),
                "selected_memory_ids": list(session.get("selected_memory_ids", [])),
                "use_global_memory": True,
                "auto_recall_memory": self.auto_recall_memory,
                "memory_top_k": self.memory_top_k,
                "toolset": self.toolset,
                "max_turns": self.max_turns,
                "save_memory": self.save_memory,
                "reflection_enabled": True,
                "max_reflection_retries": 1,
            }
            runtime_path = turn_dir / "runtime_input.json"
            write_json(runtime_input, runtime_path)

            try:
                result = run_agent(
                    str(runtime_path),
                    str(self.tools_config),
                    str(self.memory_config),
                    str(self.model_config),
                    str(turn_dir),
                    self.llm_mode,
                )
                generate_trace_html(turn_dir, turn_dir / "agent_trace.html", f"Web Chat {turn_name}")
                answer = str(result.get("final_answer", "")).strip()
                trace = read_json(turn_dir / "trace.json")
                tool_names = _tool_names(trace)
                reflections = _reflection_summaries(trace)
                status = str(result.get("status", "unknown"))

                record = {
                    "conversation_id": conversation_id,
                    "user_input": text,
                    "final_answer": answer,
                    "tool_names": tool_names,
                    "timestamp": now_iso(),
                }
                conversation_memory_id = (result.get("saved_memory") or {}).get("memory_id")
                selected = list(session.get("selected_memory_ids", []))
                long_term_id = None
                memory_save_status = "disabled"
                memory_save_error = None
                if self.long_term_memory and answer:
                    try:
                        long_term = save_long_term_memory(
                            str(self.memory_config), session_id, [record], str(session_dir)
                        )
                        long_term_id = long_term.get("memory_id")
                        memory_save_status = str(long_term.get("status", "success"))
                    except Exception as exc:
                        # Memory persistence is auxiliary.  A write failure must not
                        # replace an otherwise valid model answer with a turn error.
                        memory_save_status = "error"
                        memory_save_error = {
                            "type": type(exc).__name__,
                            "message": str(exc),
                        }
                if long_term_id:
                    selected = [
                        long_term_id,
                        *[
                            item
                            for item in selected
                            if item != long_term_id
                            and item != conversation_memory_id
                            and not item.startswith("mem_long_term_" + session_id)
                        ],
                    ][: self.session_memory_window]
                elif conversation_memory_id:
                    selected = [
                        conversation_memory_id,
                        *[item for item in selected if item != conversation_memory_id],
                    ][: self.session_memory_window]
                session["selected_memory_ids"] = selected

                assistant_message = {
                    "id": f"assistant_{turn_index:03d}",
                    "role": "assistant",
                    "content": answer or "（模型没有生成文本回答，请查看运行轨迹。）",
                    "timestamp": now_iso(),
                    "status": status,
                    "tools": tool_names,
                    "reflections": reflections,
                    "reflection_count": len(reflections),
                    "elapsed_ms": result.get("elapsed_ms"),
                    "memory": {
                        "cross_session_enabled": self.cross_session_memory_enabled,
                        "auto_recalled_ids": list(
                            ((result.get("selected_memory") or {}).get("auto_recall") or {}).get(
                                "recalled_ids", []
                            )
                        ),
                        "long_term_id": long_term_id,
                        "save_status": memory_save_status,
                        "save_error": memory_save_error,
                    },
                    "artifacts": {
                        "trace_html": f"/artifacts/{session_id}/turns/{turn_name}/agent_trace.html",
                        "trace_json": f"/artifacts/{session_id}/turns/{turn_name}/trace.json",
                        "messages_json": f"/artifacts/{session_id}/turns/{turn_name}/messages.json",
                        "tool_messages_json": f"/artifacts/{session_id}/turns/{turn_name}/tool_messages.json",
                        "selected_memory_json": f"/artifacts/{session_id}/turns/{turn_name}/selected_memory.json",
                        "final_answer": f"/artifacts/{session_id}/turns/{turn_name}/final_answer.md",
                    },
                }
            except Exception as exc:
                assistant_message = {
                    "id": f"assistant_{turn_index:03d}",
                    "role": "assistant",
                    "content": f"运行失败：{type(exc).__name__}: {exc}",
                    "timestamp": now_iso(),
                    "status": "error",
                    "tools": [],
                    "artifacts": {},
                }

            session["messages"].append(assistant_message)
            session["turn_count"] = turn_index
            session["updated_at"] = assistant_message["timestamp"]
            write_json(session, session_dir / "session.json")
            return {"session": session, "message": assistant_message}

    def config_payload(self) -> dict:
        return {
            "model": "Qwen3.5-4B + Search DPO",
            "model_name_or_path": self.model_name,
            "adapter_path": self.adapter_path,
            "provider": os.getenv("AGENT_NETWORK_SEARCH_PROVIDER", "serpapi"),
            "toolset": self.toolset,
            "skill_count": len(self.tools_schema),
            "timezone": self.timezone_name,
            "long_term_memory": self.long_term_memory,
            "auto_recall_memory": self.auto_recall_memory,
            "save_memory": self.save_memory,
            "cross_session_memory": self.cross_session_memory_enabled,
            "reflection_enabled": True,
        }

    @property
    def cross_session_memory_enabled(self) -> bool:
        return self.auto_recall_memory and (
            self.long_term_memory or self.save_memory != "none"
        )


class AgentWebHandler(BaseHTTPRequestHandler):
    server_version = "AgentWeb/1.0"

    @property
    def state(self) -> AgentWebState:
        return self.server.state  # type: ignore[attr-defined]

    def _json(self, payload: object, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status: int, message: str) -> None:
        self._json({"error": message}, status)

    def _read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > MAX_REQUEST_BYTES:
            raise ValueError("invalid request body size")
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("JSON body must be an object")
        return payload

    def _serve_file(self, path: Path) -> None:
        if not path.exists() or not path.is_file():
            self._error(HTTPStatus.NOT_FOUND, "file not found")
            return
        body = path.read_bytes()
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if mime.startswith("text/") or mime in {"application/json", "application/javascript"}:
            mime += "; charset=utf-8"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        path = unquote(urlparse(self.path).path)
        try:
            if path == "/api/config":
                self._json(self.state.config_payload())
                return
            if path == "/api/skills":
                self._json({"skills": self.state.tools_schema})
                return
            if path == "/api/sessions":
                self._json({"sessions": self.state.list_sessions()})
                return
            session_match = re.fullmatch(r"/api/sessions/([^/]+)", path)
            if session_match:
                self._json(self.state.get_session(session_match.group(1)))
                return
            artifact_match = re.fullmatch(r"/artifacts/([^/]+)/(.*)", path)
            if artifact_match:
                session_dir = self.state._session_dir(artifact_match.group(1))
                target = (session_dir / artifact_match.group(2)).resolve()
                if not _inside(target, session_dir):
                    self._error(HTTPStatus.FORBIDDEN, "unsafe artifact path")
                    return
                self._serve_file(target)
                return
            static_name = "index.html" if path == "/" else path.lstrip("/")
            target = (self.state.static_root / static_name).resolve()
            if not _inside(target, self.state.static_root):
                self._error(HTTPStatus.FORBIDDEN, "unsafe static path")
                return
            self._serve_file(target)
        except FileNotFoundError as exc:
            self._error(HTTPStatus.NOT_FOUND, str(exc))
        except Exception as exc:
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(exc).__name__}: {exc}")

    def do_POST(self) -> None:  # noqa: N802
        path = unquote(urlparse(self.path).path)
        try:
            if path == "/api/sessions":
                self._json(self.state.create_session(), HTTPStatus.CREATED)
                return
            message_match = re.fullmatch(r"/api/sessions/([^/]+)/messages", path)
            if message_match:
                payload = self._read_json_body()
                result = self.state.send_message(message_match.group(1), str(payload.get("message", "")))
                self._json(result)
                return
            self._error(HTTPStatus.NOT_FOUND, "endpoint not found")
        except FileNotFoundError as exc:
            self._error(HTTPStatus.NOT_FOUND, str(exc))
        except (ValueError, json.JSONDecodeError) as exc:
            self._error(HTTPStatus.BAD_REQUEST, str(exc))
        except Exception as exc:
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(exc).__name__}: {exc}")

    def log_message(self, fmt: str, *args: object) -> None:
        print(f"[web] {self.address_string()} - {fmt % args}")


def build_parser() -> argparse.ArgumentParser:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="GPT-style Web UI for the local Agent.")
    parser.add_argument("--project_root", default=str(project_root))
    parser.add_argument("--static_root", default=str(project_root / "web"))
    parser.add_argument("--outdir", default=str(project_root / "outputs" / "B1" / "web_chat"))
    parser.add_argument("--tools_config", default=str(project_root / "configs" / "tools.yaml"))
    parser.add_argument("--memory_config", default=str(project_root / "configs" / "memory.yaml"))
    parser.add_argument("--model_config", default=str(project_root / "configs" / "model_dpo.yaml"))
    parser.add_argument("--system_prompt_path", default=str(project_root / "prompts" / "acceptance_unified_agent.txt"))
    parser.add_argument("--llm_mode", choices=["mock", "prompt_json", "native_tools"], default="prompt_json")
    parser.add_argument("--toolset", default="advanced_tools")
    parser.add_argument("--max_turns", type=int, default=5)
    parser.add_argument("--memory_top_k", type=int, default=4)
    parser.add_argument("--session_memory_window", type=int, default=3)
    parser.add_argument("--save_memory", choices=["none", "conversation", "global"], default="conversation")
    parser.add_argument("--long_term_memory", action="store_true", default=True)
    parser.add_argument("--no_long_term_memory", dest="long_term_memory", action="store_false")
    parser.add_argument("--auto_recall_memory", action="store_true", default=True)
    parser.add_argument("--no_auto_recall_memory", dest="auto_recall_memory", action="store_false")
    parser.add_argument("--timezone", default="Asia/Shanghai")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    state = AgentWebState(args)
    server = ThreadingHTTPServer((args.host, args.port), AgentWebHandler)
    server.state = state  # type: ignore[attr-defined]
    print(f"Agent Web UI: http://{args.host}:{args.port}")
    print(f"History: {state.sessions_root}")
    print(f"Model: {state.model_name}")
    print(f"Adapter: {state.adapter_path or '(none)'}")
    print(f"Cross-session memory: {'enabled' if state.cross_session_memory_enabled else 'disabled'}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Agent Web UI...")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
