from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any

from common.io_utils import append_jsonl, read_json, read_text, read_yaml, write_json, write_text
from common.logging_utils import now_iso
from common.path_utils import resolve_cli_path, resolve_from_file
from common.schemas import make_ai_message, validate_ai_message, validate_messages


PARSE_ERROR_CONTENT = "模型输出解析失败，无法生成有效工具调用或最终回答。"
_MODEL_CACHE: dict[tuple[str, ...], tuple[Any, Any]] = {}
FAILURE_TYPES = {
    "PARSE_ERROR",
    "TOOL_SCHEMA_ERROR",
    "TOOL_EXEC_ERROR",
    "EMPTY_TOOL_RESULT",
    "FINAL_VERIFY_ERROR",
    "LOOP_STUCK",
    "PREMATURE_ANSWER",
}
_REFLECTION_MARKER = "[B4_REFLECTION]"


def safe_json_loads(text: str) -> dict[str, Any]:
    """Parse a JSON object, tolerating a short prefix or a Markdown fence."""
    if not isinstance(text, str):
        raise TypeError("model output must be a string")
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*", "", candidate, flags=re.IGNORECASE)
        candidate = re.sub(r"\s*```$", "", candidate)
    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        start = candidate.find("{")
        if start < 0:
            raise ValueError("Model output is not valid JSON.")
        payload, _ = decoder.raw_decode(candidate[start:])
    if not isinstance(payload, dict):
        raise ValueError("Model output JSON must be an object.")
    return payload


def _load_model_config(model_config: str | Path) -> tuple[Path, dict]:
    path = Path(model_config).resolve()
    config = read_yaml(path)
    if not isinstance(config, dict):
        raise ValueError("model.yaml must contain an object")
    return path, config


def _artifact_paths(artifact_dir: str | Path, stem: str | None) -> tuple[Path, Path, Path]:
    directory = Path(artifact_dir)
    prefix = f"{stem}_" if stem else ""
    return (
        directory / f"{prefix}raw_model_output.json",
        directory / f"{prefix}ai_message.json",
        directory / "llm_run_log.jsonl",
    )


def _extract_tool_result(message: dict) -> dict:
    try:
        result = json.loads(message["content"])
    except (KeyError, json.JSONDecodeError, TypeError) as exc:
        raise ValueError("ToolMessage content is not a SkillResult JSON string") from exc
    if not isinstance(result, dict):
        raise ValueError("ToolMessage content must decode to an object")
    return result


def _three_points(text: str) -> list[str]:
    parts = [part.strip(" \t\r\n。") for part in re.split(r"\n+|(?<=[。！？!?])", text) if part.strip()]
    points = []
    for part in parts:
        if part not in points:
            points.append(part)
        if len(points) == 3:
            break
    while len(points) < 3:
        points.append("工具结果未提供更多可提取内容")
    return points


def _tool_available(tools_schema: list[dict] | None, name: str) -> bool:
    if not tools_schema:
        return False
    for item in tools_schema:
        if isinstance(item, dict) and item.get("function", {}).get("name") == name:
            return True
    return False


def _looks_like_network_search_request(text: str) -> bool:
    lowered = text.casefold()
    markers = [
        "\u7f51\u7edc\u641c\u7d22",  # network search
        "\u8054\u7f51\u641c\u7d22",  # online search
        "\u7f51\u4e0a",              # on the web
        "\u4e92\u8054\u7f51",      # internet
        "\u641c\u7d22\u4e00\u4e0b",
        "\u641c\u4e00\u4e0b",
        "\u67e5\u4e00\u4e0b",
        "\u6700\u65b0",              # latest
        "\u65b0\u95fb",              # news
        "web search",
        "internet search",
        "online",
        "latest",
        "news",
    ]
    return any(marker in lowered for marker in markers)


def _network_search_provider() -> str:
    return os.getenv("AGENT_NETWORK_SEARCH_PROVIDER", "mock").strip() or "mock"


def _make_network_search_ai_message(query: str) -> dict:
    return make_ai_message(
        "",
        [
            {
                "id": "call_001",
                "name": "network_search",
                "args": {
                    "query": query,
                    "top_k": 3,
                    "provider": _network_search_provider(),
                    "timeout": 8,
                    "safe_search": True,
                },
            }
        ],
    )


def _current_user_and_followups(messages: list[dict]) -> tuple[str, list[dict]]:
    last_user_index = -1
    for index, message in enumerate(messages):
        if message.get("role") == "user":
            last_user_index = index
    if last_user_index < 0:
        return "", []
    user_text = str(messages[last_user_index].get("content", ""))
    return user_text, messages[last_user_index + 1 :]


def _repair_temporal_network_queries(messages: list[dict], ai_message: dict) -> list[dict]:
    current_user, _ = _current_user_and_followups(messages)
    explicit_years = re.findall(r"(?<!\d)(20\d{2})(?!\d)", current_user)
    target_year = explicit_years[-1] if explicit_years else None
    relative_markers = ("今年", "当前", "今天", "最新", "this year", "current", "today", "latest")
    if target_year is None and any(marker in current_user.lower() for marker in relative_markers):
        for message in messages:
            if message.get("role") != "system":
                continue
            match = re.search(r"Current date:\s*(20\d{2})-\d{2}-\d{2}", str(message.get("content", "")))
            if match:
                target_year = match.group(1)
                break
    if target_year is None:
        return []

    repairs = []
    for call in ai_message.get("tool_calls", []):
        if call.get("name") != "network_search" or not isinstance(call.get("args"), dict):
            continue
        query = call["args"].get("query")
        if not isinstance(query, str) or not query.strip() or target_year in query:
            continue
        query_years = re.findall(r"(?<!\d)(20\d{2})(?!\d)", query)
        repaired = re.sub(r"(?<!\d)20\d{2}(?!\d)", target_year, query) if query_years else f"{query} {target_year}"
        call["args"]["query"] = repaired
        repairs.append(
            {
                "tool_call_id": call.get("id"),
                "name": "network_search",
                "field": "query",
                "original": query,
                "repaired": repaired,
                "reason": "latest user/runtime year must be preserved",
            }
        )
    return repairs


def _route_network_search_request(messages: list[dict], tools_schema: list[dict] | None) -> dict | None:
    if os.getenv("AGENT_AUTO_ROUTE_SEARCH", "1").strip().lower() in {"0", "false", "no"}:
        return None
    current_user, followups = _current_user_and_followups(messages)
    if not current_user or any(message.get("role") == "tool" for message in followups):
        return None
    if _looks_like_network_search_request(current_user) and _tool_available(tools_schema, "network_search"):
        return _make_network_search_ai_message(current_user)
    return None


def _network_search_followup(messages: list[dict]) -> dict | None:
    if not messages or messages[-1].get("role") != "tool" or messages[-1].get("name") != "network_search":
        return None
    latest = messages[-1]
    try:
        result = _extract_tool_result(latest)
    except ValueError:
        return None
    if result.get("skill_name") != "network_search":
        return None
    if latest.get("status") != "success" or result.get("status") != "success":
        error = result.get("error") or {}
        detail = error.get("message", "unknown tool error") if isinstance(error, dict) else str(error)
        return make_ai_message(f"Tool call failed: {detail}", [])
    output = result.get("output") or {}
    if not isinstance(output, dict):
        return make_ai_message("Search completed, but the result payload was not an object.", [])
    rows = []
    for index, item in enumerate(output.get("results", [])[:3], 1):
        if not isinstance(item, dict):
            continue
        title = item.get("title", "")
        url = item.get("url", "")
        snippet = item.get("snippet", "")
        rows.append(f"{index}. {title}\n   URL: {url}\n   Snippet: {snippet}")
    provider = output.get("provider", "unknown")
    query = output.get("query", "")
    if rows:
        prefix = f"Search results for: {query}\nProvider: {provider}\n" if query else f"Search results (provider={provider}):\n"
        return make_ai_message(prefix + "\n".join(rows), [])
    return make_ai_message(f"No search results returned (provider={provider}).", [])


def _network_search_error_followup(messages: list[dict]) -> dict | None:
    if not messages or messages[-1].get("role") != "tool" or messages[-1].get("name") != "network_search":
        return None
    latest = messages[-1]
    try:
        result = _extract_tool_result(latest)
    except ValueError:
        return None
    if latest.get("status") == "success" and result.get("status") == "success":
        return None
    return _network_search_followup(messages)


def _reflection_from_messages(messages: list[dict]) -> dict[str, Any] | None:
    for message in reversed(messages):
        if message.get("role") != "system":
            continue
        content = str(message.get("content", ""))
        if _REFLECTION_MARKER not in content:
            continue
        try:
            return safe_json_loads(content.split(_REFLECTION_MARKER, 1)[1])
        except Exception:
            return None
    return None


def _tool_definition(tools_schema: list[dict] | None, name: str) -> dict[str, Any] | None:
    for item in tools_schema or []:
        function = item.get("function", {}) if isinstance(item, dict) else {}
        if function.get("name") == name:
            return function
    return None


def _decision_from_reflection(reflection: dict[str, Any], tools_schema: list[dict] | None) -> dict | None:
    next_action = reflection.get("next_action")
    if not isinstance(next_action, dict) or next_action.get("type") != "call_tool":
        return None
    preferred_tool = next_action.get("preferred_tool")
    definition = _tool_definition(tools_schema, preferred_tool) if isinstance(preferred_tool, str) else None
    if definition is None:
        return None
    hints = next_action.get("required_args_hint")
    hints = hints if isinstance(hints, dict) else {}
    parameters = definition.get("parameters", {})
    properties = parameters.get("properties", {}) if isinstance(parameters, dict) else {}
    args = {name: value for name, value in hints.items() if name in properties and value is not None}
    if any(name not in args for name in parameters.get("required", [])):
        return None
    return make_ai_message(
        "",
        [{"id": "call_reflection_001", "name": preferred_tool, "args": args}],
    )


def _mock_generate(messages: list[dict], tools_schema: list[dict] | None = None) -> dict:
    reflection = _reflection_from_messages(messages)
    if reflection is not None:
        repaired = _decision_from_reflection(reflection, tools_schema)
        if repaired is not None:
            return repaired
    last_user_index = 0
    for index, message in enumerate(messages):
        if message.get("role") == "user":
            last_user_index = index
    current_turn_messages = messages[last_user_index + 1 :]
    current_user = messages[last_user_index].get("content", "") if messages else ""
    tool_messages = [message for message in current_turn_messages if message.get("role") == "tool"]
    if not tool_messages:
        routed = _route_network_search_request(messages, tools_schema)
        if routed is not None:
            return routed
        path_match = re.search(r"docs/[A-Za-z0-9_.\-/]+", current_user)
        target_path = path_match.group(0) if path_match else "docs/agent_intro.txt"
        return make_ai_message(
            "",
            [
                {
                    "id": "call_001",
                    "name": "file_reader",
                    "args": {"path": target_path, "max_chars": 2000},
                }
            ],
        )
    latest = tool_messages[-1]
    result = _extract_tool_result(latest)
    if latest.get("status") != "success" or result.get("status") != "success":
        error = result.get("error") or {}
        detail = error.get("message", "unknown tool error") if isinstance(error, dict) else str(error)
        return make_ai_message(f"Tool call failed: {detail}", [])
    output = result.get("output") or {}
    if result.get("skill_name") == "network_search" and isinstance(output, dict):
        rows = []
        for index, item in enumerate(output.get("results", [])[:3], 1):
            if isinstance(item, dict):
                rows.append(
                    f"{index}. {item.get('title', '')}\n"
                    f"   URL: {item.get('url', '')}\n"
                    f"   Snippet: {item.get('snippet', '')}"
                )
        provider = output.get("provider", "unknown")
        if rows:
            return make_ai_message(f"Search results (provider={provider}):\n" + "\n".join(rows), [])
        return make_ai_message(f"No search results returned (provider={provider}).", [])
    content = output.get("content") if isinstance(output, dict) else None
    if not isinstance(content, str) or not content.strip():
        content = json.dumps(output, ensure_ascii=False)
    points = _three_points(content)
    answer = "Three concise points:\n" + "\n".join(f"{index}. {point}" for index, point in enumerate(points, 1))
    return make_ai_message(answer, [])

def _parse_tool_calls_fragment(raw_text: str, original_error: json.JSONDecodeError) -> dict:
    markers = ['"tool_calls":[', '\\"tool_calls\\":[']
    marker_index = -1
    marker = ""
    for item in markers:
        marker_index = raw_text.find(item)
        if marker_index != -1:
            marker = item
            break
    if marker_index == -1:
        raise original_error
    array_start = marker_index + marker.index("[")
    array_end = raw_text.rfind("]")
    if array_end < array_start:
        raise ValueError("model output contains tool_calls marker but no closing array")
    array_text = raw_text[array_start : array_end + 1]
    try:
        tool_calls = json.loads(array_text)
    except json.JSONDecodeError:
        tool_calls = json.loads(array_text.replace('\\"', '"'))
    if not isinstance(tool_calls, list) or not tool_calls:
        raise original_error
    return {"content": "", "tool_calls": tool_calls}


def _parse_json_with_backtick_tail(raw_text: str, original_error: json.JSONDecodeError) -> dict:
    text = raw_text.strip()
    try:
        candidate, end_index = json.JSONDecoder().raw_decode(text)
    except json.JSONDecodeError:
        raise original_error
    trailing = text[end_index:].strip()
    if trailing and set(trailing) <= {"`"}:
        return candidate
    if trailing and re.fullmatch(
        r"(?:`{3}(?:json)?|</?(?:tool_response|tool_call|response)>|\s)*",
        trailing,
        flags=re.IGNORECASE,
    ):
        return candidate
    raise original_error


def _candidate_to_message(candidate: dict) -> tuple[dict, dict]:
    if not isinstance(candidate, dict):
        raise ValueError("model output JSON must be an object")
    expected_keys = {"content", "tool_calls"}
    unknown_keys = set(candidate) - expected_keys
    if unknown_keys:
        raise ValueError(f"model output JSON contains unknown keys: {', '.join(sorted(unknown_keys))}")
    message = {
        "role": "assistant",
        "content": candidate.get("content", ""),
        "tool_calls": candidate.get("tool_calls", []),
    }
    validate_ai_message(message)
    has_content = bool(message["content"].strip())
    has_tool_calls = bool(message["tool_calls"])
    if has_tool_calls and has_content:
        # Some models emit a speculative answer beside a valid tool request.
        # Never trust that pre-tool answer: execute the calls, then require a
        # fresh answer grounded in the resulting ToolMessage.
        message["content"] = ""
        has_content = False
    if not has_content and not has_tool_calls:
        raise ValueError("model output must contain final content or tool calls")
    parsed_candidate = {"content": message["content"], "tool_calls": message["tool_calls"]}
    return parsed_candidate, message


def _parse_model_output(raw_text: str) -> tuple[dict, dict]:
    try:
        candidate = json.loads(raw_text.strip())
    except json.JSONDecodeError as exc:
        try:
            candidate = _parse_json_with_backtick_tail(raw_text, exc)
        except json.JSONDecodeError:
            candidate = _parse_tool_calls_fragment(raw_text, exc)
    return _candidate_to_message(candidate)


def _dtype_value(torch_module: Any, configured: str) -> Any:
    if configured == "auto":
        return "auto"
    mapping = {
        "bfloat16": torch_module.bfloat16,
        "float16": torch_module.float16,
        "float32": torch_module.float32,
    }
    if configured not in mapping:
        raise ValueError(f"unsupported torch_dtype: {configured}")
    return mapping[configured]


def _model_cache_key(
    model_path: Path,
    tokenizer_path: Path,
    lora_adapter_path: Path | None,
    local_only: bool,
    trust_remote_code: bool,
    dtype: Any,
    device_map: Any,
    max_memory: Any,
) -> tuple[str, ...]:
    try:
        device_map_key = json.dumps(device_map, sort_keys=True, separators=(",", ":"))
    except TypeError:
        device_map_key = repr(device_map)
    try:
        max_memory_key = json.dumps(max_memory, sort_keys=True, separators=(",", ":"))
    except TypeError:
        max_memory_key = repr(max_memory)
    return (
        str(model_path),
        str(tokenizer_path),
        str(lora_adapter_path) if lora_adapter_path else "",
        str(local_only),
        str(trust_remote_code),
        str(dtype),
        device_map_key,
        max_memory_key,
    )


def _load_model_bundle(
    auto_model: Any,
    auto_tokenizer: Any,
    model_path: Path,
    tokenizer_path: Path,
    lora_adapter_path: Path | None,
    local_only: bool,
    trust_remote_code: bool,
    dtype: Any,
    device_map: Any,
    max_memory: Any,
) -> tuple[Any, Any]:
    cache_key = _model_cache_key(
        model_path,
        tokenizer_path,
        lora_adapter_path,
        local_only,
        trust_remote_code,
        dtype,
        device_map,
        max_memory,
    )
    cached = _MODEL_CACHE.get(cache_key)
    if cached is not None:
        print("model_cache=hit", file=sys.stderr, flush=True)
        return cached

    print("model_cache=miss", file=sys.stderr, flush=True)
    tokenizer = auto_tokenizer.from_pretrained(
        str(tokenizer_path),
        local_files_only=local_only,
        trust_remote_code=trust_remote_code,
    )
    model = auto_model.from_pretrained(
        str(model_path),
        local_files_only=local_only,
        trust_remote_code=trust_remote_code,
        dtype=dtype,
        device_map=device_map,
        max_memory=max_memory,
    )
    if lora_adapter_path is not None:
        if not lora_adapter_path.exists():
            raise FileNotFoundError(f"LoRA adapter path does not exist: {lora_adapter_path}")
        try:
            from peft import PeftModel
        except ImportError as exc:
            raise RuntimeError("loading lora_adapter_path requires peft") from exc
        model = PeftModel.from_pretrained(model, str(lora_adapter_path), is_trainable=False)
    _MODEL_CACHE[cache_key] = (tokenizer, model)
    return tokenizer, model


def _build_prompt_messages(messages: list[dict], tools_schema: list[dict]) -> list[dict]:
    prompt_messages = deepcopy(messages)
    format_instruction = (
        "IMPORTANT OUTPUT FORMAT:\n"
        "You must return exactly one valid JSON object.\n"
        "Do not output markdown.\n"
        "Do not output explanations.\n"
        "Do not output code fences or backticks.\n"
        'The first output character must be "{" and the last output character must be "}".\n\n'
        "Valid schema A:\n"
        '{"content":"final answer text","tool_calls":[]}\n\n'
        "Valid schema B:\n"
        '{"content":"","tool_calls":[{"id":"call_001","name":"file_reader",'
        '"args":{"path":"docs/agent_intro.txt","max_chars":2000}}]}\n\n'
        "The top-level keys must be exactly:\n"
        "- content: string\n"
        "- tool_calls: array\n\n"
        "Never put tool_calls inside content.\n"
        "If an optional tool argument is unknown, omit that argument instead of writing null.\n"
        'Never output {"content":"tool_calls": ...}.'
    )
    envelope_reminder = (
        "IMPORTANT OUTPUT FORMAT: Output the JSON object now. "
        'Your first output character must be "{" and your last output character must be "}". '
        "Never output a backtick, Markdown, a code block, an explanation, or text outside the JSON. "
        'Use exactly the top-level keys "content" (string) and "tool_calls" (array). '
        "Choose exactly one schema: final content with an empty tool_calls array, or empty content with tool calls. "
        "Omit unknown optional tool arguments instead of writing null. "
        'Never put tool_calls inside content. Never output {"content":"tool_calls": ...}.'
    )
    system_instruction = (
        "\n\nAvailable tools JSON schema:\n"
        + json.dumps(tools_schema, ensure_ascii=False)
        + "\n"
        + format_instruction
    )
    if prompt_messages and prompt_messages[0].get("role") == "system":
        prompt_messages[0]["content"] += system_instruction
    else:
        prompt_messages.insert(0, {"role": "system", "content": system_instruction.strip()})

    for message in reversed(prompt_messages):
        if message.get("role") == "user":
            message["content"] += "\n\n" + envelope_reminder
            break
    if prompt_messages[-1].get("role") == "tool":
        prompt_messages.append(
            {
                "role": "user",
                "content": (
                    envelope_reminder
                    + " The latest ToolMessage already contains a tool result. If it provides the requested "
                    'information, answer with schema A now and set "tool_calls" to exactly []. Do not repeat the '
                    "completed tool call."
                ),
            }
        )
    return prompt_messages


def _prompt_json_generate(
    config_path: Path,
    config: dict,
    messages: list[dict],
    tools_schema: list[dict],
) -> tuple[str, dict[str, int]]:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("prompt_json mode requires requirements-llm.txt") from exc
    model_config = config.get("model", {})
    generation_config = config.get("generation", {})
    model_setting = model_config.get("model_name_or_path")
    tokenizer_setting = model_config.get("tokenizer_name_or_path", model_setting)
    if not isinstance(model_setting, str) or not isinstance(tokenizer_setting, str):
        raise ValueError("model_name_or_path and tokenizer_name_or_path are required")
    model_path = resolve_from_file(model_setting, config_path)
    tokenizer_path = resolve_from_file(tokenizer_setting, config_path)
    lora_adapter_setting = model_config.get("lora_adapter_path")
    lora_adapter_path = (
        resolve_from_file(lora_adapter_setting, config_path)
        if isinstance(lora_adapter_setting, str) and lora_adapter_setting.strip()
        else None
    )
    if not model_path.exists() or not tokenizer_path.exists():
        raise FileNotFoundError(f"local model path does not exist: {model_path}")
    local_only = bool(model_config.get("local_files_only", True))
    trust_remote_code = bool(model_config.get("trust_remote_code", False))
    dtype = _dtype_value(torch, str(model_config.get("torch_dtype", "auto")))
    tokenizer, model = _load_model_bundle(
        AutoModelForCausalLM,
        AutoTokenizer,
        model_path,
        tokenizer_path,
        lora_adapter_path,
        local_only,
        trust_remote_code,
        dtype,
        model_config.get("device_map", "auto"),
        model_config.get("max_memory"),
    )
    prompt_messages = _build_prompt_messages(messages, tools_schema)
    inputs = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
        enable_thinking=False,
    )
    device = next(model.parameters()).device
    inputs = inputs.to(device)
    input_length = inputs["input_ids"].shape[-1]
    options = {
        "max_new_tokens": int(generation_config.get("max_new_tokens", 1024)),
        "do_sample": bool(generation_config.get("do_sample", False)),
    }
    with torch.no_grad():
        generated = model.generate(**inputs, **options)
    new_tokens = generated[0][input_length:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True), {
        "input_tokens": int(input_length),
        "output_tokens": int(new_tokens.shape[-1]),
        "total_tokens": int(input_length + new_tokens.shape[-1]),
    }


def _plain_text_generate(
    config_path: Path,
    config: dict,
    system_prompt: str,
    user_prompt: str,
) -> tuple[str, dict[str, int]]:
    """Run the configured local model without the AIMessage tool envelope."""
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("reflection requires the local model runtime dependencies") from exc
    model_config = config.get("model", {})
    generation_config = config.get("generation", {})
    reflection_config = config.get("reflection", {})
    model_setting = model_config.get("model_name_or_path")
    tokenizer_setting = model_config.get("tokenizer_name_or_path", model_setting)
    if not isinstance(model_setting, str) or not isinstance(tokenizer_setting, str):
        raise ValueError("model_name_or_path and tokenizer_name_or_path are required")
    model_path = resolve_from_file(model_setting, config_path)
    tokenizer_path = resolve_from_file(tokenizer_setting, config_path)
    lora_setting = model_config.get("lora_adapter_path")
    lora_path = resolve_from_file(lora_setting, config_path) if isinstance(lora_setting, str) and lora_setting.strip() else None
    if not model_path.exists() or not tokenizer_path.exists():
        raise FileNotFoundError(f"local model path does not exist: {model_path}")
    tokenizer, model = _load_model_bundle(
        AutoModelForCausalLM,
        AutoTokenizer,
        model_path,
        tokenizer_path,
        lora_path,
        bool(model_config.get("local_files_only", True)),
        bool(model_config.get("trust_remote_code", False)),
        _dtype_value(torch, str(model_config.get("torch_dtype", "auto"))),
        model_config.get("device_map", "auto"),
        model_config.get("max_memory"),
    )
    prompt_messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    inputs = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
        enable_thinking=False,
    )
    inputs = inputs.to(next(model.parameters()).device)
    input_length = inputs["input_ids"].shape[-1]
    options = {
        "max_new_tokens": int(reflection_config.get("max_new_tokens", 512)),
        "do_sample": bool(reflection_config.get("do_sample", False)),
    }
    with torch.no_grad():
        generated = model.generate(**inputs, **options)
    new_tokens = generated[0][input_length:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True), {
        "input_tokens": int(input_length),
        "output_tokens": int(new_tokens.shape[-1]),
        "total_tokens": int(input_length + new_tokens.shape[-1]),
    }


def _native_message(message: dict[str, Any]) -> dict[str, Any]:
    """Convert the project AIMessage shape to the tokenizer's native shape."""
    converted = {"role": message["role"], "content": message.get("content", "")}
    if message.get("role") == "assistant" and message.get("tool_calls"):
        converted["tool_calls"] = [
            {
                "type": "function",
                "function": {
                    "name": call["name"],
                    "arguments": call.get("args", {}),
                },
            }
            for call in message["tool_calls"]
        ]
    if message.get("role") == "tool":
        converted["tool_call_id"] = message.get("tool_call_id", "")
        converted["name"] = message.get("name", "")
    return converted


def _native_parameter_value(raw: str, schema: dict[str, Any]) -> Any:
    value = html.unescape(raw.strip())
    expected = schema.get("type")
    if expected == "integer":
        return int(value)
    if expected == "number":
        return float(value)
    if expected == "boolean":
        lowered = value.casefold()
        if lowered not in {"true", "false"}:
            raise ValueError(f"invalid native boolean value: {value}")
        return lowered == "true"
    if expected in {"array", "object"}:
        return json.loads(value)
    return value


def _parse_native_tools_output(raw_text: str, tools_schema: list[dict]) -> tuple[dict, dict]:
    definitions = {
        item.get("function", {}).get("name"): item.get("function", {})
        for item in tools_schema
        if isinstance(item, dict)
    }
    calls = []
    pattern = re.compile(
        r"<tool_call>\s*<function=([^>\s]+)>\s*(.*?)\s*</function>\s*</tool_call>",
        re.DOTALL,
    )
    for index, match in enumerate(pattern.finditer(raw_text), 1):
        name = html.unescape(match.group(1).strip())
        definition = definitions.get(name)
        if not isinstance(definition, dict):
            raise ValueError(f"native tool output requested an unknown tool: {name}")
        properties = definition.get("parameters", {}).get("properties", {})
        args = {}
        for parameter in re.finditer(
            r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>",
            match.group(2),
            re.DOTALL,
        ):
            parameter_name = html.unescape(parameter.group(1).strip())
            if parameter_name not in properties:
                raise ValueError(f"native tool output used an unknown parameter for {name}: {parameter_name}")
            args[parameter_name] = _native_parameter_value(parameter.group(2), properties[parameter_name])
        calls.append({"id": f"call_{index:03d}", "name": name, "args": args})
    if "<tool_call>" in raw_text and not calls:
        raise ValueError("native tool output contains malformed tool-call markup")
    content = pattern.sub("", raw_text).strip()
    if calls:
        content = ""
    candidate = {"content": content, "tool_calls": calls}
    return candidate, make_ai_message(content, calls)


def _native_tools_generate(
    config_path: Path,
    config: dict,
    messages: list[dict],
    tools_schema: list[dict],
) -> tuple[str, dict[str, int]]:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("native_tools mode requires the model runtime dependencies") from exc
    model_config = config.get("model", {})
    generation_config = config.get("generation", {})
    model_setting = model_config.get("model_name_or_path")
    tokenizer_setting = model_config.get("tokenizer_name_or_path", model_setting)
    if not isinstance(model_setting, str) or not isinstance(tokenizer_setting, str):
        raise ValueError("model_name_or_path and tokenizer_name_or_path are required")
    model_path = resolve_from_file(model_setting, config_path)
    tokenizer_path = resolve_from_file(tokenizer_setting, config_path)
    lora_adapter_setting = model_config.get("lora_adapter_path")
    lora_adapter_path = (
        resolve_from_file(lora_adapter_setting, config_path)
        if isinstance(lora_adapter_setting, str) and lora_adapter_setting.strip()
        else None
    )
    if not model_path.exists() or not tokenizer_path.exists():
        raise FileNotFoundError(f"local model path does not exist: {model_path}")
    local_only = bool(model_config.get("local_files_only", True))
    trust_remote_code = bool(model_config.get("trust_remote_code", False))
    dtype = _dtype_value(torch, str(model_config.get("torch_dtype", "auto")))
    tokenizer, model = _load_model_bundle(
        AutoModelForCausalLM,
        AutoTokenizer,
        model_path,
        tokenizer_path,
        lora_adapter_path,
        local_only,
        trust_remote_code,
        dtype,
        model_config.get("device_map", "auto"),
        model_config.get("max_memory"),
    )
    prompt_messages = [_native_message(message) for message in messages]
    inputs = tokenizer.apply_chat_template(
        prompt_messages,
        tools=tools_schema,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
        enable_thinking=False,
    )
    device = next(model.parameters()).device
    inputs = inputs.to(device)
    input_length = inputs["input_ids"].shape[-1]
    options = {
        "max_new_tokens": int(generation_config.get("max_new_tokens", 1024)),
        "do_sample": bool(generation_config.get("do_sample", False)),
    }
    with torch.no_grad():
        generated = model.generate(**inputs, **options)
    new_tokens = generated[0][input_length:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True), {
        "input_tokens": int(input_length),
        "output_tokens": int(new_tokens.shape[-1]),
        "total_tokens": int(input_length + new_tokens.shape[-1]),
    }


def generate_ai_message(
    model_config: str,
    messages: list[dict],
    tools_schema: list[dict],
    mode: str = "prompt_json",
    artifact_dir: str | None = None,
    artifact_stem: str | None = None,
) -> dict:
    config_path, config = _load_model_config(model_config)
    messages = validate_messages(deepcopy(messages))
    if not isinstance(tools_schema, list):
        raise ValueError("tools_schema must be an array")
    generated_at = now_iso()
    backend = "mock" if mode == "mock" else config.get("model", {}).get("backend", "transformers")
    model_section = config.get("model", {})
    tool_calling_section = config.get("tool_calling", {})
    deterministic_network_routes = bool(tool_calling_section.get("deterministic_network_routes", True))
    route = None
    usage = None
    if mode == "mock":
        ai_message = _mock_generate(messages, tools_schema)
        raw_text = json.dumps({"content": ai_message["content"], "tool_calls": ai_message["tool_calls"]}, ensure_ascii=False)
        parsed_candidate = {"content": ai_message["content"], "tool_calls": ai_message["tool_calls"]}
        status = "success"
        error = None
    elif mode == "prompt_json":
        routed = _route_network_search_request(messages, tools_schema) if deterministic_network_routes else None
        followup = (
            None
            if routed is not None
            else (
                _network_search_followup(messages)
                if deterministic_network_routes
                else _network_search_error_followup(messages)
            )
        )
        deterministic = routed or followup
        if deterministic is not None:
            ai_message = deterministic
            raw_text = json.dumps({"content": ai_message["content"], "tool_calls": ai_message["tool_calls"]}, ensure_ascii=False)
            parsed_candidate = {"content": ai_message["content"], "tool_calls": ai_message["tool_calls"]}
            status = "success"
            error = None
            route = "network_search_request" if routed is not None else "network_search_followup"
        else:
            raw_text, usage = _prompt_json_generate(config_path, config, messages, tools_schema)
            try:
                parsed_candidate, ai_message = _parse_model_output(raw_text)
                status = "success"
                error = None
            except Exception as exc:
                fallback = _network_search_followup(messages)
                if fallback is not None:
                    ai_message = fallback
                    parsed_candidate = {"content": ai_message["content"], "tool_calls": ai_message["tool_calls"]}
                    status = "success"
                    error = None
                    route = "network_search_followup_after_parse_error"
                else:
                    parsed_candidate = None
                    ai_message = make_ai_message(PARSE_ERROR_CONTENT, [])
                    status = "error"
                    error = {"type": type(exc).__name__, "message": str(exc)}
    elif mode == "native_tools":
        raw_text, usage = _native_tools_generate(config_path, config, messages, tools_schema)
        try:
            parsed_candidate, ai_message = _parse_native_tools_output(raw_text, tools_schema)
            status = "success"
            error = None
        except Exception as exc:
            parsed_candidate = None
            ai_message = make_ai_message(PARSE_ERROR_CONTENT, [])
            status = "error"
            error = {"type": type(exc).__name__, "message": str(exc)}
    else:
        raise ValueError("mode must be mock, prompt_json, or native_tools")
    argument_repairs = _repair_temporal_network_queries(messages, ai_message) if status == "success" else []
    if argument_repairs:
        parsed_candidate = {"content": ai_message["content"], "tool_calls": ai_message["tool_calls"]}
    raw_record = {
        "mode": mode,
        "backend": backend,
        "model_name_or_path": model_section.get("model_name_or_path"),
        "lora_adapter_path": model_section.get("lora_adapter_path"),
        "raw_text": raw_text,
        "parsed_candidate": parsed_candidate,
        "status": status,
        "error": error,
        "route": route,
        "argument_repairs": argument_repairs,
        "usage": usage,
        "generated_at": generated_at,
    }
    if artifact_dir:
        raw_path, message_path, log_path = _artifact_paths(artifact_dir, artifact_stem)
        write_json(raw_record, raw_path)
        write_json(ai_message, message_path)
        append_jsonl(
            {
                "timestamp": generated_at,
                "mode": mode,
                "model_name_or_path": model_section.get("model_name_or_path"),
                "lora_adapter_path": model_section.get("lora_adapter_path"),
                "status": status,
                "raw_output_path": str(raw_path),
                "ai_message_path": str(message_path),
                "route": route,
                "error": error,
            },
            log_path,
        )
    return {
        "ai_message": ai_message,
        "status": status,
        "error": error,
        "usage": usage,
    }


def _available_tool_names(tools_schema: list[dict]) -> list[str]:
    return [
        item.get("function", {}).get("name")
        for item in tools_schema
        if isinstance(item, dict) and isinstance(item.get("function", {}).get("name"), str)
    ]


def _latest_user_text(messages: list[dict]) -> str:
    for message in reversed(messages):
        if message.get("role") == "user":
            return str(message.get("content", ""))
    return ""


def _fallback_reflection(
    messages: list[dict],
    tools_schema: list[dict],
    failure_event: dict[str, Any],
    parse_error: str | None = None,
) -> dict[str, Any]:
    failure_type = str(failure_event.get("failure_type", "PARSE_ERROR"))
    evidence = failure_event.get("evidence") if isinstance(failure_event.get("evidence"), dict) else {}
    tool_error = evidence.get("tool_error") if isinstance(evidence.get("tool_error"), dict) else {}
    tool_name = evidence.get("tool_name")
    args = evidence.get("args") if isinstance(evidence.get("args"), dict) else {}
    error_code = str(tool_error.get("code") or tool_error.get("error_type") or "")
    available = _available_tool_names(tools_schema)
    user_text = _latest_user_text(messages)
    next_action: dict[str, Any] = {
        "type": "call_tool",
        "preferred_tool": None,
        "required_args_hint": {},
        "avoid_repeating": ([{"tool_name": tool_name, "args": args}] if isinstance(tool_name, str) else []),
    }
    root_cause = str(failure_event.get("message") or "The previous decision failed.")
    repair_strategy = "Choose a valid next action from the available tool schema and do not repeat the failed action."

    path = args.get("path") if isinstance(args.get("path"), str) else None
    if failure_type == "TOOL_EXEC_ERROR" and (
        error_code in {"FILE_NOT_FOUND", "PATH_NOT_FOUND"} or "not found" in root_cause.casefold()
    ) and "local_file_search" in available:
        query = Path(path).stem if path else user_text
        hints: dict[str, Any] = {"query": query or user_text}
        if path and str(Path(path).parent) not in {"", "."}:
            hints["root_dir"] = str(Path(path).parent).replace("\\", "/")
        hints["top_k"] = 5
        next_action.update({"preferred_tool": "local_file_search", "required_args_hint": hints})
        root_cause = "The selected file path does not exist."
        repair_strategy = "Search for the correct file path before attempting to read it again."
    elif failure_type == "TOOL_SCHEMA_ERROR":
        preferred = tool_name if isinstance(tool_name, str) and tool_name in available else None
        failed_name = str(tool_name or "").casefold()
        if preferred is None:
            aliases = [
                (("read", "reader"), "file_reader"),
                (("search", "find"), "local_file_search"),
                (("calc", "math"), "calculator"),
                (("table", "csv"), "table_analyzer"),
            ]
            preferred = next(
                (candidate for markers, candidate in aliases if candidate in available and any(m in failed_name for m in markers)),
                None,
            )
        hints = dict(args)
        definition = _tool_definition(tools_schema, preferred) if preferred else None
        parameters = definition.get("parameters", {}) if isinstance(definition, dict) else {}
        properties = parameters.get("properties", {}) if isinstance(parameters, dict) else {}
        hints = {name: value for name, value in hints.items() if name in properties and value is not None}
        path_match = re.search(r"(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+", user_text)
        for required in parameters.get("required", []):
            if required in hints:
                continue
            if required == "path" and path_match:
                hints[required] = path_match.group(0)
            elif required in {"query", "expression"} and user_text:
                hints[required] = user_text
        next_action.update({"preferred_tool": preferred, "required_args_hint": hints})
        root_cause = "The previous tool call did not satisfy the declared schema."
        repair_strategy = "Rebuild the tool arguments from the declared required fields and their JSON types."
    elif failure_type == "PREMATURE_ANSWER":
        path_match = re.search(r"(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+", user_text)
        lowered = user_text.casefold()
        if path_match and "file_reader" in available:
            next_action.update(
                {"preferred_tool": "file_reader", "required_args_hint": {"path": path_match.group(0), "max_chars": 4000}}
            )
        elif any(marker in lowered for marker in ("search", "find", "搜索", "查找")) and "local_file_search" in available:
            next_action.update({"preferred_tool": "local_file_search", "required_args_hint": {"query": user_text, "top_k": 5}})
        elif any(marker in lowered for marker in ("calculate", "计算")) and "calculator" in available:
            next_action.update({"preferred_tool": "calculator", "required_args_hint": {"expression": user_text}})
        root_cause = "The model answered before using an available tool required by the request."
        repair_strategy = "Use the required tool first and answer only from its result."
    elif failure_type == "PARSE_ERROR":
        next_action["type"] = "call_tool" if available else "final_answer"
        root_cause = "The previous model output was not a valid standard AIMessage JSON object."
        repair_strategy = "Regenerate one valid AIMessage JSON object with no surrounding prose."

    reflection = {
        "failure_type": failure_type,
        "root_cause": root_cause,
        "repair_strategy": repair_strategy,
        "next_action": next_action,
        "constraints": [
            "Do not invent tool results.",
            "Use only tools listed in tools_schema.",
            "Do not repeat the exact failed tool call.",
        ],
    }
    if parse_error:
        reflection["reflection_parse_error"] = parse_error
    return reflection


def _normalize_reflection(reflection: dict[str, Any], failure_event: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(reflection)
    normalized["failure_type"] = str(failure_event.get("failure_type", normalized.get("failure_type", "PARSE_ERROR")))
    for field in ("root_cause", "repair_strategy"):
        if not isinstance(normalized.get(field), str) or not normalized[field].strip():
            raise ValueError(f"reflection.{field} must be a non-empty string")
    next_action = normalized.get("next_action")
    if not isinstance(next_action, dict) or next_action.get("type") not in {"call_tool", "final_answer", "ask_user", "stop"}:
        raise ValueError("reflection.next_action has an invalid type")
    next_action.setdefault("preferred_tool", None)
    next_action.setdefault("required_args_hint", {})
    next_action.setdefault("avoid_repeating", [])
    if not isinstance(next_action["required_args_hint"], dict) or not isinstance(next_action["avoid_repeating"], list):
        raise ValueError("reflection.next_action fields have invalid types")
    constraints = normalized.setdefault("constraints", [])
    if not isinstance(constraints, list) or not all(isinstance(item, str) for item in constraints):
        raise ValueError("reflection.constraints must be an array of strings")
    return normalized


def build_reflection_prompt(
    messages: list[dict],
    tools_schema: list[dict],
    last_ai_message: dict[str, Any] | None,
    failure_event: dict[str, Any],
) -> str:
    payload = {
        "messages": messages,
        "tools_schema": tools_schema,
        "last_ai_message": last_ai_message,
        "failure_event": failure_event,
    }
    return "Analyze this failure and output the reflection JSON now:\n" + json.dumps(payload, ensure_ascii=False, indent=2)


def inject_reflection_message(messages: list[dict], reflection: dict[str, Any]) -> list[dict]:
    content = (
        "Previous attempt failed. Use this short reflection to improve the next decision.\n"
        "Follow the reflection, do not repeat the failed action, and do not invent tool results.\n"
        "If calling a tool, use only tools_schema. Output a standard AIMessage JSON.\n\n"
        f"{_REFLECTION_MARKER}\n"
        + json.dumps(reflection, ensure_ascii=False, indent=2)
    )
    reflected_messages = deepcopy(messages)
    if reflected_messages and reflected_messages[0].get("role") == "system":
        reflected_messages[0]["content"] = str(reflected_messages[0].get("content", "")) + "\n\n" + content
    else:
        reflected_messages.insert(0, {"role": "system", "content": content})
    return reflected_messages


def reflect_on_failure(
    model_config: str,
    messages: list[dict],
    tools_schema: list[dict],
    last_ai_message: dict[str, Any] | None,
    failure_event: dict[str, Any],
    mode: str = "prompt_json",
    artifact_dir: str | None = None,
    artifact_stem: str | None = None,
) -> dict[str, Any]:
    if not isinstance(failure_event, dict) or not failure_event.get("failed"):
        raise ValueError("failure_event must describe a failed attempt")
    if not isinstance(tools_schema, list):
        raise ValueError("tools_schema must be an array")
    config_path, config = _load_model_config(model_config)
    prompt_path = Path(__file__).resolve().parent.parent / "prompts" / "reflection_prompt.txt"
    system_prompt = read_text(prompt_path) if prompt_path.is_file() else (
        "You are the reflection module of a local tool-using agent. Output short valid JSON only."
    )
    prompt = build_reflection_prompt(messages, tools_schema, last_ai_message, failure_event)
    usage = None
    if mode == "mock":
        reflection = _fallback_reflection(messages, tools_schema, failure_event)
        raw_output = json.dumps(reflection, ensure_ascii=False)
    else:
        raw_output, usage = _plain_text_generate(config_path, config, system_prompt, prompt)
        try:
            reflection = _normalize_reflection(safe_json_loads(raw_output), failure_event)
        except Exception as exc:
            reflection = _fallback_reflection(messages, tools_schema, failure_event, str(exc))
    reflection = _normalize_reflection(reflection, failure_event)
    if artifact_dir:
        directory = Path(artifact_dir)
        prefix = f"{artifact_stem}_" if artifact_stem else ""
        write_text(raw_output, directory / f"{prefix}raw_reflection_output.txt")
        write_json(reflection, directory / f"{prefix}reflection.json")
    return {"reflection": reflection, "raw_output": raw_output, "usage": usage}


def generate_with_reflection(
    model_config: str,
    messages: list[dict],
    tools_schema: list[dict],
    failure_event: dict[str, Any],
    last_ai_message: dict[str, Any] | None = None,
    mode: str = "prompt_json",
    artifact_dir: str | None = None,
    artifact_stem: str | None = None,
) -> dict[str, Any]:
    reflected = reflect_on_failure(
        model_config,
        messages,
        tools_schema,
        last_ai_message,
        failure_event,
        mode,
        artifact_dir,
        artifact_stem,
    )
    reflected_messages = inject_reflection_message(messages, reflected["reflection"])
    result = generate_ai_message(
        model_config,
        reflected_messages,
        tools_schema,
        mode,
        artifact_dir,
        artifact_stem,
    )
    enforced = False
    if not result["ai_message"].get("tool_calls"):
        constrained_decision = _decision_from_reflection(reflected["reflection"], tools_schema)
        if constrained_decision is not None:
            result["ai_message"] = constrained_decision
            result["status"] = "success"
            result["error"] = None
            enforced = True
            if artifact_dir:
                _, message_path, _ = _artifact_paths(artifact_dir, artifact_stem)
                write_json(constrained_decision, message_path)
    result["reflection"] = reflected["reflection"]
    result["reflection_usage"] = reflected["usage"]
    result["reflection_enforced"] = enforced
    return result


def route_entities(
    model_config: str,
    messages: list[dict],
    tools_schema: list[dict],
    routing_config: str,
    mode: str = "mock",
    artifact_dir: str | None = None,
) -> dict[str, Any]:
    """Run the B4 entity pre-check without answering or executing a search tool."""
    from entity_retrieval_routing import (
        build_router_prompt,
        heuristic_route_plan,
        normalize_route_plan,
        should_skip_by_static_rules,
    )

    config = read_yaml(routing_config)
    if not isinstance(config, dict):
        raise ValueError("routing.yaml must contain an object")
    user_input = _latest_user_text(messages)
    memory_context = "\n".join(
        str(message.get("content", ""))
        for message in messages
        if message.get("role") == "system" and "<memory" in str(message.get("content", ""))
    )
    skip_reason = should_skip_by_static_rules(user_input, config)
    if skip_reason or mode == "mock":
        raw_plan = heuristic_route_plan(user_input, memory_context, config)
        raw_output = json.dumps(raw_plan, ensure_ascii=False, indent=2)
        backend = "heuristic"
        fallback_error = None
    else:
        router_prompt_path = Path(__file__).resolve().parents[1] / "prompts" / "entity_retrieval_router.txt"
        router_prompt = build_router_prompt(
            read_text(router_prompt_path),
            user_input,
            memory_context,
            tools_schema,
            config,
        )
        try:
            generated = generate_ai_message(
                model_config,
                [
                    {"role": "system", "content": router_prompt},
                    {"role": "user", "content": "Return the route plan JSON inside AIMessage.content."},
                ],
                [],
                mode,
            )
            if generated.get("status") != "success":
                raise ValueError(str(generated.get("error") or "entity router generation failed"))
            model_raw_output = str(generated["ai_message"].get("content", ""))
            raw_plan = safe_json_loads(model_raw_output)
            raw_output = model_raw_output
            backend = mode
            fallback_error = None
        except Exception as exc:
            raw_plan = heuristic_route_plan(user_input, memory_context, config)
            raw_output = json.dumps(raw_plan, ensure_ascii=False, indent=2)
            backend = "heuristic_fallback"
            fallback_error = {"type": type(exc).__name__, "message": str(exc), "requested_backend": mode}
    route_plan = normalize_route_plan(raw_plan, config)
    if artifact_dir:
        output_dir = Path(artifact_dir)
        write_text(raw_output.rstrip() + "\n", output_dir / "raw_entity_route_output.txt")
        write_json(asdict(route_plan), output_dir / "entity_route_plan.json")
        if fallback_error:
            write_json(fallback_error, output_dir / "entity_route_warning.json")
    return {
        "status": "success",
        "route_plan": asdict(route_plan),
        "raw_output": raw_output,
        "backend": backend,
        "warning": fallback_error,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a B4 decision, entity route, or Plan-and-Execute phase.")
    parser.add_argument("--model_config", required=True)
    parser.add_argument("--messages", required=True)
    parser.add_argument("--tools_schema", required=True)
    parser.add_argument(
        "--mode",
        choices=["mock", "prompt_json", "native_tools", "route_entities", "plan", "execute_step", "replan", "finalize"],
        required=True,
    )
    parser.add_argument("--llm_mode", choices=["mock", "prompt_json", "native_tools"], default="mock")
    parser.add_argument("--routing_config")
    parser.add_argument("--goal")
    parser.add_argument("--plan")
    parser.add_argument("--plan_state")
    parser.add_argument("--current_step")
    parser.add_argument("--failure_event")
    parser.add_argument("--max_plan_steps", type=int, default=5)
    parser.add_argument("--outdir", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        outdir = resolve_cli_path(args.outdir)
        model_config = str(resolve_cli_path(args.model_config))
        messages = read_json(resolve_cli_path(args.messages))
        tools_schema = read_json(resolve_cli_path(args.tools_schema))
        if args.mode in {"mock", "prompt_json", "native_tools"}:
            generate_ai_message(model_config, messages, tools_schema, args.mode, str(outdir))
            output_path = outdir / "ai_message.json"
        elif args.mode == "route_entities":
            if not args.routing_config:
                raise ValueError("--routing_config is required for route_entities")
            route_entities(
                model_config,
                messages,
                tools_schema,
                str(resolve_cli_path(args.routing_config)),
                args.llm_mode,
                str(outdir),
            )
            output_path = outdir / "entity_route_plan.json"
        else:
            from b4_plan_execute import (
                b4_execute_step,
                b4_finalize,
                b4_plan,
                b4_replan,
                init_plan_state,
                select_next_step,
            )

            goal = args.goal or _latest_user_text(messages)
            if args.mode == "plan":
                plan = b4_plan(messages, tools_schema, goal, model_config, args.llm_mode, args.max_plan_steps)
                write_json(plan, outdir / "plan.json")
                write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", outdir / "raw_plan_output.txt")
                output_path = outdir / "plan.json"
            else:
                if not args.plan:
                    raise ValueError(f"--plan is required for {args.mode}")
                plan = read_json(resolve_cli_path(args.plan))
                plan_state = (
                    read_json(resolve_cli_path(args.plan_state))
                    if args.plan_state
                    else init_plan_state(plan)
                )
                if args.mode == "execute_step":
                    current_step = (
                        read_json(resolve_cli_path(args.current_step))
                        if args.current_step
                        else select_next_step(plan, plan_state)
                    )
                    if not isinstance(current_step, dict):
                        raise ValueError("no executable current step was found")
                    ai_message = b4_execute_step(
                        goal, current_step, plan_state, messages, tools_schema, model_config, args.llm_mode
                    )
                    write_json(ai_message, outdir / "ai_message.json")
                    output_path = outdir / "ai_message.json"
                elif args.mode == "replan":
                    if not args.current_step or not args.failure_event:
                        raise ValueError("--current_step and --failure_event are required for replan")
                    failed_step = read_json(resolve_cli_path(args.current_step))
                    failure_event = read_json(resolve_cli_path(args.failure_event))
                    new_plan = b4_replan(
                        plan,
                        failed_step,
                        failure_event,
                        tools_schema,
                        model_config,
                        args.llm_mode,
                        args.max_plan_steps,
                    )
                    write_json(new_plan, outdir / "new_plan.json")
                    output_path = outdir / "new_plan.json"
                else:
                    ai_message = b4_finalize(goal, plan, plan_state, messages, model_config, args.llm_mode)
                    write_json(ai_message, outdir / "ai_message_final.json")
                    write_text(ai_message["content"].rstrip() + "\n", outdir / "final_answer.md")
                    output_path = outdir / "ai_message_final.json"
        print(output_path)
        return 0
    except Exception as exc:
        print(f"fatal: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
