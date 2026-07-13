from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

from common.io_utils import append_jsonl, read_json, read_yaml, write_json
from common.logging_utils import now_iso
from common.path_utils import resolve_cli_path, resolve_from_file
from common.schemas import make_ai_message, validate_ai_message, validate_messages


PARSE_ERROR_CONTENT = "模型输出解析失败，无法生成有效工具调用或最终回答。"
_MODEL_CACHE: dict[tuple[str, ...], tuple[Any, Any]] = {}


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
        "network_search",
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


def _extract_arithmetic_expression(text: str) -> str | None:
    candidates = re.findall(r"[(\s]*[0-9][0-9\s()+\-*/%.]*[0-9)]", text)
    candidates = [candidate.strip() for candidate in candidates if any(op in candidate for op in "+-*/%")]
    if not candidates:
        return None
    return max(candidates, key=len)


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


def _mock_generate(messages: list[dict], tools_schema: list[dict] | None = None) -> dict:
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
        expression = _extract_arithmetic_expression(str(current_user))
        if expression and _tool_available(tools_schema, "calculator"):
            return make_ai_message(
                "",
                [
                    {
                        "id": "call_001",
                        "name": "calculator",
                        "args": {"expression": expression},
                    }
                ],
            )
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
    if result.get("skill_name") == "calculator" and isinstance(output, dict):
        return make_ai_message(f"计算结果是 {output.get('result')}。", [])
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
    if trailing and set(trailing) <= {"`", '"'}:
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
        torch_dtype=dtype,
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate one AIMessage with a local or mock LLM.")
    parser.add_argument("--model_config", required=True)
    parser.add_argument("--messages", required=True)
    parser.add_argument("--tools_schema", required=True)
    parser.add_argument("--mode", choices=["mock", "prompt_json", "native_tools"], required=True)
    parser.add_argument("--outdir", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        outdir = resolve_cli_path(args.outdir)
        generate_ai_message(
            str(resolve_cli_path(args.model_config)),
            read_json(resolve_cli_path(args.messages)),
            read_json(resolve_cli_path(args.tools_schema)),
            args.mode,
            str(outdir),
        )
        print(outdir / "ai_message.json")
        return 0
    except Exception as exc:
        print(f"fatal: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
