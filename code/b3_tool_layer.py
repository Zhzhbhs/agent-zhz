from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import json
import re
import sys
import time
from pathlib import Path
from time import perf_counter
from typing import Any

from common.io_utils import append_jsonl, read_json, read_yaml, write_json
from common.logging_utils import now_iso
from common.path_utils import bootstrap_project_root, resolve_cli_path, resolve_from_file
from common.schemas import make_skill_result, make_tool_message, normalize_tool_call


bootstrap_project_root()


JSON_TYPES = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "object": dict,
    "array": list,
}


class ToolLayerError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _is_json_type(value: Any, expected_name: str) -> bool:
    if expected_name in {"integer", "number"} and isinstance(value, bool):
        return False
    return isinstance(value, JSON_TYPES[expected_name])


def _validate_schema_value(value: Any, schema: dict[str, Any], path: str) -> None:
    if not isinstance(schema, dict):
        raise ToolLayerError("SCHEMA_INVALID", f"{path} schema must be an object")
    if "anyOf" in schema:
        errors = []
        for candidate in schema["anyOf"]:
            try:
                _validate_schema_value(value, candidate, path)
                break
            except ToolLayerError as exc:
                errors.append(str(exc))
        else:
            raise ToolLayerError("SCHEMA_VALIDATION_FAILED", f"{path} did not match any allowed schema: {errors}")
        return
    if "oneOf" in schema:
        matches = 0
        for candidate in schema["oneOf"]:
            try:
                _validate_schema_value(value, candidate, path)
                matches += 1
            except ToolLayerError:
                pass
        if matches != 1:
            raise ToolLayerError("SCHEMA_VALIDATION_FAILED", f"{path} must match exactly one allowed schema")
        return
    expected_name = schema.get("type")
    if expected_name is not None:
        if expected_name not in JSON_TYPES:
            raise ToolLayerError("SCHEMA_INVALID", f"{path} has unsupported schema type: {expected_name}")
        if not _is_json_type(value, expected_name):
            raise ToolLayerError("SCHEMA_VALIDATION_FAILED", f"{path} must be {expected_name}")
    if "enum" in schema and value not in schema["enum"]:
        raise ToolLayerError("SCHEMA_VALIDATION_FAILED", f"{path} must be one of {schema['enum']}")
    if "const" in schema and value != schema["const"]:
        raise ToolLayerError("SCHEMA_VALIDATION_FAILED", f"{path} must equal {schema['const']!r}")
    if expected_name == "string":
        if "minLength" in schema and len(value) < int(schema["minLength"]):
            raise ToolLayerError("SCHEMA_VALIDATION_FAILED", f"{path} is shorter than minLength")
        if "maxLength" in schema and len(value) > int(schema["maxLength"]):
            raise ToolLayerError("SCHEMA_VALIDATION_FAILED", f"{path} is longer than maxLength")
        if "pattern" in schema and re.search(str(schema["pattern"]), value) is None:
            raise ToolLayerError("SCHEMA_VALIDATION_FAILED", f"{path} does not match required pattern")
    if expected_name in {"integer", "number"}:
        if "minimum" in schema and value < schema["minimum"]:
            raise ToolLayerError("SCHEMA_VALIDATION_FAILED", f"{path} is below minimum")
        if "maximum" in schema and value > schema["maximum"]:
            raise ToolLayerError("SCHEMA_VALIDATION_FAILED", f"{path} is above maximum")
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            raise ToolLayerError("SCHEMA_VALIDATION_FAILED", f"{path} must exceed exclusiveMinimum")
        if "exclusiveMaximum" in schema and value >= schema["exclusiveMaximum"]:
            raise ToolLayerError("SCHEMA_VALIDATION_FAILED", f"{path} must be below exclusiveMaximum")
    if expected_name == "array":
        if "minItems" in schema and len(value) < int(schema["minItems"]):
            raise ToolLayerError("SCHEMA_VALIDATION_FAILED", f"{path} has too few items")
        if "maxItems" in schema and len(value) > int(schema["maxItems"]):
            raise ToolLayerError("SCHEMA_VALIDATION_FAILED", f"{path} has too many items")
        if schema.get("uniqueItems"):
            serialized = [json.dumps(item, ensure_ascii=False, sort_keys=True) for item in value]
            if len(serialized) != len(set(serialized)):
                raise ToolLayerError("SCHEMA_VALIDATION_FAILED", f"{path} items must be unique")
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for index, item in enumerate(value):
                _validate_schema_value(item, item_schema, f"{path}[{index}]")
    if expected_name == "object":
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        missing = [name for name in required if name not in value]
        if missing:
            raise ToolLayerError("SCHEMA_VALIDATION_FAILED", f"{path} missing required fields: {', '.join(missing)}")
        if schema.get("additionalProperties") is False:
            unknown = sorted(set(value) - set(properties))
            if unknown:
                raise ToolLayerError("SCHEMA_VALIDATION_FAILED", f"{path} has unknown fields: {', '.join(unknown)}")
        for name, item in value.items():
            if name in properties:
                _validate_schema_value(item, properties[name], f"{path}.{name}")


def _load_tools_config(tools_config: str | Path) -> tuple[Path, dict]:
    config_path = Path(tools_config).resolve()
    config = read_yaml(config_path)
    if not isinstance(config, dict):
        raise ValueError("tools.yaml must contain an object")
    if not isinstance(config.get("tools"), dict) or not isinstance(config.get("toolsets"), dict):
        raise ValueError("tools.yaml must define tools and toolsets")
    return config_path, config


def _resolve_toolset(config: dict, toolset: str | None) -> tuple[str, list[str]]:
    selected = toolset or config.get("default_toolset")
    if not isinstance(selected, str) or selected not in config["toolsets"]:
        raise ValueError(f"toolset does not exist: {selected}")
    names = config["toolsets"][selected]
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise ValueError(f"toolset {selected} must be a list of tool names")
    return selected, names


def _parameter_schema(tool: dict) -> dict:
    raw_parameters = tool.get("parameters", {})
    if not isinstance(raw_parameters, dict):
        raise ValueError("tool parameters must be an object")
    properties = {}
    for name, definition in raw_parameters.items():
        if not isinstance(definition, dict) or definition.get("type") not in JSON_TYPES:
            raise ValueError(f"invalid parameter schema for {name}")
        properties[name] = dict(definition)
    required = tool.get("required", [])
    if not isinstance(required, list) or not all(name in properties for name in required):
        raise ValueError("required parameters must reference declared properties")
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


def get_tools_schema(
    tools_config: str,
    toolset: str,
    outdir: str | None = None,
) -> list[dict]:
    _, config = _load_tools_config(tools_config)
    selected, tool_names = _resolve_toolset(config, toolset)
    schema = []
    for name in tool_names:
        tool = config["tools"].get(name)
        if not isinstance(tool, dict):
            raise ValueError(f"toolset references missing tool: {name}")
        for field in ("module", "function", "description", "returns"):
            if field not in tool:
                raise ValueError(f"tool {name} missing {field}")
        returns = tool["returns"]
        if not isinstance(returns, dict):
            raise ValueError(f"tool {name} returns must be an object")
        schema.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": tool["description"],
                    "parameters": _parameter_schema(tool),
                    "x-returns": {"type": "object", "properties": returns},
                },
            }
        )
    if outdir:
        output_dir = Path(outdir)
        write_json(schema, output_dir / "tools_schema.json")
        write_json(
            {"status": "success", "toolset": selected, "tool_count": len(schema), "tools": tool_names},
            output_dir / "tool_schema_report.json",
        )
    return schema


def _drop_null_optional_args(args: dict, definition: dict) -> dict:
    """Treat null for declared optional parameters as if the model omitted them."""
    raw_parameters = definition.get("parameters", {})
    required = set(definition.get("required", []))
    return {
        name: value
        for name, value in args.items()
        if not (value is None and name in raw_parameters and name not in required)
    }


def _validate_args(args: dict, definition: dict) -> None:
    parameter_schema = _parameter_schema(definition)
    _validate_schema_value(args, parameter_schema, "args")


def _structured_error(exc: Exception) -> dict:
    error = {"type": type(exc).__name__, "message": str(exc)}
    explicit_code = getattr(exc, "code", None)
    if isinstance(explicit_code, str):
        error["code"] = explicit_code
        return error
    try:
        from b2_run_skill import map_exception_to_code

        code, message = map_exception_to_code(exc)
        error["code"] = code
        if not error["message"]:
            error["message"] = message
    except Exception:
        pass
    return error


def _error_result(name: str, args: dict, exc: Exception, latency_ms: float = 0.0) -> dict:
    return make_skill_result(
        name,
        "error",
        args,
        None,
        _structured_error(exc),
        latency_ms,
    )


def _call_fingerprint(call: dict, definition: dict, toolset: str) -> str:
    payload = {
        "toolset": toolset,
        "name": call.get("name"),
        "args": call.get("args", {}),
        "module": definition.get("module"),
        "function": definition.get("function"),
        "version": definition.get("version", 1),
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _read_idempotency_journal(path: Path | None) -> dict[str, Any]:
    if path is None or not path.is_file():
        return {}
    payload = read_json(path)
    return payload if isinstance(payload, dict) else {}


def _retry_policy(definition: dict) -> dict[str, Any]:
    raw = definition.get("retry") if isinstance(definition.get("retry"), dict) else {}
    max_attempts = max(1, min(int(raw.get("max_attempts", 1)), 5))
    backoff_ms = max(0, min(int(raw.get("backoff_ms", 0)), 5000))
    retryable = raw.get("retryable_error_codes", ["TIMEOUT", "NETWORK_ERROR", "EXECUTION_ERROR"])
    if not isinstance(retryable, list):
        retryable = []
    return {"max_attempts": max_attempts, "backoff_ms": backoff_ms, "retryable_error_codes": set(retryable)}


def execute_tool_calls(
    tool_calls: list[dict],
    tools_config: str,
    toolset: str | None = None,
    outdir: str | None = None,
) -> list[dict]:
    config_path, config = _load_tools_config(tools_config)
    selected, allowed_tools = _resolve_toolset(config, toolset)
    if not isinstance(tool_calls, list):
        raise ValueError("tool_calls must be a list")
    data_root_setting = config.get("settings", {}).get("data_root", "../data")
    resolved_data_root = resolve_from_file(data_root_setting, config_path)
    tool_messages = []
    log_records = []
    output_dir = Path(outdir) if outdir else None
    journal_path = output_dir / "b3_idempotency.json" if output_dir else None
    idempotency_journal = _read_idempotency_journal(journal_path)
    for index, raw_call in enumerate(tool_calls):
        start = perf_counter()
        attempt_count = 0
        idempotency_hit = False
        fingerprint = None
        tool_version = None
        try:
            call = normalize_tool_call(raw_call, index)
        except Exception as exc:
            call = {"id": f"call_{index + 1:03d}", "name": "unknown", "args": {}}
            result = _error_result(
                call["name"],
                call["args"],
                ToolLayerError("TOOL_CALL_INVALID", str(exc)),
            )
        else:
            name = call["name"]
            args = call["args"]
            if name not in allowed_tools or name not in config["tools"]:
                result = _error_result(
                    name,
                    args,
                    ToolLayerError("TOOL_NOT_FOUND", f"tool is not available in {selected}: {name}"),
                )
            else:
                definition = config["tools"][name]
                tool_version = definition.get("version", 1)
                try:
                    args = _drop_null_optional_args(args, definition)
                    call["args"] = args
                    _validate_args(args, definition)
                    fingerprint = _call_fingerprint(call, definition, selected)
                    cached = idempotency_journal.get(fingerprint)
                    if isinstance(cached, dict) and isinstance(cached.get("skill_result"), dict):
                        result = dict(cached["skill_result"])
                        result["original_latency_ms"] = result.get("latency_ms")
                        result["latency_ms"] = 0.0
                        result["idempotency_hit"] = True
                        attempt_count = 0
                        idempotency_hit = True
                    else:
                        module = importlib.import_module(definition["module"])
                        function = getattr(module, definition["function"])
                        kwargs = dict(args)
                        signature = inspect.signature(function)
                        if "data_root" in signature.parameters:
                            kwargs["data_root"] = str(resolved_data_root)
                        if "output_dir" in signature.parameters:
                            kwargs["output_dir"] = str(output_dir) if output_dir else None
                        retry = _retry_policy(definition)
                        while True:
                            attempt_count += 1
                            try:
                                output = function(**kwargs)
                                latency_ms = round((perf_counter() - start) * 1000, 3)
                                result = make_skill_result(name, "success", args, output, None, latency_ms)
                                break
                            except Exception as exc:
                                latency_ms = round((perf_counter() - start) * 1000, 3)
                                result = _error_result(name, args, exc, latency_ms)
                                error_code = (result.get("error") or {}).get("code")
                                if attempt_count >= retry["max_attempts"] or error_code not in retry["retryable_error_codes"]:
                                    break
                                delay = retry["backoff_ms"] * (2 ** (attempt_count - 1)) / 1000.0
                                if delay > 0:
                                    time.sleep(delay)
                except (ImportError, AttributeError) as exc:
                    latency_ms = round((perf_counter() - start) * 1000, 3)
                    result = _error_result(
                        name,
                        args,
                        ToolLayerError("TOOL_LOAD_FAILED", f"cannot load configured tool {name}: {exc}"),
                        latency_ms,
                    )
                except Exception as exc:
                    latency_ms = round((perf_counter() - start) * 1000, 3)
                    result = _error_result(name, args, exc, latency_ms)
        result["attempt_count"] = attempt_count
        content = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
        message = make_tool_message(call["id"], call["name"], content, result["status"])
        message["idempotency_hit"] = idempotency_hit
        tool_messages.append(message)
        if fingerprint and not idempotency_hit and result["status"] == "success":
            idempotency_journal[fingerprint] = {
                "tool_call_id": call["id"],
                "name": call["name"],
                "args": call["args"],
                "tool_version": tool_version,
                "skill_result": result,
                "completed_at": now_iso(),
            }
            if journal_path:
                write_json(idempotency_journal, journal_path)
        log_records.append(
            {
                "timestamp": now_iso(),
                "toolset": selected,
                "tool_call_id": call["id"],
                "name": call["name"],
                "status": result["status"],
                "args": call["args"],
                "skill_result": result,
                "latency_ms": result["latency_ms"],
                "attempt_count": attempt_count,
                "idempotency_hit": idempotency_hit,
                "fingerprint": fingerprint,
                "tool_version": tool_version,
            }
        )
    if outdir:
        write_json(tool_messages, output_dir / "tool_messages.json")
        for record in log_records:
            append_jsonl(record, output_dir / "tool_call_log.jsonl")
    return tool_messages


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate tool schema or execute tool calls.")
    parser.add_argument("--tools_config", required=True)
    parser.add_argument("--toolset", default=None)
    parser.add_argument("--tool_calls")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--export_schema", action="store_true")
    action.add_argument("--execute", action="store_true")
    parser.add_argument("--outdir", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config_path = resolve_cli_path(args.tools_config)
        outdir = resolve_cli_path(args.outdir)
        if args.export_schema:
            if not args.toolset:
                _, config = _load_tools_config(config_path)
                args.toolset = config.get("default_toolset")
            get_tools_schema(str(config_path), args.toolset, str(outdir))
            print(outdir / "tools_schema.json")
        else:
            if not args.tool_calls:
                raise ValueError("--tool_calls is required with --execute")
            payload = read_json(resolve_cli_path(args.tool_calls))
            tool_calls = payload.get("tool_calls") if isinstance(payload, dict) else payload
            execute_tool_calls(tool_calls, str(config_path), args.toolset, str(outdir))
            print(outdir / "tool_messages.json")
        return 0
    except Exception as exc:
        print(f"fatal: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
