from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from b1_agent_runtime import detect_premature_answer, detect_tool_failure
from b3_tool_layer import get_tools_schema
from b4_local_agent_llm import generate_with_reflection, inject_reflection_message, safe_json_loads
from agent_web import _reflection_summaries


class ReflectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tools_schema = get_tools_schema(str(ROOT / "configs" / "tools.yaml"), "basic_tools")

    def test_safe_json_loads_accepts_fenced_json(self) -> None:
        self.assertEqual(safe_json_loads('```json\n{"failure_type":"PARSE_ERROR"}\n```')["failure_type"], "PARSE_ERROR")

    def test_detect_tool_schema_failure(self) -> None:
        ai_message = {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "call_001", "name": "missing_tool", "args": {}}],
        }
        result = {
            "skill_name": "missing_tool",
            "status": "error",
            "input": {},
            "output": None,
            "error": {"code": "TOOL_NOT_FOUND", "message": "not available"},
        }
        tool_message = {
            "role": "tool",
            "tool_call_id": "call_001",
            "name": "missing_tool",
            "content": json.dumps(result),
            "status": "error",
        }
        failure = detect_tool_failure(ai_message, [tool_message])
        self.assertTrue(failure["failed"])
        self.assertEqual(failure["failure_type"], "TOOL_SCHEMA_ERROR")

    def test_detect_premature_file_answer(self) -> None:
        failure = detect_premature_answer(
            "Read docs/agent_intro.txt and summarize it.",
            {"role": "assistant", "content": "Invented summary", "tool_calls": []},
            self.tools_schema,
        )
        self.assertEqual(failure["failure_type"], "PREMATURE_ANSWER")

    def test_web_reflection_summary(self) -> None:
        summaries = _reflection_summaries(
            {
                "reflections": [
                    {
                        "failure_event": {"failure_type": "TOOL_EXEC_ERROR", "message": "missing"},
                        "reflection": {
                            "failure_type": "TOOL_EXEC_ERROR",
                            "root_cause": "bad path",
                            "repair_strategy": "search first",
                            "next_action": {
                                "type": "call_tool",
                                "preferred_tool": "local_file_search",
                                "required_args_hint": {"query": "agent_intro"},
                            },
                        },
                        "enforced": True,
                    }
                ]
            }
        )
        self.assertEqual(summaries[0]["next_action"]["preferred_tool"], "local_file_search")
        self.assertTrue(summaries[0]["enforced"])

    def test_injection_is_temporary_and_non_mutating(self) -> None:
        messages = [{"role": "user", "content": "hello"}]
        reflection = {
            "failure_type": "PARSE_ERROR",
            "root_cause": "bad json",
            "repair_strategy": "retry",
            "next_action": {"type": "final_answer", "preferred_tool": None, "required_args_hint": {}, "avoid_repeating": []},
            "constraints": [],
        }
        injected = inject_reflection_message(messages, reflection)
        self.assertEqual(len(messages), 1)
        self.assertEqual(len(injected), 2)
        self.assertEqual(injected[0]["role"], "system")
        self.assertIn("[B4_REFLECTION]", injected[0]["content"])

        with_system = [{"role": "system", "content": "base"}, {"role": "user", "content": "hello"}]
        merged = inject_reflection_message(with_system, reflection)
        self.assertEqual(len(merged), 2)
        self.assertIn("[B4_REFLECTION]", merged[0]["content"])
        self.assertEqual(with_system[0]["content"], "base")

    def test_mock_reflection_repairs_missing_file_with_search(self) -> None:
        ai_message = {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "call_001", "name": "file_reader", "args": {"path": "docs/missing.txt"}}],
        }
        error = {"code": "FILE_NOT_FOUND", "message": "docs/missing.txt not found"}
        tool_message = {
            "role": "tool",
            "tool_call_id": "call_001",
            "name": "file_reader",
            "content": json.dumps({"skill_name": "file_reader", "status": "error", "input": {"path": "docs/missing.txt"}, "output": None, "error": error}),
            "status": "error",
        }
        failure = detect_tool_failure(ai_message, [tool_message])
        result = generate_with_reflection(
            str(ROOT / "configs" / "model.yaml"),
            [
                {"role": "system", "content": "Use tools."},
                {"role": "user", "content": "Read docs/missing.txt"},
                ai_message,
                tool_message,
            ],
            self.tools_schema,
            failure,
            ai_message,
            "mock",
        )
        repaired_call = result["ai_message"]["tool_calls"][0]
        self.assertEqual(repaired_call["name"], "local_file_search")
        self.assertEqual(repaired_call["args"]["query"], "missing")
        self.assertEqual(result["reflection"]["failure_type"], "TOOL_EXEC_ERROR")

        ignored_reflection = {"ai_message": {"role": "assistant", "content": "It is missing.", "tool_calls": []}, "status": "success", "error": None, "usage": None}
        with patch("b4_local_agent_llm.generate_ai_message", return_value=ignored_reflection):
            enforced = generate_with_reflection(
                str(ROOT / "configs" / "model.yaml"),
                [{"role": "user", "content": "Read docs/missing.txt"}, ai_message, tool_message],
                self.tools_schema,
                failure,
                ai_message,
                "mock",
            )
        self.assertTrue(enforced["reflection_enforced"])
        self.assertEqual(enforced["ai_message"]["tool_calls"][0]["name"], "local_file_search")


if __name__ == "__main__":
    unittest.main()
