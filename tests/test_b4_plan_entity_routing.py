from __future__ import annotations

import json
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

from b3_tool_layer import execute_tool_calls, get_tools_schema
from b4_local_agent_llm import route_entities
from b4_plan_execute import b4_plan, run_plan_execute_task, validate_plan
from common.io_utils import read_yaml
from entity_retrieval_routing import (
    EntityRoutePlan,
    EntityTerm,
    build_retrieval_context,
    heuristic_route_plan,
    inject_retrieval_context,
    normalize_route_plan,
)


class EntityRoutingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.routing_config_path = ROOT / "configs" / "routing.yaml"
        cls.routing_config = read_yaml(cls.routing_config_path)
        cls.tools_schema = get_tools_schema(str(ROOT / "configs" / "tools.yaml"), "advanced_tools")

    def _route(self, user_input: str):
        raw = heuristic_route_plan(user_input, "", self.routing_config)
        return normalize_route_plan(raw, self.routing_config)

    def test_acceptance_routes_self_rag_and_flare(self) -> None:
        self.assertEqual([term.term for term in self._route("Self-RAG 适合做主动检索吗？").terms], ["Self-RAG"])
        self.assertEqual([term.term for term in self._route("FLARE 和普通 RAG 的区别是什么？").terms], ["FLARE"])

    def test_acceptance_routes_piskvork_and_rule(self) -> None:
        terms = [term.term for term in self._route("Piskvork 采用的规则里有没有中国大陆国标五子棋规则？").terms]
        self.assertEqual(terms, ["Piskvork", "中国大陆国标五子棋规则"])

    def test_acceptance_skips_writing_internal_and_common_terms(self) -> None:
        cases = [
            "帮我把这句话润色得更正式：我们需要搜索一下这个问题。",
            "B4 在我们项目里负责什么？",
            "Python 的 dict 怎么遍历？",
        ]
        self.assertTrue(all(not self._route(case).need_retrieval for case in cases))

    def test_context_obeys_character_budget(self) -> None:
        plan = EntityRoutePlan(
            need_retrieval=True,
            reason="test",
            terms=[EntityTerm("Self-RAG", "paper", 1, 1, 0, 0, 1, "Self-RAG")],
            budget={"max_terms": 1, "max_results_per_term": 2, "max_context_chars": 20},
        )
        context = build_retrieval_context(
            plan,
            [{"ok": True, "term": "Self-RAG", "results": [{"title": "paper", "snippet": "x" * 100, "score": 1}]}],
            self.routing_config,
        )
        self.assertEqual(sum(len(item.content) for item in context.snippets), 20)

    def test_failed_retrieval_does_not_inject_empty_context(self) -> None:
        plan = self._route("Self-RAG 是什么？")
        context = build_retrieval_context(
            plan,
            [{"ok": False, "term": "Self-RAG", "results": [], "error_type": "SEARCH_FAILED"}],
            self.routing_config,
        )
        messages = [{"role": "user", "content": "Self-RAG 是什么？"}]
        self.assertEqual(inject_retrieval_context(messages, context), messages)

    def test_b4_route_mode_saves_required_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = route_entities(
                str(ROOT / "configs" / "model.yaml"),
                [{"role": "user", "content": "Self-RAG 是什么？"}],
                self.tools_schema,
                str(self.routing_config_path),
                "mock",
                tmp,
            )
            self.assertTrue(result["route_plan"]["need_retrieval"])
            self.assertTrue((Path(tmp) / "raw_entity_route_output.txt").is_file())
            self.assertTrue((Path(tmp) / "entity_route_plan.json").is_file())

    def test_model_router_failure_falls_back_without_breaking_agent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch(
            "b4_local_agent_llm.generate_ai_message", side_effect=ValueError("invalid router JSON")
        ):
            result = route_entities(
                str(ROOT / "configs" / "model.yaml"),
                [{"role": "user", "content": "Self-RAG 最新方法是什么？"}],
                self.tools_schema,
                str(self.routing_config_path),
                "prompt_json",
                tmp,
            )
            self.assertEqual(result["status"], "success")
            self.assertEqual(result["backend"], "heuristic_fallback")
            self.assertEqual(result["warning"]["type"], "ValueError")
            self.assertTrue((Path(tmp) / "entity_route_warning.json").is_file())


class PlanExecuteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tools_config = ROOT / "configs" / "tools.yaml"
        cls.tools_schema = get_tools_schema(str(cls.tools_config), "advanced_tools")

    def test_planner_creates_structured_file_plan(self) -> None:
        plan = b4_plan([], self.tools_schema, "阅读 docs/agent_intro.txt 并总结三条要点")
        self.assertEqual(plan["steps"][0]["expected_tool"], "file_reader")
        self.assertIsNone(plan["steps"][-1]["expected_tool"])
        validate_plan(plan, self.tools_schema)

    def test_plan_validation_rejects_unknown_tool(self) -> None:
        plan = b4_plan([], self.tools_schema, "简单解释 Agent")
        plan["steps"][0]["expected_tool"] = "missing_tool"
        with self.assertRaisesRegex(ValueError, "unavailable tool"):
            validate_plan(plan, self.tools_schema)

    def test_full_file_task_writes_plan_state_and_finalizer_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = run_plan_execute_task(
                "阅读 docs/agent_intro.txt 并总结三条中文要点",
                [{"role": "user", "content": "阅读 docs/agent_intro.txt 并总结三条中文要点"}],
                self.tools_schema,
                lambda calls: execute_tool_calls(calls, str(self.tools_config), "advanced_tools", tmp),
                tmp,
            )
            self.assertEqual(result["status"], "success")
            self.assertTrue((Path(tmp) / "plan.json").is_file())
            self.assertTrue((Path(tmp) / "plan_state.json").is_file())
            self.assertTrue((Path(tmp) / "ai_message_final.json").is_file())
            self.assertTrue((Path(tmp) / "plan_execute_trace.jsonl").is_file())

    def test_missing_file_triggers_search_replan_and_recovers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = run_plan_execute_task(
                "阅读 docs/intro.txt 并总结三条中文要点",
                [{"role": "user", "content": "阅读 docs/intro.txt 并总结三条中文要点"}],
                self.tools_schema,
                lambda calls: execute_tool_calls(calls, str(self.tools_config), "advanced_tools", tmp),
                tmp,
                max_replans=2,
            )
            self.assertEqual(result["replan_count"], 1)
            self.assertEqual(result["plan"]["revision"], 2)
            self.assertEqual(result["status"], "success")
            tools = [step["expected_tool"] for step in result["plan"]["steps"]]
            self.assertIn("local_file_search", tools)
            self.assertTrue((Path(tmp) / "replan_001" / "failure_event.json").is_file())


if __name__ == "__main__":
    unittest.main()
