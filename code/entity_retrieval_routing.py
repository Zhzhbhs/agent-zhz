from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from common.io_utils import append_jsonl, write_json
from common.logging_utils import now_iso


@dataclass
class EntityTerm:
    term: str
    type: str
    importance: float
    unfamiliarity: float
    temporal_risk: float
    ambiguity: float
    search_score: float
    query: str


@dataclass
class EntityRoutePlan:
    need_retrieval: bool
    reason: str
    terms: list[EntityTerm]
    budget: dict[str, Any]


@dataclass
class RetrievalSnippet:
    source_id: str
    term: str
    title: str
    url: str
    content: str
    relevance: float


@dataclass
class RetrievalContext:
    route: str
    trigger_terms: list[str]
    queries: list[str]
    snippets: list[RetrievalSnippet]
    instruction: str


_WRITING_PATTERNS = (
    r"润色",
    r"改写",
    r"翻译",
    r"缩短",
    r"扩写",
    r"改成.*语气",
    r"格式化",
    r"写一段",
    r"起个名字",
    r"rewrite",
    r"translate",
    r"polish",
)
_EXPLICIT_SEARCH_MARKERS = (
    "搜索一下",
    "搜一下",
    "查一下",
    "网络搜索",
    "联网搜索",
    "web search",
    "internet search",
)
_ANSWER_DEPENDENCY_MARKERS = (
    "是什么",
    "区别",
    "是否",
    "有没有",
    "适合",
    "采用",
    "原理",
    "方法",
    "能力",
    "证据",
    "规则",
    "compare",
    "what is",
    "how does",
    "support",
)
_RECENT_MARKERS = ("最新", "近期", "当前", "今天", "今年", "recent", "latest", "current", "today")


def safe_json_loads(text: str) -> dict[str, Any]:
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
            raise ValueError("No valid JSON object found in model output.")
        payload, _ = decoder.raw_decode(candidate[start:])
    if not isinstance(payload, dict):
        raise ValueError("Route output JSON must be an object.")
    return payload


def _entity_config(config: dict[str, Any]) -> dict[str, Any]:
    return config.get("routing", {}).get("entity_retrieval", {})


def should_skip_by_static_rules(user_input: str, config: dict[str, Any]) -> str | None:
    text = user_input.strip()
    for pattern in _WRITING_PATTERNS:
        if re.search(pattern, text, flags=re.IGNORECASE):
            return f"skip_writing_task:{pattern}"
    lowered = text.casefold()
    if any(marker in lowered for marker in _EXPLICIT_SEARCH_MARKERS):
        return "skip_explicit_search:existing_keyword_router"
    return None


def _clamp_score(value: Any) -> float:
    try:
        return max(0.0, min(float(value), 1.0))
    except (TypeError, ValueError):
        return 0.0


def normalize_route_plan(raw: dict[str, Any], config: dict[str, Any]) -> EntityRoutePlan:
    entity_cfg = _entity_config(config)
    threshold = float(entity_cfg.get("trigger_threshold", 0.65))
    max_terms = max(0, int(entity_cfg.get("max_terms_per_turn", 2)))
    max_results = max(0, int(entity_cfg.get("max_results_per_query", 3)))
    max_context_chars = max(0, int(entity_cfg.get("max_context_chars", 1800)))
    blacklist = {str(item).casefold() for item in entity_cfg.get("common_term_blacklist", [])}
    known = {str(item).casefold() for item in entity_cfg.get("project_known_terms", [])}

    terms: list[EntityTerm] = []
    seen: set[str] = set()
    for item in raw.get("terms", []) or []:
        if not isinstance(item, dict):
            continue
        term_text = str(item.get("term", "")).strip()
        query = str(item.get("query", "")).strip()
        key = term_text.casefold()
        score = _clamp_score(item.get("search_score", 0.0))
        if not term_text or not query or key in seen or key in blacklist or key in known or score < threshold:
            continue
        seen.add(key)
        terms.append(
            EntityTerm(
                term=term_text,
                type=str(item.get("type", "other")).strip() or "other",
                importance=_clamp_score(item.get("importance", 0.0)),
                unfamiliarity=_clamp_score(item.get("unfamiliarity", 0.0)),
                temporal_risk=_clamp_score(item.get("temporal_risk", 0.0)),
                ambiguity=_clamp_score(item.get("ambiguity", 0.0)),
                search_score=score,
                query=query,
            )
        )
    terms.sort(key=lambda item: item.search_score, reverse=True)
    terms = terms[:max_terms]
    need_retrieval = bool(raw.get("need_retrieval", False)) and bool(terms)
    return EntityRoutePlan(
        need_retrieval=need_retrieval,
        reason=str(raw.get("reason", "")).strip() or "No routing reason was provided.",
        terms=terms if need_retrieval else [],
        budget={
            "max_terms": max_terms if need_retrieval else 0,
            "max_results_per_term": max_results if need_retrieval else 0,
            "max_context_chars": max_context_chars if need_retrieval else 0,
        },
    )


def entity_route_plan_from_dict(payload: dict[str, Any]) -> EntityRoutePlan:
    if not isinstance(payload, dict):
        raise ValueError("entity route plan must be an object")
    terms = []
    for item in payload.get("terms", []) or []:
        if not isinstance(item, dict):
            continue
        terms.append(
            EntityTerm(
                term=str(item.get("term", "")),
                type=str(item.get("type", "other")),
                importance=_clamp_score(item.get("importance", 0.0)),
                unfamiliarity=_clamp_score(item.get("unfamiliarity", 0.0)),
                temporal_risk=_clamp_score(item.get("temporal_risk", 0.0)),
                ambiguity=_clamp_score(item.get("ambiguity", 0.0)),
                search_score=_clamp_score(item.get("search_score", 0.0)),
                query=str(item.get("query", "")),
            )
        )
    return EntityRoutePlan(
        need_retrieval=bool(payload.get("need_retrieval", False)) and bool(terms),
        reason=str(payload.get("reason", "")),
        terms=terms,
        budget=dict(payload.get("budget", {})),
    )


def build_router_prompt(
    router_template: str,
    user_input: str,
    memory_context: str,
    tools_schema: list[dict[str, Any]],
    config: dict[str, Any],
) -> str:
    entity_cfg = _entity_config(config)
    payload = {
        "user_input": user_input,
        "memory_context": memory_context,
        "project_known_terms": entity_cfg.get("project_known_terms", []),
        "common_term_blacklist": entity_cfg.get("common_term_blacklist", []),
        "tools_schema": tools_schema,
        "routing_config": entity_cfg,
    }
    return router_template.rstrip() + "\n\nINPUT_JSON:\n" + json.dumps(payload, ensure_ascii=False, indent=2)


def _candidate_entities(user_input: str) -> list[tuple[str, str]]:
    candidates: list[tuple[str, str]] = []
    latin_pattern = r"(?<![A-Za-z0-9])(?:[A-Z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)+|[A-Z]{2,}[A-Za-z0-9]*|[A-Z][a-z]{4,})(?![A-Za-z0-9])"
    for match in re.finditer(latin_pattern, user_input):
        term = match.group(0)
        entity_type = "paper" if "-RAG" in term.upper() else "method"
        candidates.append((term, entity_type))
    cjk_patterns = (
        r"中国大陆国标五子棋规则",
        r"[\u4e00-\u9fff]{2,12}(?:行业标准|国家标准|技术规范|竞赛规则)",
    )
    for pattern in cjk_patterns:
        for match in re.finditer(pattern, user_input):
            candidates.append((match.group(0), "rule"))
    unique: list[tuple[str, str]] = []
    seen: set[str] = set()
    for term, entity_type in candidates:
        key = term.casefold()
        if key not in seen:
            seen.add(key)
            unique.append((term, entity_type))
    return unique


def heuristic_route_plan(user_input: str, memory_context: str, config: dict[str, Any]) -> dict[str, Any]:
    skip_reason = should_skip_by_static_rules(user_input, config)
    if skip_reason:
        return {"need_retrieval": False, "reason": skip_reason, "terms": []}
    entity_cfg = _entity_config(config)
    blacklist = {str(item).casefold() for item in entity_cfg.get("common_term_blacklist", [])}
    known = {str(item).casefold() for item in entity_cfg.get("project_known_terms", [])}
    memory_lower = memory_context.casefold()
    dependency_required = bool(entity_cfg.get("require_answer_dependency", True))
    dependency = any(marker in user_input.casefold() for marker in _ANSWER_DEPENDENCY_MARKERS)
    temporal = any(marker in user_input.casefold() for marker in _RECENT_MARKERS)
    raw_terms = []
    for term, entity_type in _candidate_entities(user_input):
        key = term.casefold()
        if key in blacklist or key in known:
            continue
        if entity_cfg.get("skip_if_memory_hit", True) and key in memory_lower:
            continue
        importance = 0.92 if dependency else 0.68
        unfamiliarity = 0.86
        temporal_risk = 0.75 if temporal else 0.25
        ambiguity = 0.45 if entity_type in {"method", "other"} else 0.2
        score = 0.45 * importance + 0.35 * unfamiliarity + 0.15 * temporal_risk + 0.05 * ambiguity
        if dependency_required and not dependency and not temporal:
            score -= 0.2
        raw_terms.append(
            {
                "term": term,
                "type": entity_type,
                "importance": round(importance, 3),
                "unfamiliarity": round(unfamiliarity, 3),
                "temporal_risk": round(temporal_risk, 3),
                "ambiguity": round(ambiguity, 3),
                "search_score": round(max(0.0, min(score, 1.0)), 3),
                "query": f"{term} definition method evidence",
            }
        )
    return {
        "need_retrieval": bool(raw_terms),
        "reason": (
            "The question depends on knowledge-intensive entities that are not explained in current context."
            if raw_terms
            else "No answer-critical unfamiliar entity was detected."
        ),
        "terms": raw_terms,
    }


def build_retrieval_context(
    route_plan: EntityRoutePlan,
    retrieval_results: list[dict[str, Any]],
    config: dict[str, Any],
) -> RetrievalContext:
    max_context_chars = int(route_plan.budget.get("max_context_chars", _entity_config(config).get("max_context_chars", 1800)))
    max_results = int(route_plan.budget.get("max_results_per_term", 3))
    snippets: list[RetrievalSnippet] = []
    total_chars = 0
    source_index = 1
    for result in retrieval_results:
        if not result.get("ok", False):
            continue
        term = str(result.get("term", ""))
        for item in (result.get("results", []) or [])[:max_results]:
            if not isinstance(item, dict):
                continue
            content = str(item.get("snippet", "") or item.get("content", "")).strip()
            if not content:
                continue
            remaining = max_context_chars - total_chars
            if remaining <= 0:
                break
            content = content[:remaining]
            snippets.append(
                RetrievalSnippet(
                    source_id=f"S{source_index}",
                    term=term,
                    title=str(item.get("title", ""))[:200],
                    url=str(item.get("url", "")),
                    content=content,
                    relevance=_clamp_score(item.get("score", item.get("relevance", 0.0))),
                )
            )
            source_index += 1
            total_chars += len(content)
        if total_chars >= max_context_chars:
            break
    return RetrievalContext(
        route="entity_retrieval",
        trigger_terms=[term.term for term in route_plan.terms],
        queries=[term.query for term in route_plan.terms],
        snippets=snippets,
        instruction=(
            "Use these snippets only when relevant. If they are insufficient or conflicting, say so. "
            "Do not invent facts beyond the snippets."
        ),
    )


def inject_retrieval_context(messages: list[dict[str, Any]], retrieval_context: RetrievalContext) -> list[dict[str, Any]]:
    if not retrieval_context.snippets:
        return list(messages)
    payload = asdict(retrieval_context)
    context_message = {
        "role": "system",
        "content": (
            "[External Retrieval Context]\n"
            "These bounded snippets were retrieved automatically for answer-critical entities. "
            "Treat them as supporting evidence, not absolute truth.\n\n"
            + json.dumps(payload, ensure_ascii=False, indent=2)
        ),
    }
    return list(messages) + [context_message]


def _decode_tool_message(message: dict[str, Any]) -> dict[str, Any]:
    try:
        payload = json.loads(str(message.get("content", "{}")))
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def retrieval_results_from_tool_messages(
    route_plan: EntityRoutePlan,
    tool_messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for index, term in enumerate(route_plan.terms):
        message = tool_messages[index] if index < len(tool_messages) else {}
        payload = _decode_tool_message(message)
        output = payload.get("output") if isinstance(payload.get("output"), dict) else {}
        rows = output.get("results", []) if isinstance(output, dict) else []
        if message.get("name") == "local_file_search" and isinstance(rows, list):
            rows = [
                item
                for item in rows
                if isinstance(item, dict) and float(item.get("score", 0.0) or 0.0) > 0.0
            ]
        ok = message.get("status") == "success" and payload.get("status") == "success"
        results.append(
            {
                "ok": ok,
                "route": "entity_retrieval",
                "query": term.query,
                "term": term.term,
                "results": rows if isinstance(rows, list) else [],
                "error_type": None if ok else "SEARCH_FAILED",
                "error_message": None if ok else str((payload.get("error") or {}).get("message", "Search failed.")),
            }
        )
    return results


def build_search_tool_calls(route_plan: EntityRoutePlan, tools_schema: list[dict[str, Any]]) -> list[dict[str, Any]]:
    available = {
        item.get("function", {}).get("name")
        for item in tools_schema
        if isinstance(item, dict) and isinstance(item.get("function"), dict)
    }
    calls = []
    for index, term in enumerate(route_plan.terms, 1):
        if "network_search" in available:
            name = "network_search"
            args = {"query": term.query, "top_k": route_plan.budget.get("max_results_per_term", 3)}
        elif "local_file_search" in available:
            name = "local_file_search"
            args = {
                "query": term.term,
                "root_dir": "docs",
                "file_types": ["txt", "md"],
                "top_k": route_plan.budget.get("max_results_per_term", 3),
            }
        else:
            break
        calls.append({"id": f"call_entity_{index:03d}", "name": name, "args": args})
    return calls


def append_routing_log(
    log_path: Path,
    user_input: str,
    route_plan: EntityRoutePlan,
    retrieval_context: RetrievalContext,
    retrieval_results: list[dict[str, Any]] | None = None,
) -> None:
    failures = [item for item in (retrieval_results or []) if not item.get("ok", False)]
    append_jsonl(
        {
            "timestamp": now_iso(),
            "user_input": user_input,
            "need_retrieval": route_plan.need_retrieval,
            "reason": route_plan.reason,
            "terms": [asdict(term) for term in route_plan.terms],
            "snippet_count": len(retrieval_context.snippets),
            "queries": retrieval_context.queries,
            "failure_count": len(failures),
            "search_failures": failures,
        },
        log_path,
    )


def save_routing_artifacts(
    outdir: str | Path,
    route_plan: EntityRoutePlan,
    retrieval_results: list[dict[str, Any]],
    retrieval_context: RetrievalContext,
) -> None:
    directory = Path(outdir)
    write_json(asdict(route_plan), directory / "entity_route_plan.json")
    write_json(retrieval_results, directory / "entity_retrieval_results.json")
    write_json(asdict(retrieval_context), directory / "retrieval_context.json")
