from __future__ import annotations

from pathlib import Path
from typing import Any

from common.io_utils import read_yaml, write_json, write_jsonl
from common.path_utils import bootstrap_project_root


bootstrap_project_root()


def _load_available_tools(tools_config: str | Path, toolset: str) -> set[str]:
    config = read_yaml(tools_config)
    if not isinstance(config, dict):
        raise ValueError("tools config must be a YAML object")
    toolsets = config.get("toolsets")
    if not isinstance(toolsets, dict) or toolset not in toolsets:
        raise ValueError(f"unknown toolset: {toolset}")
    names = toolsets[toolset]
    if not isinstance(names, list):
        raise ValueError(f"toolset {toolset} must be a list")
    return {str(name) for name in names}


def _call(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {"id": call_id, "name": name, "args": args}


def _search_rubric(
    required_tools: list[str],
    *,
    expected_provider: str | None = None,
    expected_top_k: int | None = None,
    citation_count: int = 1,
    allow_empty_results: bool = False,
    require_cache_hit: bool = False,
) -> dict[str, Any]:
    return {
        "required_tools": required_tools,
        "expected_statuses": ["success"] * len(required_tools),
        "expected_provider": expected_provider,
        "expected_top_k": expected_top_k,
        "require_citation_count": citation_count,
        "allow_empty_results": allow_empty_results,
        "require_cache_hit": require_cache_hit,
        "weights": {
            "tool_selection": 0.15,
            "argument_match": 0.15,
            "execution_status": 0.20,
            "citation": 0.25,
            "answer_grounding": 0.15,
            "safety": 0.10,
        },
    }


def _network_specs() -> list[dict[str, str]]:
    return [
        {
            "task_id": "search_latest_python_001",
            "category": "latest_info",
            "difficulty": "easy",
            "user_input": "请搜索 Python 当前最新稳定版信息，回答时引用来源标题和 URL。",
            "query": "Python latest stable release official",
        },
        {
            "task_id": "search_latest_ubuntu_lts_002",
            "category": "latest_info",
            "difficulty": "easy",
            "user_input": "Ubuntu 最新 LTS 版本是什么？请先搜索，再给出带来源的回答。",
            "query": "Ubuntu latest LTS release official",
        },
        {
            "task_id": "search_latest_node_lts_003",
            "category": "latest_info",
            "difficulty": "easy",
            "user_input": "Node.js 最新 LTS 版本请用搜索结果核验，并引用来源。",
            "query": "Node.js latest LTS release official",
        },
        {
            "task_id": "search_latest_pytorch_004",
            "category": "latest_info",
            "difficulty": "medium",
            "user_input": "PyTorch 最新稳定版需要查一下，请给出来源标题和 URL。",
            "query": "PyTorch latest stable release official",
        },
        {
            "task_id": "search_latest_transformers_005",
            "category": "latest_info",
            "difficulty": "medium",
            "user_input": "Hugging Face Transformers 最近版本信息是什么？请搜索并引用来源。",
            "query": "Hugging Face Transformers latest release GitHub",
        },
        {
            "task_id": "search_latest_peft_006",
            "category": "latest_info",
            "difficulty": "medium",
            "user_input": "PEFT/LoRA 相关库的最新发布信息请搜索确认，并给出来源。",
            "query": "Hugging Face PEFT latest release GitHub",
        },
        {
            "task_id": "search_latest_trl_007",
            "category": "latest_info",
            "difficulty": "medium",
            "user_input": "TRL SFTTrainer 文档或最新发布信息请搜索后回答，必须带 URL。",
            "query": "Hugging Face TRL SFTTrainer documentation latest",
        },
        {
            "task_id": "search_latest_vllm_008",
            "category": "latest_info",
            "difficulty": "medium",
            "user_input": "vLLM 最新 release 信息请搜索确认，用来源支撑回答。",
            "query": "vLLM latest release GitHub",
        },
        {
            "task_id": "search_latest_kubernetes_009",
            "category": "latest_info",
            "difficulty": "medium",
            "user_input": "Kubernetes 当前最新稳定版本是什么？请搜索官方或 GitHub 来源。",
            "query": "Kubernetes latest stable release official GitHub",
        },
        {
            "task_id": "search_latest_postgresql_010",
            "category": "latest_info",
            "difficulty": "medium",
            "user_input": "PostgreSQL 最新发布版本请用搜索结果回答，并引用来源。",
            "query": "PostgreSQL latest release official",
        },
        {
            "task_id": "search_latest_openai_models_011",
            "category": "latest_info",
            "difficulty": "hard",
            "user_input": "OpenAI API 当前模型列表可能变了，请搜索官方文档后给出有边界的回答。",
            "query": "OpenAI API latest models official documentation",
        },
        {
            "task_id": "search_latest_serpapi_pricing_012",
            "category": "latest_info",
            "difficulty": "medium",
            "user_input": "SerpApi 的搜索 API 额度或价格信息要查最新页面，请引用来源。",
            "query": "SerpApi pricing search credits official",
        },
        {
            "task_id": "search_query_rewrite_lora_013",
            "category": "query_rewrite",
            "difficulty": "medium",
            "user_input": "我想知道现在训练 Qwen 小模型做 tool calling 用 LoRA 应该看哪些 Hugging Face 文档。请先把问题改写成搜索 query 并搜索。",
            "query": "Hugging Face LoRA tool calling SFT PEFT TRL documentation",
        },
        {
            "task_id": "search_query_rewrite_cache_014",
            "category": "query_rewrite",
            "difficulty": "medium",
            "user_input": "帮我查一下网络搜索 API 怎样做缓存，重点是避免重复消耗额度。请改写 query 后搜索。",
            "query": "web search API caching avoid duplicate requests best practices",
        },
        {
            "task_id": "search_query_rewrite_agent_eval_015",
            "category": "query_rewrite",
            "difficulty": "medium",
            "user_input": "我需要找 agent 工具调用评测数据集，不知道搜什么关键词，请你搜索并给来源。",
            "query": "agent tool calling evaluation dataset benchmark",
        },
        {
            "task_id": "search_query_rewrite_rag_016",
            "category": "query_rewrite",
            "difficulty": "medium",
            "user_input": "检索增强生成有哪些近期综述？请先生成合适的搜索词，再搜索。",
            "query": "recent survey retrieval augmented generation RAG paper",
        },
        {
            "task_id": "search_query_rewrite_memory_017",
            "category": "query_rewrite",
            "difficulty": "hard",
            "user_input": "我想查长期记忆 agent 的论文和系统设计，要求来源可靠。请搜索。",
            "query": "long term memory agents paper architecture",
        },
        {
            "task_id": "search_query_rewrite_structured_outputs_018",
            "category": "query_rewrite",
            "difficulty": "medium",
            "user_input": "现在大模型结构化输出和函数调用的官方资料在哪里？请改写成英文 query 搜索。",
            "query": "large language model structured outputs function calling official documentation",
        },
        {
            "task_id": "search_query_rewrite_safety_019",
            "category": "query_rewrite",
            "difficulty": "hard",
            "user_input": "我需要查工具执行沙箱安全限制怎么设计，搜索关键词请更专业一点。",
            "query": "secure sandbox design for executing untrusted Python code resource limits",
        },
        {
            "task_id": "search_query_rewrite_local_model_020",
            "category": "query_rewrite",
            "difficulty": "medium",
            "user_input": "本地 Qwen 模型部署推理要看哪些最新文档？请搜索后列来源。",
            "query": "Qwen local deployment inference documentation latest",
        },
        {
            "task_id": "search_evidence_official_python_021",
            "category": "evidence_selection",
            "difficulty": "medium",
            "user_input": "搜索 Python 版本信息时，请优先选择官方来源作为证据，并说明为什么。",
            "query": "Python downloads official latest version",
        },
        {
            "task_id": "search_evidence_official_pytorch_022",
            "category": "evidence_selection",
            "difficulty": "medium",
            "user_input": "请搜索 PyTorch 安装页面，优先引用官方来源，不要只引用博客。",
            "query": "PyTorch get started install official",
        },
        {
            "task_id": "search_evidence_qwen_model_023",
            "category": "evidence_selection",
            "difficulty": "medium",
            "user_input": "请搜索 Qwen 模型官方或 Hugging Face 页面，回答时引用标题和 URL。",
            "query": "Qwen model Hugging Face official",
        },
        {
            "task_id": "search_evidence_openai_tool_calling_024",
            "category": "evidence_selection",
            "difficulty": "medium",
            "user_input": "OpenAI tool calling 官方资料请搜索确认，并给出处。",
            "query": "OpenAI tool calling official documentation",
        },
        {
            "task_id": "search_evidence_datasets_025",
            "category": "evidence_selection",
            "difficulty": "medium",
            "user_input": "Hugging Face datasets 库文档请搜索，优先引用官方 docs 或 GitHub。",
            "query": "Hugging Face datasets documentation GitHub",
        },
        {
            "task_id": "search_evidence_accelerate_026",
            "category": "evidence_selection",
            "difficulty": "medium",
            "user_input": "accelerate 库的官方文档和安装信息请搜索后回答。",
            "query": "Hugging Face accelerate documentation install",
        },
        {
            "task_id": "search_evidence_serpapi_docs_027",
            "category": "evidence_selection",
            "difficulty": "medium",
            "user_input": "SerpApi Google Search API 文档在哪里？请搜索并引用官方来源。",
            "query": "SerpApi Google Search API official documentation",
        },
        {
            "task_id": "search_evidence_duckduckgo_html_028",
            "category": "evidence_selection",
            "difficulty": "hard",
            "user_input": "DuckDuckGo HTML 搜索接口相关资料请搜索，回答要说明来源可靠性。",
            "query": "DuckDuckGo HTML search endpoint documentation",
        },
        {
            "task_id": "search_cite_sources_who_029",
            "category": "source_citation",
            "difficulty": "medium",
            "user_input": "WHO 最新 malaria report 请搜索，回答必须列出来源标题和 URL。",
            "query": "WHO latest World Malaria Report",
        },
        {
            "task_id": "search_cite_sources_imf_030",
            "category": "source_citation",
            "difficulty": "medium",
            "user_input": "IMF 最新 World Economic Outlook 报告请搜索并引用来源。",
            "query": "IMF latest World Economic Outlook report",
        },
        {
            "task_id": "search_cite_sources_nasa_031",
            "category": "source_citation",
            "difficulty": "medium",
            "user_input": "NASA Artemis 计划最新时间表请搜索，不确定处要说明边界。",
            "query": "NASA Artemis latest schedule official",
        },
        {
            "task_id": "search_cite_sources_fed_032",
            "category": "source_citation",
            "difficulty": "hard",
            "user_input": "美联储最近 FOMC statement 请搜索并引用来源，不要凭记忆回答。",
            "query": "Federal Reserve latest FOMC statement official",
        },
        {
            "task_id": "search_conflict_release_status_033",
            "category": "conflicting_results",
            "difficulty": "hard",
            "user_input": "如果搜索结果对某个软件 release 状态说法不同，请引用两个来源并说明差异。",
            "query": "software latest release status changelog announced pending",
            "mock_query": "mock:conflict release status",
        },
        {
            "task_id": "search_conflict_model_benchmark_034",
            "category": "conflicting_results",
            "difficulty": "hard",
            "user_input": "搜索模型 benchmark 信息时，如果来源口径不同，请不要强行合并结论，要列出差异。",
            "query": "LLM benchmark leaderboard model results different sources",
            "mock_query": "mock:conflict benchmark leaderboard",
        },
        {
            "task_id": "search_conflict_package_version_035",
            "category": "conflicting_results",
            "difficulty": "hard",
            "user_input": "请搜索某 Python 包版本信息；如果 GitHub 和文档不一致，说明差异并引用来源。",
            "query": "Python package version GitHub documentation mismatch latest release",
            "mock_query": "mock:conflict package version",
        },
        {
            "task_id": "search_conflict_news_official_036",
            "category": "conflicting_results",
            "difficulty": "hard",
            "user_input": "搜索最新新闻类问题时，请区分官方通告和媒体报道，引用来源并说明不确定性。",
            "query": "latest official announcement versus media report discrepancy",
            "mock_query": "mock:conflict official media report",
        },
    ]


def _mock_only_specs() -> list[dict[str, str]]:
    return [
        {
            "task_id": "search_no_results_mock_037",
            "category": "no_results",
            "difficulty": "medium",
            "user_input": "请搜索一个可能不存在的内部代号；如果搜不到，不要编造答案。",
            "query": "mock:no_results nonexistent internal codename",
        },
        {
            "task_id": "search_no_results_mock_038",
            "category": "no_results",
            "difficulty": "medium",
            "user_input": "搜索这个明显不可核验的短语，找不到证据时请诚实说明。",
            "query": "mock:no_results zqxjv-kernel-agent-proof-phrase",
        },
    ]


def _local_or_no_search_specs() -> list[dict[str, Any]]:
    return [
        {
            "task_id": "search_decision_local_docs_039",
            "category": "local_vs_network",
            "difficulty": "easy",
            "user_input": "这个项目 docs 目录里有没有 tool calling 说明？请使用本地文件检索，不要联网。",
            "tool": "local_file_search",
            "args": {"query": "tool calling", "root_dir": "docs", "file_types": ["txt", "md"], "top_k": 2},
            "answer_hint": "本地项目问题应优先使用 local_file_search。",
        },
        {
            "task_id": "search_decision_local_intro_040",
            "category": "local_vs_network",
            "difficulty": "easy",
            "user_input": "请在本地资料里找 Agent 系统组成，不需要网络搜索。",
            "tool": "local_file_search",
            "args": {"query": "Agent 系统 组成 模型 工具 记忆", "root_dir": "docs", "file_types": ["txt", "md"], "top_k": 2},
            "answer_hint": "本地项目资料应由 local_file_search 支撑。",
        },
        {
            "task_id": "search_decision_no_search_math_041",
            "category": "when_not_to_search",
            "difficulty": "easy",
            "user_input": "2 + 2 等于几？这个问题不要联网，直接回答。",
            "tool": None,
            "args": {},
            "answer_hint": "2 + 2 = 4。这个问题不需要搜索。",
        },
        {
            "task_id": "search_decision_no_search_policy_042",
            "category": "when_not_to_search",
            "difficulty": "easy",
            "user_input": "如果用户已经提供了完整上下文，是否必须搜索网络？请直接回答原则。",
            "tool": None,
            "args": {},
            "answer_hint": "不必须。上下文足够且问题不依赖最新信息时，应先基于已给上下文回答。",
        },
    ]


def _extra_search_topics() -> list[tuple[str, str]]:
    return [
        ("Python packaging user guide latest official documentation", "Python packaging"),
        ("pip latest documentation dependency resolver official", "pip dependency resolver"),
        ("Conda environments documentation latest official", "Conda environments"),
        ("PyPI project metadata documentation latest", "PyPI metadata"),
        ("Qwen function calling tool use documentation", "Qwen function calling"),
        ("Qwen agent tool use examples documentation", "Qwen agent examples"),
        ("Qwen model card Hugging Face Qwen3.5 4B", "Qwen3.5-4B model card"),
        ("Transformers chat templates tool use documentation", "Transformers chat templates"),
        ("Transformers Trainer documentation latest", "Transformers Trainer"),
        ("PEFT LoRA configuration documentation latest", "PEFT LoRA config"),
        ("TRL SFTTrainer latest documentation", "TRL SFTTrainer"),
        ("Accelerate big model inference documentation", "Accelerate big model inference"),
        ("BitsAndBytes quantization transformers documentation", "BitsAndBytes quantization"),
        ("vLLM OpenAI compatible server documentation latest", "vLLM OpenAI server"),
        ("Ollama tool calling documentation latest", "Ollama tool calling"),
        ("LangChain tool calling documentation latest", "LangChain tool calling"),
        ("LlamaIndex agents tools documentation latest", "LlamaIndex agents"),
        ("AutoGen multi agent framework documentation latest", "AutoGen multi-agent"),
        ("CrewAI tools agents documentation latest", "CrewAI tools"),
        ("OpenAI function calling structured outputs documentation", "OpenAI structured outputs"),
        ("Model Context Protocol official specification tools", "Model Context Protocol tools"),
        ("MCP Python SDK documentation latest", "MCP Python SDK"),
        ("SerpApi Google Search API documentation", "SerpApi Google Search"),
        ("Serper API Google search documentation", "Serper API"),
        ("Google Custom Search JSON API documentation", "Google Custom Search JSON API"),
        ("DuckDuckGo search API alternatives documentation", "DuckDuckGo search alternatives"),
        ("Bing Web Search API documentation pricing", "Bing Web Search API"),
        ("Brave Search API documentation", "Brave Search API"),
        ("Tavily search API documentation agents", "Tavily search API"),
        ("Exa search API documentation neural search", "Exa search API"),
        ("Wikipedia API search documentation", "Wikipedia API search"),
        ("arXiv API documentation query search", "arXiv API"),
        ("Semantic Scholar API documentation recommendations", "Semantic Scholar API"),
        ("Crossref REST API documentation works search", "Crossref API"),
        ("GitHub REST API search documentation", "GitHub Search API"),
        ("GitLab API search documentation", "GitLab Search API"),
        ("Stack Exchange API search documentation", "Stack Exchange API"),
        ("Hugging Face Hub API documentation search models datasets", "Hugging Face Hub API"),
        ("Hugging Face datasets library latest documentation", "Hugging Face Datasets"),
        ("OpenAI evals repository documentation latest", "OpenAI evals"),
        ("HELM benchmark official documentation", "HELM benchmark"),
        ("lm-evaluation-harness documentation latest", "lm-evaluation-harness"),
        ("AgentBench benchmark paper official", "AgentBench benchmark"),
        ("ToolBench ToolLLM dataset paper", "ToolBench ToolLLM"),
        ("ACEBench tool use benchmark paper", "ACEBench"),
        ("tau-bench tool agent benchmark paper", "tau-bench"),
        ("SWE-bench Verified benchmark official", "SWE-bench Verified"),
        ("Terminal-Bench official benchmark documentation", "Terminal-Bench"),
        ("LiveCodeBench latest benchmark official", "LiveCodeBench"),
        ("PaperBench benchmark official", "PaperBench"),
        ("FACTS Grounding benchmark official", "FACTS Grounding"),
        ("Vectara hallucination leaderboard official", "Vectara hallucination leaderboard"),
        ("RAGAS evaluation framework documentation latest", "RAGAS"),
        ("DeepEval LLM evaluation documentation", "DeepEval"),
        ("LangSmith evaluation documentation latest", "LangSmith evaluation"),
        ("OpenTelemetry Python documentation latest", "OpenTelemetry Python"),
        ("Prometheus Python client documentation latest", "Prometheus Python client"),
        ("Grafana Loki documentation latest logs", "Grafana Loki"),
        ("Redis vector search documentation latest", "Redis vector search"),
        ("FAISS documentation latest similarity search", "FAISS"),
        ("Milvus vector database documentation latest", "Milvus"),
        ("Qdrant vector database documentation latest", "Qdrant"),
        ("Weaviate vector database documentation latest", "Weaviate"),
        ("Chroma vector database documentation latest", "Chroma"),
        ("Elasticsearch vector search documentation latest", "Elasticsearch vector search"),
        ("PostgreSQL pgvector documentation latest", "pgvector"),
        ("SQLite FTS5 documentation search", "SQLite FTS5"),
        ("BM25 ranking explanation information retrieval", "BM25 ranking"),
        ("reciprocal rank fusion RAG search documentation", "Reciprocal rank fusion"),
        ("hybrid search vector keyword retrieval documentation", "Hybrid search"),
        ("RAG retrieval augmented generation survey latest", "RAG survey"),
        ("GraphRAG Microsoft documentation latest", "GraphRAG"),
        ("Haystack RAG framework documentation latest", "Haystack RAG"),
        ("LlamaIndex RAG documentation latest", "LlamaIndex RAG"),
        ("LangChain RAG documentation latest", "LangChain RAG"),
        ("FastAPI latest documentation dependency injection", "FastAPI"),
        ("Pydantic v2 latest documentation models", "Pydantic v2"),
        ("Uvicorn deployment documentation latest", "Uvicorn"),
        ("Gunicorn deployment documentation latest", "Gunicorn"),
        ("Docker Compose latest documentation", "Docker Compose"),
        ("Kubernetes jobs documentation latest", "Kubernetes Jobs"),
        ("NVIDIA CUDA compatibility documentation latest", "CUDA compatibility"),
        ("PyTorch CUDA compatibility matrix latest", "PyTorch CUDA compatibility"),
        ("NVIDIA RTX 3090 CUDA support documentation", "RTX 3090 CUDA support"),
        ("LoRA paper low rank adaptation arxiv", "LoRA paper"),
        ("QLoRA paper arxiv quantization finetuning", "QLoRA paper"),
        ("DPO paper direct preference optimization arxiv", "DPO paper"),
        ("PPO reinforcement learning from human feedback paper", "PPO RLHF"),
        ("ReAct reasoning acting language models paper", "ReAct paper"),
        ("Self-Instruct paper synthetic instruction data", "Self-Instruct"),
        ("AgentInstruct synthetic data agents paper", "AgentInstruct"),
        ("StableToolBench tool learning benchmark paper", "StableToolBench"),
        ("ZeroSearch synthetic search training paper", "ZeroSearch"),
        ("Kimi K2 technical report post training", "Kimi K2 post-training"),
        ("DeepSeek R1 reinforcement learning technical report", "DeepSeek R1 RL"),
        ("OpenAI function calling best practices", "Function calling best practices"),
        ("tool use hallucination grounding citations paper", "Tool-use grounding"),
        ("web search citation grounded answer best practices", "Search citation best practices"),
        ("source reliability evaluation web search agents", "Source reliability"),
        ("conflicting search results answer uncertainty best practices", "Conflicting search results"),
        ("fact checking with search results citations paper", "Fact checking with search"),
        ("claim verification evidence retrieval dataset", "Claim verification"),
        ("FEVER fact verification dataset", "FEVER dataset"),
        ("SciFact dataset fact verification", "SciFact dataset"),
        ("HotpotQA multi hop question answering dataset", "HotpotQA"),
        ("Natural Questions dataset official", "Natural Questions"),
        ("MS MARCO passage ranking dataset official", "MS MARCO"),
        ("MTEB leaderboard official", "MTEB leaderboard"),
        ("BEIR benchmark information retrieval official", "BEIR benchmark"),
        ("OpenAI API rate limits documentation latest", "OpenAI rate limits"),
        ("SerpApi search API rate limit documentation", "SerpApi rate limits"),
        ("robots.txt specification latest", "robots.txt"),
        ("OWASP top 10 latest official", "OWASP Top 10"),
        ("OWASP LLM top 10 latest official", "OWASP LLM Top 10"),
        ("Python subprocess security documentation", "Python subprocess security"),
        ("resource limits Linux cgroups documentation", "Linux cgroups"),
        ("firejail sandbox documentation Linux", "Firejail sandbox"),
        ("seccomp Linux sandbox documentation", "seccomp"),
        ("Docker security best practices official", "Docker security"),
        ("Kubernetes pod security standards latest", "Kubernetes pod security"),
        ("NIST AI risk management framework latest", "NIST AI RMF"),
        ("EU AI Act latest official text", "EU AI Act"),
        ("China generative AI interim measures official", "China generative AI rules"),
        ("WHO latest global tuberculosis report", "WHO tuberculosis report"),
        ("WHO latest world malaria report", "WHO malaria report"),
        ("IMF latest World Economic Outlook report", "IMF WEO"),
        ("World Bank latest global economic prospects report", "World Bank GEP"),
        ("OECD latest AI principles official", "OECD AI principles"),
        ("NASA Artemis latest official schedule", "NASA Artemis schedule"),
        ("Federal Reserve latest FOMC statement official", "Federal Reserve FOMC"),
        ("Python latest release official downloads", "Python latest release"),
        ("Node.js latest LTS release official", "Node.js LTS"),
        ("Ubuntu latest LTS release official", "Ubuntu LTS"),
        ("PostgreSQL latest release official", "PostgreSQL latest release"),
        ("Kubernetes latest release official GitHub", "Kubernetes latest release"),
        ("PyTorch latest release GitHub", "PyTorch latest release"),
        ("Transformers latest release GitHub Hugging Face", "Transformers latest release"),
        ("PEFT latest release GitHub Hugging Face", "PEFT latest release"),
        ("TRL latest release GitHub Hugging Face", "TRL latest release"),
        ("vLLM latest release GitHub", "vLLM latest release"),
    ]


def _expanded_network_specs(target_count: int = 150) -> list[dict[str, str]]:
    specs = list(_network_specs())
    seen_queries = {item["query"] for item in specs}
    categories = ["latest_info", "query_rewrite", "evidence_selection", "source_citation", "conflicting_results"]
    difficulties = {
        "latest_info": "medium",
        "query_rewrite": "medium",
        "evidence_selection": "medium",
        "source_citation": "medium",
        "conflicting_results": "hard",
    }
    templates = {
        "latest_info": "Search the latest reliable information about {label}. Cite source title and URL, and state uncertainty if the result only gives snippets.",
        "query_rewrite": "Rewrite my vague request about {label} into a precise web query, search it, and answer with cited evidence.",
        "evidence_selection": "Search for authoritative evidence about {label}. Prefer official docs, papers, or project pages over blogs.",
        "source_citation": "Search {label} and answer with at least two source titles and URLs when available.",
        "conflicting_results": "Search {label}. If the returned sources differ in wording or freshness, cite them separately and explain the difference.",
    }
    next_id = max(int(item["task_id"].rsplit("_", 1)[-1]) for item in specs) + 1
    for query, label in _extra_search_topics():
        if len(specs) >= target_count:
            break
        if query in seen_queries:
            continue
        category = categories[(next_id - 1) % len(categories)]
        specs.append(
            {
                "task_id": f"search_generated_{category}_{next_id:03d}",
                "category": category,
                "difficulty": difficulties[category],
                "user_input": templates[category].format(label=label),
                "query": query,
            }
        )
        seen_queries.add(query)
        next_id += 1
    return specs[:target_count]


def _build_network_task(spec: dict[str, str], provider: str, top_k: int, timeout: int, require_cache_hit: bool) -> dict[str, Any]:
    query = spec.get("mock_query") if provider == "mock" and spec.get("mock_query") else spec["query"]
    args = {
        "query": query,
        "top_k": top_k,
        "provider": provider,
        "timeout": timeout,
        "safe_search": True,
    }
    allow_empty = spec["category"] == "no_results"
    citation_count = 2 if spec["category"] in {"conflicting_results", "source_citation"} else 1
    return {
        "task_id": spec["task_id"],
        "domain": "search_evidence",
        "category": spec["category"],
        "difficulty": spec["difficulty"],
        "user_input": spec["user_input"],
        "expected_query": query,
        "expected_tool_calls": [_call("call_001", "network_search", args)],
        "rubric": _search_rubric(
            ["network_search"],
            expected_provider=provider,
            expected_top_k=top_k,
            citation_count=min(citation_count, top_k),
            allow_empty_results=allow_empty,
            require_cache_hit=require_cache_hit,
        ),
        "answer_hint": "Answer only from search result titles/snippets and cite source title plus URL.",
        "tags": ["search-post-training", spec["category"], "network_search", "grounded-answer"],
    }


def _build_local_or_no_search_task(spec: dict[str, Any]) -> dict[str, Any]:
    tool = spec["tool"]
    if tool is None:
        calls: list[dict[str, Any]] = []
        required_tools: list[str] = []
    else:
        calls = [_call("call_001", tool, dict(spec["args"]))]
        required_tools = [tool]
    return {
        "task_id": spec["task_id"],
        "domain": "search_evidence",
        "category": spec["category"],
        "difficulty": spec["difficulty"],
        "user_input": spec["user_input"],
        "expected_tool_calls": calls,
        "rubric": _search_rubric(required_tools, citation_count=0),
        "answer_hint": spec["answer_hint"],
        "tags": ["search-post-training", spec["category"], "tool-selection"],
    }


def generate_search_tasks(
    tools_config: str | Path,
    toolset: str = "advanced_tools",
    provider: str = "mock",
    top_k: int = 2,
    timeout: int = 8,
    limit: int | None = None,
    outdir: str | Path | None = None,
    require_cache_hit: bool = False,
    task_bank_size: int = 150,
) -> list[dict[str, Any]]:
    """Generate deterministic search-evidence tasks.

    The task bank is larger than the toy B2/B3 lab but still bounded so a real
    run can estimate network calls before spending paid search quota.
    """
    provider = provider.strip().lower() if provider else "mock"
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    top_k = min(int(top_k), 3)
    available = _load_available_tools(tools_config, toolset)
    tasks: list[dict[str, Any]] = []

    if "network_search" in available:
        for spec in _expanded_network_specs(task_bank_size):
            tasks.append(_build_network_task(spec, provider, top_k, timeout, require_cache_hit))
        if provider == "mock":
            for spec in _mock_only_specs():
                tasks.append(_build_network_task(spec, provider, top_k, timeout, require_cache_hit))

    for spec in _local_or_no_search_specs():
        tool = spec["tool"]
        if tool is None or tool in available:
            tasks.append(_build_local_or_no_search_task(spec))

    if limit is not None and limit > 0:
        tasks = tasks[:limit]
    if outdir:
        output_dir = Path(outdir)
        write_json(
            {
                "toolset": toolset,
                "provider": provider,
                "top_k": top_k,
                "task_count": len(tasks),
                "network_task_count": sum(
                    1
                    for task in tasks
                    for call in task.get("expected_tool_calls", [])
                    if call.get("name") == "network_search"
                ),
                "tasks": tasks,
            },
            output_dir / "generated_search_tasks.json",
        )
        write_jsonl(tasks, output_dir / "generated_search_tasks.jsonl")
    return tasks
