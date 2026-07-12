# Network Search Setup

`network_search` is registered in `advanced_tools` and supports offline smoke tests, SerpApi real search, optional legacy API providers, Baidu HTML fallback experiments, and a local result cache for repeatable training data.

## Providers

- `mock`: deterministic offline results, no network or API key required.
- `serpapi`: recommended real provider for this server. It has been verified to work and should be used carefully because the remaining quota is limited.
- `duckduckgo`: no-key HTML search; depends on server outbound network access.
- `baidu_html`: no-key Baidu HTML search for low-frequency experiments. On the current server, Baidu may return a security verification page instead of search results.
- `google_cse`: Google Custom Search JSON API for existing customers.
- `serper`: Serper Google Search API.

For post-training data generation, prefer `serpapi` plus cache. Do not use live search repeatedly for the same query.

## Search Budget Policy

The current SerpApi quota is limited. Use these rules when generating data:

1. Keep `AGENT_NETWORK_SEARCH_CACHE=1` enabled.
2. Use stable, deduplicated queries.
3. Prefer `top_k=2` or `top_k=3` for training data.
4. Generate search caches first, then build trajectories from cached results.
5. Never rerun a large batch with `AGENT_NETWORK_SEARCH_CACHE=0` unless you intentionally want to spend quota.

## Environment Variables

Use environment variables instead of writing API keys into project files. When a tool call omits `provider`, `network_search` reads `AGENT_NETWORK_SEARCH_PROVIDER`; if it is unset, the skill falls back to `duckduckgo`.

Recommended project-local environment file:

```bash
cd /data/shixun/zhz/agent
source .agent_search_env
export AGENT_NETWORK_SEARCH_PROVIDER=serpapi
export AGENT_NETWORK_SEARCH_CACHE=1
export AGENT_NETWORK_SEARCH_CACHE_TTL_SECONDS=0
```

`AGENT_NETWORK_SEARCH_CACHE_TTL_SECONDS=0` keeps cached search results without expiry, which is best for reproducible training data.

### SerpApi

```bash
export AGENT_NETWORK_SEARCH_PROVIDER=serpapi
export SERPAPI_API_KEY="your_api_key"
```

### Google Custom Search

```bash
export AGENT_NETWORK_SEARCH_PROVIDER=google_cse
export GOOGLE_CSE_API_KEY="your_api_key"
export GOOGLE_CSE_ID="your_search_engine_id"
```

`GOOGLE_API_KEY` and `GOOGLE_SEARCH_ENGINE_ID` are also accepted aliases.

### Serper

```bash
export AGENT_NETWORK_SEARCH_PROVIDER=serper
export SERPER_API_KEY="your_api_key"
```

### Baidu HTML

```bash
export AGENT_NETWORK_SEARCH_PROVIDER=baidu_html
```

This path has no API key cost, but it parses Baidu's public HTML page and can break if the page changes or anti-crawler behavior is triggered. Use it only for small-scale experiments, then cache successful results.

## Stable Offline Verification

```bash
cd /data/shixun/zhz/agent/code
../.venv-agent/bin/python b2_run_skill.py   --skill network_search   --input ../data/tool_inputs/tool_input_network_search.json   --outdir ../outputs/B2_network_search_verify
```

## Cached SerpApi Verification

Only use a query that has already been cached if you want to avoid spending a new SerpApi call.

```bash
cd /data/shixun/zhz/agent/code
source ../.agent_search_env
export AGENT_NETWORK_SEARCH_PROVIDER=serpapi
../.venv-agent/bin/python b2_run_skill.py   --skill network_search   --input ../data/tool_inputs/tool_input_network_search_serpapi_cached.json   --outdir ../outputs/B2_network_search_serpapi_cached_verify
```

If `cache_hit` is `true`, the run did not spend a search call. If it is `false`, it made a live SerpApi request and then cached the result.

## Agent Chat With Search

Mock and `prompt_json` modes can trigger `network_search` for prompts containing Chinese search terms such as "????", "???", "??", "??", or English terms such as `web search`, `latest`, and `news`. In `prompt_json` mode, obvious search requests are routed to the search tool deterministically before the local model is asked to generate free-form JSON. Set `AGENT_AUTO_ROUTE_SEARCH=0` if you want to disable this router for experiments.

```bash
cd /data/shixun/zhz/agent/code
AGENT_NETWORK_SEARCH_PROVIDER=mock ../.venv-agent/bin/python agent_chat.py   --llm_mode mock   --toolset advanced_tools   --outdir ../outputs/chat_network_mock
```

For real search-backed runs:

```bash
cd /data/shixun/zhz/agent/code
source ../.agent_search_env
export AGENT_NETWORK_SEARCH_PROVIDER=serpapi
../.venv-agent/bin/python agent_chat.py   --llm_mode prompt_json   --toolset advanced_tools   --outdir ../outputs/chat_network_serpapi
```

Real provider calls require a valid API key and outbound HTTPS access from the server.
