from __future__ import annotations

import hashlib
import html
import json
import os
import re
import time
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, quote_plus, urlencode, unquote, urlparse
from urllib.request import Request, urlopen


_MAX_QUERY_CHARS = 300
_MAX_TOP_K = 10
_MAX_TIMEOUT_SECONDS = 15
_CACHE_SCHEMA_VERSION = 1
_DEFAULT_CACHE_TTL_SECONDS = 7 * 24 * 60 * 60
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_CACHE_DIR = _PROJECT_ROOT / "outputs" / "network_search_cache"
_USER_AGENT = "Mozilla/5.0 (compatible; LocalAgentNetworkSearch/1.0; +https://example.local/agent)"


class NetworkSearchError(RuntimeError):
    """Raised when the remote search provider cannot be reached or parsed."""


class _DuckDuckGoHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[dict[str, str]] = []
        self._active_link: dict[str, Any] | None = None
        self._active_snippet: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = {name: value or "" for name, value in attrs}
        classes = set(attributes.get("class", "").split())
        href = attributes.get("href", "")
        if tag == "a" and "result__a" in classes and href:
            self._active_link = {"href": href, "text": []}
        elif tag in {"a", "div"} and "result__snippet" in classes:
            self._active_snippet = []

    def handle_data(self, data: str) -> None:
        if self._active_link is not None:
            self._active_link["text"].append(data)
        if self._active_snippet is not None:
            self._active_snippet.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._active_link is not None:
            title = _normalize_space("".join(self._active_link["text"]))
            href = _clean_duckduckgo_href(str(self._active_link["href"]))
            if title and href:
                self.results.append({"title": title, "url": href, "snippet": ""})
            self._active_link = None
        elif tag in {"a", "div"} and self._active_snippet is not None:
            snippet = _normalize_space("".join(self._active_snippet))
            if snippet and self.results and not self.results[-1].get("snippet"):
                self.results[-1]["snippet"] = snippet
            self._active_snippet = None


class _BaiduHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[dict[str, str]] = []
        self._inside_title = False
        self._active_link: dict[str, Any] | None = None
        self._active_snippet: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = {name: value or "" for name, value in attrs}
        classes = set(attributes.get("class", "").split())
        if tag == "h3" and ({"t", "c-title"} & classes):
            self._inside_title = True
        href = attributes.get("href", "")
        if self._inside_title and tag == "a" and href:
            self._active_link = {"href": href, "text": []}
        if tag in {"div", "span"} and ({"c-abstract", "content-right_8Zs40", "result-summary"} & classes):
            self._active_snippet = []

    def handle_data(self, data: str) -> None:
        if self._active_link is not None:
            self._active_link["text"].append(data)
        if self._active_snippet is not None:
            self._active_snippet.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._active_link is not None:
            title = _normalize_space("".join(self._active_link["text"]))
            href = _clean_baidu_href(str(self._active_link["href"]))
            if title and href:
                self.results.append({"title": title, "url": href, "snippet": ""})
            self._active_link = None
        if tag == "h3":
            self._inside_title = False
        if tag in {"div", "span"} and self._active_snippet is not None:
            snippet = _normalize_space("".join(self._active_snippet))
            if snippet and self.results and not self.results[-1].get("snippet"):
                self.results[-1]["snippet"] = snippet
            self._active_snippet = None


def _normalize_space(text: str) -> str:
    return " ".join(html.unescape(text).split())


def _clean_duckduckgo_href(href: str) -> str:
    parsed = urlparse(href)
    if parsed.query:
        query = parse_qs(parsed.query)
        if "uddg" in query and query["uddg"]:
            return unquote(query["uddg"][0])
    if href.startswith("//"):
        return "https:" + href
    return href


def _clean_baidu_href(href: str) -> str:
    href = html.unescape(href).strip()
    if href.startswith("//"):
        return "https:" + href
    return href


def _dedupe_results(results: list[dict[str, str]], top_k: int) -> list[dict[str, str]]:
    deduped: list[dict[str, str]] = []
    seen = set()
    for item in results:
        url = item.get("url", "")
        title = item.get("title", "")
        if not url or not title or url in seen:
            continue
        seen.add(url)
        deduped.append({
            "title": title[:300],
            "url": url[:1000],
            "snippet": item.get("snippet", "")[:600],
        })
        if len(deduped) >= top_k:
            break
    return deduped


def _required_env(names: list[str], label: str) -> str:
    for name in names:
        value = os.getenv(name)
        if value:
            return value
    joined = " or ".join(names)
    raise NetworkSearchError(f"missing {label}; set environment variable {joined}")


def _env_flag(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


def _cache_enabled(provider: str) -> bool:
    if provider == "mock":
        return _env_flag("AGENT_NETWORK_SEARCH_CACHE_MOCK", False)
    return _env_flag("AGENT_NETWORK_SEARCH_CACHE", True)


def _cache_ttl_seconds() -> int:
    raw = os.getenv("AGENT_NETWORK_SEARCH_CACHE_TTL_SECONDS", str(_DEFAULT_CACHE_TTL_SECONDS))
    try:
        return max(0, int(raw))
    except ValueError:
        return _DEFAULT_CACHE_TTL_SECONDS


def _cache_dir() -> Path:
    raw = os.getenv("AGENT_NETWORK_SEARCH_CACHE_DIR")
    if raw and raw.strip():
        return Path(raw.strip()).expanduser()
    return _DEFAULT_CACHE_DIR


def _cache_path(provider: str, query: str, top_k: int, safe_search: bool) -> Path:
    material = json.dumps(
        {
            "schema": _CACHE_SCHEMA_VERSION,
            "provider": provider,
            "query": query,
            "top_k": top_k,
            "safe_search": safe_search,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    digest = hashlib.sha256(material.encode("utf-8")).hexdigest()
    return _cache_dir() / provider / f"{digest}.json"


def _read_cached_results(provider: str, query: str, top_k: int, safe_search: bool) -> dict[str, Any] | None:
    if not _cache_enabled(provider):
        return None
    path = _cache_path(provider, query, top_k, safe_search)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("schema") != _CACHE_SCHEMA_VERSION:
        return None
    if payload.get("provider") != provider or payload.get("query") != query:
        return None
    if payload.get("top_k") != top_k or payload.get("safe_search") != safe_search:
        return None
    cached_at = float(payload.get("cached_at", 0) or 0)
    age_seconds = max(0, int(time.time() - cached_at))
    ttl = _cache_ttl_seconds()
    if ttl > 0 and age_seconds > ttl:
        return None
    results = payload.get("results")
    if not isinstance(results, list):
        return None
    compact = _dedupe_results([item for item in results if isinstance(item, dict)], top_k)
    if not compact:
        return None
    return {"results": compact, "path": str(path), "age_seconds": age_seconds}


def _write_cached_results(provider: str, query: str, top_k: int, safe_search: bool, results: list[dict[str, str]]) -> str | None:
    if not _cache_enabled(provider):
        return None
    path = _cache_path(provider, query, top_k, safe_search)
    payload = {
        "schema": _CACHE_SCHEMA_VERSION,
        "cached_at": time.time(),
        "provider": provider,
        "query": query,
        "top_k": top_k,
        "safe_search": safe_search,
        "results": results,
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_path.replace(path)
    except OSError:
        return None
    return str(path)


def _read_json_response(request: Request, timeout: int, max_bytes: int = 1_000_000) -> dict[str, Any]:
    try:
        with urlopen(request, timeout=timeout) as response:
            body = response.read(max_bytes).decode("utf-8", errors="replace")
    except HTTPError as exc:
        detail = exc.read(2000).decode("utf-8", errors="replace") if exc.fp else ""
        raise NetworkSearchError(f"search provider returned HTTP {exc.code}: {detail[:300]}") from exc
    except URLError as exc:
        raise NetworkSearchError(f"search provider is unreachable: {exc.reason}") from exc
    except TimeoutError as exc:
        raise NetworkSearchError(f"search provider timed out after {timeout}s") from exc
    try:
        payload = json.loads(body)
    except json.JSONDecodeError as exc:
        raise NetworkSearchError("search provider returned invalid JSON") from exc
    if not isinstance(payload, dict):
        raise NetworkSearchError("search provider JSON must be an object")
    return payload


def _mock_search(query: str, top_k: int) -> list[dict[str, str]]:
    if query.startswith("mock:no_results"):
        return []
    if query.startswith("mock:conflict"):
        fixtures = [
            {
                "title": "Mock release tracker says version 2.0 was announced",
                "url": "https://example.com/mock-conflict-release-tracker",
                "snippet": "A release tracker reports that the package announcement happened on Tuesday.",
            },
            {
                "title": "Mock official changelog lists version 2.0 as pending",
                "url": "https://example.com/mock-conflict-official-changelog",
                "snippet": "The official changelog still marks the same version as pending publication.",
            },
        ]
        return fixtures[:top_k]
    fixtures = [
        {
            "title": f"Mock search result for {query}",
            "url": "https://example.com/mock-search-result",
            "snippet": "This deterministic result is used when the server has no internet access.",
        },
        {
            "title": "Local Agent network_search skill",
            "url": "https://example.com/local-agent-network-search",
            "snippet": "The network_search skill validates query parameters and can call fixed search providers.",
        },
    ]
    return fixtures[:top_k]


def _duckduckgo_search(query: str, top_k: int, timeout: int, safe_search: bool) -> list[dict[str, str]]:
    safe = "1" if safe_search else "-1"
    url = f"https://duckduckgo.com/html/?q={quote_plus(query)}&kp={safe}"
    request = Request(
        url,
        headers={
            "User-Agent": _USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        },
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            body = response.read(512_000).decode("utf-8", errors="replace")
    except HTTPError as exc:
        raise NetworkSearchError(f"search provider returned HTTP {exc.code}") from exc
    except URLError as exc:
        raise NetworkSearchError(f"search provider is unreachable: {exc.reason}") from exc
    except TimeoutError as exc:
        raise NetworkSearchError(f"search provider timed out after {timeout}s") from exc

    parser = _DuckDuckGoHTMLParser()
    parser.feed(body)
    results = _dedupe_results(parser.results, top_k)
    if not results:
        raise NetworkSearchError("search provider returned no parseable results")
    return results


def _baidu_data_tools_results(body: str) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    for match in re.finditer(r"data-tools=([\"'])(.*?)\1", body, flags=re.DOTALL):
        raw = html.unescape(match.group(2))
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict):
            continue
        title = _normalize_space(str(data.get("title", "")))
        url = _clean_baidu_href(str(data.get("url") or data.get("mu") or ""))
        if title and url:
            results.append({"title": title, "url": url, "snippet": ""})
    return results


def _baidu_html_search(query: str, top_k: int, timeout: int, safe_search: bool) -> list[dict[str, str]]:
    params = {"wd": query, "rn": min(top_k, 10), "ie": "utf-8"}
    # Baidu currently returns only a tiny JavaScript downgrade page for this endpoint over HTTPS on the target server.
    url = "http://www.baidu.com/s?" + urlencode(params)
    request = Request(
        url,
        headers={
            "User-Agent": _USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.7",
        },
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            body = response.read(768_000).decode("utf-8", errors="replace")
    except HTTPError as exc:
        raise NetworkSearchError(f"Baidu search returned HTTP {exc.code}") from exc
    except URLError as exc:
        raise NetworkSearchError(f"Baidu search is unreachable: {exc.reason}") from exc
    except TimeoutError as exc:
        raise NetworkSearchError(f"Baidu search timed out after {timeout}s") from exc

    if "\u767e\u5ea6\u5b89\u5168\u9a8c\u8bc1" in body or "mkdjump" in body or "\u8bf7\u8f93\u5165\u9a8c\u8bc1\u7801" in body:
        raise NetworkSearchError(
            "Baidu returned a security verification page; baidu_html is a low-frequency fallback and may be blocked from this server"
        )

    parser = _BaiduHTMLParser()
    parser.feed(body)
    results = _dedupe_results(_baidu_data_tools_results(body) + parser.results, top_k)
    if not results:
        raise NetworkSearchError("Baidu HTML search returned no parseable results")
    return results


def _google_cse_search(query: str, top_k: int, timeout: int, safe_search: bool) -> list[dict[str, str]]:
    api_key = _required_env(["GOOGLE_CSE_API_KEY", "GOOGLE_API_KEY"], "Google Custom Search API key")
    search_engine_id = _required_env(["GOOGLE_CSE_ID", "GOOGLE_SEARCH_ENGINE_ID"], "Google Custom Search engine id")
    params = {
        "key": api_key,
        "cx": search_engine_id,
        "q": query,
        "num": min(top_k, 10),
        "safe": "active" if safe_search else "off",
    }
    request = Request(
        "https://www.googleapis.com/customsearch/v1?" + urlencode(params),
        headers={"User-Agent": _USER_AGENT, "Accept": "application/json"},
    )
    payload = _read_json_response(request, timeout)
    items = payload.get("items") or []
    if not isinstance(items, list):
        raise NetworkSearchError("Google Custom Search response has invalid items")
    return _dedupe_results(
        [
            {"title": str(item.get("title", "")), "url": str(item.get("link", "")), "snippet": str(item.get("snippet", ""))}
            for item in items
            if isinstance(item, dict)
        ],
        top_k,
    )


def _serper_search(query: str, top_k: int, timeout: int) -> list[dict[str, str]]:
    api_key = _required_env(["SERPER_API_KEY"], "Serper API key")
    data = json.dumps({"q": query, "num": min(top_k, 10)}).encode("utf-8")
    request = Request(
        "https://google.serper.dev/search",
        data=data,
        headers={"X-API-KEY": api_key, "Content-Type": "application/json", "User-Agent": _USER_AGENT},
        method="POST",
    )
    payload = _read_json_response(request, timeout)
    items = payload.get("organic") or []
    if not isinstance(items, list):
        raise NetworkSearchError("Serper response has invalid organic results")
    return _dedupe_results(
        [
            {"title": str(item.get("title", "")), "url": str(item.get("link", "")), "snippet": str(item.get("snippet", ""))}
            for item in items
            if isinstance(item, dict)
        ],
        top_k,
    )


def _serpapi_search(query: str, top_k: int, timeout: int, safe_search: bool) -> list[dict[str, str]]:
    api_key = _required_env(["SERPAPI_API_KEY"], "SerpApi key")
    params = {
        "engine": "google",
        "q": query,
        "api_key": api_key,
        "num": min(top_k, 10),
        "safe": "active" if safe_search else "off",
    }
    request = Request(
        "https://serpapi.com/search.json?" + urlencode(params),
        headers={"User-Agent": _USER_AGENT, "Accept": "application/json"},
    )
    payload = _read_json_response(request, timeout)
    items = payload.get("organic_results") or []
    if not isinstance(items, list):
        raise NetworkSearchError("SerpApi response has invalid organic_results")
    return _dedupe_results(
        [
            {"title": str(item.get("title", "")), "url": str(item.get("link", "")), "snippet": str(item.get("snippet", ""))}
            for item in items
            if isinstance(item, dict)
        ],
        top_k,
    )


def network_search(
    query: str,
    top_k: int = 5,
    provider: str = "",
    timeout: int = 8,
    safe_search: bool = True,
) -> dict:
    """Search the public web through a fixed provider and return compact results.

    Supported providers:
    - mock: deterministic offline smoke test.
    - duckduckgo: no-key HTML search, depends on server internet access.
    - baidu_html: no-key Baidu HTML search for low-frequency experiments.
    - google_cse: Google Custom Search JSON API for existing customers.
    - serper: Serper Google Search API.
    - serpapi: SerpApi Google Search API.

    If provider is omitted or blank, AGENT_NETWORK_SEARCH_PROVIDER is used
    before falling back to duckduckgo. Real providers use a local cache by
    default; set AGENT_NETWORK_SEARCH_CACHE=0 to disable it.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    query = query.strip()
    if len(query) > _MAX_QUERY_CHARS:
        raise ValueError(f"query is too long (max {_MAX_QUERY_CHARS} chars)")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    top_k = min(top_k, _MAX_TOP_K)
    if not isinstance(timeout, int) or isinstance(timeout, bool) or timeout <= 0:
        raise ValueError("timeout must be a positive integer")
    timeout = min(timeout, _MAX_TIMEOUT_SECONDS)
    if not isinstance(safe_search, bool):
        raise ValueError("safe_search must be boolean")
    if isinstance(provider, str) and provider.strip():
        provider_name = provider.strip().lower()
    else:
        provider_name = (
            os.getenv("AGENT_NETWORK_SEARCH_PROVIDER", "duckduckgo").strip().lower()
            or "duckduckgo"
        )
    allowed = {"duckduckgo", "mock", "baidu_html", "google_cse", "serper", "serpapi"}
    if provider_name not in allowed:
        raise ValueError(
            "provider/AGENT_NETWORK_SEARCH_PROVIDER must be one of: "
            + ", ".join(sorted(allowed))
        )

    started = time.time()
    cached = _read_cached_results(provider_name, query, top_k, safe_search)
    if cached is not None:
        elapsed_ms = round((time.time() - started) * 1000, 3)
        return {
            "query": query,
            "provider": provider_name,
            "top_k": top_k,
            "result_count": len(cached["results"]),
            "results": cached["results"],
            "elapsed_ms": elapsed_ms,
            "network_used": False,
            "cache_hit": True,
            "cache_path": cached["path"],
            "cache_age_seconds": cached["age_seconds"],
        }

    if provider_name == "mock":
        results = _mock_search(query, top_k)
    elif provider_name == "duckduckgo":
        results = _duckduckgo_search(query, top_k, timeout, safe_search)
    elif provider_name == "baidu_html":
        results = _baidu_html_search(query, top_k, timeout, safe_search)
    elif provider_name == "google_cse":
        results = _google_cse_search(query, top_k, timeout, safe_search)
    elif provider_name == "serper":
        results = _serper_search(query, top_k, timeout)
    else:
        results = _serpapi_search(query, top_k, timeout, safe_search)
    cache_path = _write_cached_results(provider_name, query, top_k, safe_search, results)
    elapsed_ms = round((time.time() - started) * 1000, 3)
    return {
        "query": query,
        "provider": provider_name,
        "top_k": top_k,
        "result_count": len(results),
        "results": results,
        "elapsed_ms": elapsed_ms,
        "network_used": provider_name != "mock",
        "cache_hit": False,
        "cache_path": cache_path,
    }
