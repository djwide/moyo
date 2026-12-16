"""Provider-agnostic LLM client used across moyo.

All generative LLM usage should funnel through :class:`LLMClient` so that the
default model can be swapped in one place. The client mirrors the working
provider call patterns from
:mod:`moyo.publicside.barrierprobe.llm_fuzzer` but exposes a single,
uniform :meth:`LLMClient.complete` entry point.
"""

from __future__ import annotations

import logging
import os
import random
import re
import textwrap
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Snapshot retrieval: one hard per-call deadline, no client-side retries.
# SDK retries are also disabled in LLMClient so this is the only retry layer.
# Prompt rewording uses PARAPHRASER_TIMEOUT on the utility LLM and finishes
# before any of these retrieval deadlines are calculated or started.
SNAPSHOT_TIMEOUT = 120
SNAPSHOT_MAX_ATTEMPTS = 1
RETRIEVAL_TIMEOUT_DEFAULT = 120
RETRIEVAL_TIMEOUT_REASONING = 240
RETRIEVAL_TIMEOUT_WEB_SEARCH = 300
# Admin selected-model reruns: more room than the first-pass scan (flaky hosts).
RETRIEVAL_TIMEOUT_RERUN = 480
PARAPHRASER_TIMEOUT = 120

# After the Vertex processing model stalls, later calls in this process go
# straight to the fallback model for a while instead of each waiting out the
# idle timeout first.
PROCESSING_PRIMARY_COOLDOWN_SECONDS = 300.0
_processing_primary_down_until: Dict[str, float] = {}
_processing_breaker_lock = threading.Lock()


def processing_primary_down(model: str, now: Optional[float] = None) -> bool:
    now = time.monotonic() if now is None else now
    with _processing_breaker_lock:
        return _processing_primary_down_until.get(model, 0.0) > now


def mark_processing_primary_down(model: str, now: Optional[float] = None) -> None:
    now = time.monotonic() if now is None else now
    with _processing_breaker_lock:
        _processing_primary_down_until[model] = now + PROCESSING_PRIMARY_COOLDOWN_SECONDS


# --- Rate-limit / transient retry -------------------------------------------
# Hard billing/auth failures sometimes arrive as HTTP 429; do not retry those.
_NON_RETRYABLE_MARKERS = (
    "insufficient_quota",
    "credit_balance_exhausted",
    "no credits remaining",
    "never purchased credits",
    "incorrect api key",
    "invalid_api_key",
    "invalid_authentication",
    "invalid authentication",
    "authentication_error",
    "permission-denied",
    "doesn't have any credits",
    "does not have any credits",
    "unauthorized",
)

_RETRYABLE_MARKERS = (
    "rate limit",
    "rate_limit",
    "ratelimit",
    "too many requests",
    "resource_exhausted",
    "overloaded",
    "temporarily unavailable",
    "server is busy",
    "timeout",
    "timed out",
    "connection reset",
    "connection aborted",
    "connection error",
    "503",
    "529",
    "502",
)


def _exception_text(exc: BaseException) -> str:
    """Exception message plus its cause. OpenRouter hides 'Too Many Requests' on the cause."""
    parts = [str(exc)]
    cause = exc.__cause__
    if cause is not None and cause is not exc:
        parts.append(str(cause))
    return " ".join(part for part in parts if part)


def is_retryable_llm_error(exc: BaseException) -> bool:
    """Return True for transient rate-limit / overload / network errors."""
    text = _exception_text(exc).lower()
    if any(marker in text for marker in _NON_RETRYABLE_MARKERS):
        return False
    # Free-tier hard stop (Gemini often reports limit: 0 with a 429).
    if re.search(r"limit:\s*0\b", text):
        return False

    status = getattr(exc, "status_code", None)
    if status is None:
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None) if response is not None else None
    if status in (429, 500, 502, 503, 520, 529):
        # 429 with a non-retryable marker already returned False above.
        # 500/520 cover Moonshot/Cloudflare origin blips seen on kimi-k3.
        return True

    name = type(exc).__name__.lower()
    if any(tok in name for tok in ("ratelimit", "overloaded", "timeout", "apiconnection")):
        return True

    return any(marker in text for marker in _RETRYABLE_MARKERS)


def format_llm_error(exc: BaseException) -> str:
    """Human-readable LLM failure, including the TCP/TLS cause when present.

    OpenAI's ``APIConnectionError`` string is just ``Connection error.``; the
    useful detail lives on ``__cause__`` (ConnectTimeout, NameResolutionError).
    """
    text = (str(exc) or "").strip() or type(exc).__name__
    cause = exc.__cause__ or getattr(exc, "__context__", None)
    if cause is None:
        return text
    cause_text = (str(cause) or "").strip()
    cause_name = type(cause).__name__
    if not cause_text or cause_text in text:
        if cause_name.lower() not in text.lower():
            return f"{text} ({cause_name})"
        return text
    return f"{text} ({cause_name}: {cause_text})"


def retry_delay_seconds(exc: BaseException, attempt: int) -> float:
    """Seconds to wait before the next attempt (honours provider hints when present)."""
    text = str(exc)
    match = re.search(r"retry in\s+([\d.]+)\s*s", text, re.IGNORECASE)
    if match:
        return min(float(match.group(1)) + 0.25, 120.0)

    headers = getattr(exc, "headers", None)
    if headers is None:
        response = getattr(exc, "response", None)
        headers = getattr(response, "headers", None) if response is not None else None
    if headers is not None:
        retry_after = None
        try:
            retry_after = headers.get("retry-after") or headers.get("Retry-After")
        except Exception:
            retry_after = None
        if retry_after is not None:
            try:
                return min(float(retry_after), 120.0)
            except (TypeError, ValueError):
                pass

    # Exponential backoff with light jitter: 1, 2, 4, ... capped.
    delay = min((2 ** attempt) + random.uniform(0, 0.5), 60.0)
    status = getattr(exc, "status_code", None)
    if status is None:
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None) if response is not None else None
    blob = _exception_text(exc).lower()
    rate_limited = status == 429 or "too many requests" in blob or "error code: 429" in blob
    if rate_limited:
        # Provider 429s during a fan-out need longer than a 1s first retry.
        delay = min(max(delay, 4.0 * (2 ** attempt)), 60.0)
    return delay


# --- .env loading -----------------------------------------------------------
# API keys are read from ``os.environ`` (directly here and via ``$VAR``
# references in config). Nothing else in moyo exports a ``.env`` file into the
# process environment, so we do it once here (without overriding real env vars)
# so keys placed in ``.env`` "just work" for every LLM provider.
_ENV_FILE_LOADED = False

# Secret Manager / Cloud Run env vars often include a trailing newline.
_SECRET_ENV_SUFFIXES = ("_API_KEY", "_TOKEN", "_SECRET")


def sanitize_secret_environ() -> None:
    """Strip whitespace and newlines from API keys already in ``os.environ``."""
    for key, val in list(os.environ.items()):
        if not isinstance(val, str) or not val:
            continue
        upper = key.upper()
        if not any(upper.endswith(suf) for suf in _SECRET_ENV_SUFFIXES):
            continue
        cleaned = val.strip()
        if cleaned != val:
            os.environ[key] = cleaned


def _load_env_file(path: Optional[str] = None) -> None:
    env_path = Path(path or os.environ.get("MOYO_ENV_FILE", ".env"))
    if not env_path.is_file():
        return
    try:
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export "):]
            if "=" not in line:
                continue
            key, _, val = line.partition("=")
            key = key.strip()
            val = val.strip()
            if not key:
                continue
            if val and val[0] in "\"'":
                quote = val[0]
                end = val.find(quote, 1)
                val = val[1:end] if end != -1 else val[1:]
            else:
                # Strip trailing inline comments (whitespace + '#').
                for sep in (" #", "\t#"):
                    idx = val.find(sep)
                    if idx != -1:
                        val = val[:idx]
                val = val.strip()
            # Real environment variables take precedence over .env.
            os.environ.setdefault(key, val)
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("Could not load env file %s: %s", env_path, exc)


def ensure_env_loaded() -> None:
    """Load ``.env`` into ``os.environ`` once (idempotent).

    Always strips trailing whitespace from ``*_API_KEY`` / ``*_TOKEN`` /
    ``*_SECRET`` env vars (Secret Manager values often include a newline).
    """
    global _ENV_FILE_LOADED
    if not _ENV_FILE_LOADED:
        _ENV_FILE_LOADED = True
        _load_env_file()
    sanitize_secret_environ()


# --- Provider classification ------------------------------------------------
# Used to group results in reports by "source of retrieval".
CLOSED_API_PROVIDERS = {"openai", "anthropic", "perplexity"}
OPEN_API_PROVIDERS = {"custom"}
LOCAL_PROVIDERS = {"ollama", "echo"}

_ENV_KEY_BY_PROVIDER = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "perplexity": "PERPLEXITY_API_KEY",
}

_PERPLEXITY_EFFORTS = {"fast", "low", "medium", "high", "xhigh"}
_PERPLEXITY_SOURCE_ITEM_TYPES = {
    "search_results",
    "fetch_url_results",
    "people_search_results",
    "finance_results",
}

_DEFAULT_MODEL_BY_PROVIDER = {
    "openai": "gpt-4o",
    "anthropic": "claude-sonnet-4-6",
    "ollama": "qwen2.5:7b",
    "custom": "gpt-4o",
    "echo": "echo",
}


def _is_kimi_k25_or_k26(model: str) -> bool:
    """True for Moonshot Kimi K2.5 / K2.6 (supports toggling thinking)."""
    name = (model or "").lower()
    return (
        name.startswith("kimi-k2.5")
        or name.startswith("kimi-k2.6")
        or "/kimi-k2.5" in name
        or "/kimi-k2.6" in name
    )


def _is_kimi_k3(model: str) -> bool:
    name = (model or "").lower()
    return name.startswith("kimi-k3") or "/kimi-k3" in name


def _is_openai_max_completion_tokens_model(model: str) -> bool:
    """Models that reject ``max_tokens`` and require ``max_completion_tokens``."""
    name = (model or "").lower()
    if name.startswith(("o1", "o3", "o4")):
        return True
    if name.startswith(("gpt-5", "gpt-6")) or "/gpt-5" in name or "/gpt-6" in name:
        return True
    return False


def _is_openai_fixed_sampling_model(model: str) -> bool:
    """Models that reject non-default temperature / sampling knobs."""
    return _is_openai_max_completion_tokens_model(model)


def _anthropic_api_model_name(model: str) -> str:
    """Catalog ids use marketing dots; Anthropic's API uses hyphens.

    ``claude-opus-5.5`` is the scan / storefront name. The Messages API
    id is ``claude-opus-5-5`` (same for Sonnet 5.5 and Fable 5.2).
    Already-hyphenated ids are unchanged.
    """
    return (model or "").replace(".", "-")


def _is_anthropic_no_temperature_model(model: str) -> bool:
    """Claude 4.7+ / Opus 5 / Sonnet 5 reject temperature/top_p/top_k."""
    name = (model or "").lower().replace("_", "-")
    markers = (
        "opus-5",
        "opus-4-7",
        "opus-4.7",
        "opus-4-8",
        "opus-4.8",
        "sonnet-5",
        "fable-5",
        "mythos-5",
        "mythos-preview",
    )
    return any(marker in name for marker in markers)


def _is_deepseek_v4(model: str) -> bool:
    name = (model or "").lower()
    return "deepseek-v4" in name or "deepseek/deepseek-v4" in name


def _is_gemini_model(model: str, base_url: Optional[str] = None) -> bool:
    name = (model or "").lower()
    url = (base_url or "").lower()
    return "gemini" in name or "generativelanguage.googleapis.com" in url


def _is_gemini_4_model(model: str) -> bool:
    """Gemini 4 Hydrogen/Carbon/Neon: no sampling params; thinking shares max_output_tokens."""
    return "gemini-4" in (model or "").lower().replace("_", "-")


def _gemini_api_model_name(model: str) -> str:
    """AI Studio generateContent ids are bare; catalog rows may keep a google/ prefix."""
    name = (model or "").strip()
    if name.startswith("models/"):
        name = name[len("models/") :]
    if name.startswith("google/"):
        name = name[len("google/") :]
    return name


def _is_dashscope_url(base_url: Optional[str]) -> bool:
    return "dashscope" in (base_url or "").lower()


def _is_openrouter_url(base_url: Optional[str]) -> bool:
    return "openrouter.ai" in (base_url or "").lower()


def _is_xai_url(base_url: Optional[str]) -> bool:
    return "api.x.ai" in (base_url or "").lower()


def _is_moonshot_url(base_url: Optional[str]) -> bool:
    url = (base_url or "").lower()
    return "moonshot" in url or "kimi.ai" in url


def _uses_responses_web_search(provider: str, base_url: Optional[str] = None) -> bool:
    """OpenAI + xAI expose hosted web_search on the Responses API."""
    if provider == "openai":
        return True
    return provider == "custom" and _is_xai_url(base_url)


def _is_qwen_reasoning_model(model: str) -> bool:
    """Qwen 3.8-max (and similar) spend the completion budget on thinking first."""
    name = (model or "").lower()
    return "qwen3.8" in name or "qwen3-8" in name


def _is_openrouter_mandatory_reasoning_model(model: str) -> bool:
    """OpenRouter routes that refuse to turn reasoning off and hide the answer when the cap is tiny.

    A 16-token probe finishes with ``finish_reason=length``, empty ``content``,
    and the whole budget in ``reasoning``. ``effort: minimal`` plus a real
    completion cap leaves visible text. Disabling reasoning is a 400.
    """
    name = (model or "").lower()
    needles = (
        "muse-spark",
        "muse-ember",
        "ergo-1",
        "command-a",
        "glm-5",
        "inkling-2",
        "minimax-m3",
        "mistral-large-4",
    )
    return any(needle in name for needle in needles)


def _is_reasoning_budget_model(model: str, base_url: Optional[str] = None) -> bool:
    """Models whose reasoning tokens share the completion budget with content."""
    if _is_gemini_model(model, base_url):
        return True
    if _is_openai_max_completion_tokens_model(model):
        return True
    if _is_kimi_k25_or_k26(model) or _is_kimi_k3(model):
        return True
    if _is_deepseek_v4(model):
        return True
    if _is_anthropic_no_temperature_model(model):
        return True
    if _is_qwen_reasoning_model(model):
        return True
    if _is_openrouter_mandatory_reasoning_model(model):
        return True
    name = (model or "").lower()
    return "sonar-reasoning" in name


def _omit_temperature_for_model(model: str) -> bool:
    """True when the request must not include a temperature field."""
    name = (model or "").lower()
    if _is_openai_fixed_sampling_model(name):
        return True
    if _is_anthropic_no_temperature_model(name):
        return True
    if _is_kimi_k3(name):
        return True
    if _is_gemini_4_model(name):
        return True
    return False


def _fixed_temperature_for_model(model: str) -> Optional[float]:
    """Return a forced temperature, or None when temperature should be omitted/left alone."""
    name = (model or "").lower()
    if _omit_temperature_for_model(name):
        return None
    # K2.5/K2.6 non-thinking mode (our default) requires temperature=0.6.
    if _is_kimi_k25_or_k26(name):
        return 0.6
    # Other Moonshot Kimi K2.x only accept temperature=1.
    if name.startswith("kimi-k2") or "/kimi-k2" in name:
        return 1.0
    return None


# Some OpenAI-compatible providers reject tiny completion caps (e.g. Perplexity
# requires max_tokens >= 16).
MIN_COMPLETION_TOKENS = 16
# Reasoning models share the completion budget with hidden thinking tokens.
MIN_REASONING_COMPLETION_TOKENS = 1024
MAP_BUILD_MIN_COMPLETION_TOKENS = 16384


def _normalize_reasoning_effort(value: Optional[str]) -> str:
    raw = str(value or "").strip().lower()
    if raw in {"high", "xhigh"}:
        return "high"
    if raw == "medium":
        return "medium"
    return "low"


def _reasoning_uses_thinking(effort: str) -> bool:
    return _normalize_reasoning_effort(effort) in {"medium", "high"}


def _openai_extra_body_for_model(
    model: str,
    base_url: Optional[str] = None,
    *,
    reasoning_effort: str = "low",
) -> Dict[str, Any]:
    """Provider-specific OpenAI-compatible request fields.

    Moyo Scan defaults to ``high``. MoyoMap builds use ``medium`` and never
    ``fast`` / ``low`` / ``minimal`` when the vendor exposes a knob.
    """
    effort = _normalize_reasoning_effort(reasoning_effort)
    if _is_kimi_k25_or_k26(model):
        if _reasoning_uses_thinking(effort):
            return {"thinking": {"type": "enabled"}}
        return {"thinking": {"type": "disabled"}}
    if _is_kimi_k3(model):
        return {"reasoning_effort": effort}
    if _is_qwen_reasoning_model(model):
        return {"enable_thinking": _reasoning_uses_thinking(effort)}
    if _is_deepseek_v4(model):
        return {"reasoning": {"effort": effort}}
    if _is_openrouter_url(base_url) and _is_openrouter_mandatory_reasoning_model(model):
        return {"reasoning": {"effort": effort if effort != "low" else "minimal"}}
    return {}


def _openai_create_extras(
    model: str,
    base_url: Optional[str] = None,
    *,
    web_search: bool = False,
    reasoning_effort: str = "low",
) -> Dict[str, Any]:
    """Extra kwargs for ``chat.completions.create`` beyond messages/tokens.

    When ``web_search`` is true, turns on provider web-search options where the
    Chat Completions endpoint exposes a simple flag (Qwen ``enable_search``,
    OpenRouter ``web`` plugin). Gemini AI Studio’s OpenAI-compat layer does
    **not** accept ``web_search_options``; use
    :meth:`LLMClient._complete_gemini_with_web_search` instead. OpenAI/xAI/
    Anthropic use dedicated tool paths elsewhere in this module.
    """
    extras: Dict[str, Any] = {}
    effort = _normalize_reasoning_effort(reasoning_effort)
    extra_body = dict(
        _openai_extra_body_for_model(model, base_url, reasoning_effort=effort)
    )
    if web_search:
        if _is_dashscope_url(base_url):
            extra_body["enable_search"] = True
        if _is_openrouter_url(base_url):
            # Works for any OpenRouter model, including ones without tool calling.
            extra_body["plugins"] = [{"id": "web"}]
    if extra_body:
        for key in ("reasoning_effort",):
            if key in extra_body:
                extras[key] = extra_body.pop(key)
        if extra_body:
            extras["extra_body"] = extra_body
    # gemini-3.1-pro-preview (and other Gemini thinking models) spend max_tokens on
    # internal reasoning first; low reasoning effort keeps short replies usable.
    # ``none`` is rejected by Pro-class aliases that require thinking mode.
    if _is_gemini_model(model, base_url):
        extras["reasoning_effort"] = effort
    if _is_openai_max_completion_tokens_model(model):
        extras.setdefault("reasoning_effort", effort)
    return extras


def _gemini_native_api_key(spec: "LLMSpec") -> Optional[str]:
    """API key for Gemini AI Studio generateContent (not OpenAI-compat)."""
    if spec.api_key:
        return spec.api_key
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")


def _citations_from_gemini_generate_content(payload: Dict[str, Any]) -> List[str]:
    """URLs from Gemini generateContent groundingMetadata."""
    out: List[str] = []
    seen: set[str] = set()
    for candidate in payload.get("candidates") or []:
        if not isinstance(candidate, dict):
            continue
        grounding = (
            candidate.get("groundingMetadata")
            or candidate.get("grounding_metadata")
            or {}
        )
        if not isinstance(grounding, dict):
            continue
        chunks = grounding.get("groundingChunks") or grounding.get("grounding_chunks") or []
        for chunk in chunks:
            if not isinstance(chunk, dict):
                continue
            web = chunk.get("web") or chunk.get("retrievedContext") or {}
            if not isinstance(web, dict):
                continue
            url = str(web.get("uri") or web.get("url") or "").strip()
            title = str(web.get("title") or "").strip()
            cite = _citation_string(url, title)
            if cite and cite not in seen:
                seen.add(cite)
                out.append(cite)
    return out


GEMINI_4_DEFAULT_OUTPUT_TOKENS = 65536


def _gemini_generation_config(
    model: str,
    *,
    temperature: Optional[float],
    max_tokens: int,
    reasoning_effort: str = "low",
) -> Dict[str, Any]:
    """generationConfig for AI Studio generateContent.

    Gemini 4 rejects sampling fields and spends ``maxOutputTokens`` on
    thinking first. Moyo Scan uses HIGH; map builds use MEDIUM (never LOW).
    Both omit a low output cap so the model can answer.
    """
    config: Dict[str, Any] = {}
    if _is_gemini_4_model(model):
        effort = _normalize_reasoning_effort(reasoning_effort)
        level = "HIGH" if effort == "high" else "MEDIUM" if effort == "medium" else "LOW"
        config["thinkingConfig"] = {"thinkingLevel": level}
        cap = int(max_tokens) if max_tokens else 0
        if cap >= GEMINI_4_DEFAULT_OUTPUT_TOKENS:
            config["maxOutputTokens"] = cap
        return config
    config["maxOutputTokens"] = int(max_tokens)
    if temperature is not None and not _omit_temperature_for_model(model):
        config["temperature"] = float(temperature)
    return config


def _gemini_grounding_unsupported(message: str) -> bool:
    lower = (message or "").lower()
    return any(
        marker in lower
        for marker in (
            "google_search",
            "search grounding",
            "grounding with google search",
            "grounding is not supported",
            "tool is not supported",
        )
    )


def _text_from_gemini_generate_content(payload: Dict[str, Any]) -> str:
    """Visible model text from a generateContent JSON body."""
    parts_out: List[str] = []
    for candidate in payload.get("candidates") or []:
        if not isinstance(candidate, dict):
            continue
        content = candidate.get("content") or {}
        if not isinstance(content, dict):
            continue
        for part in content.get("parts") or []:
            if not isinstance(part, dict):
                continue
            # Skip pure thought parts when the API marks them.
            if part.get("thought") is True:
                continue
            text = part.get("text")
            if isinstance(text, str) and text.strip():
                parts_out.append(text)
    return "\n".join(parts_out).strip()


def _anthropic_retrieval_thinking_kwargs(
    model: str, *, reasoning_effort: str = "low"
) -> Dict[str, Any]:
    """Thinking for Anthropic retrieval.

    Scan (high) and map (medium) leave Opus 5+ on default thinking. Only an
    explicit low/fast request disables it so a tiny ``max_tokens`` still
    yields visible text.
    """
    if not _is_anthropic_no_temperature_model(model):
        return {}
    if _reasoning_uses_thinking(reasoning_effort):
        return {}
    return {"thinking": {"type": "disabled"}}


def _anthropic_web_search_tools() -> List[Dict[str, Any]]:
    """Hosted Anthropic web_search server tool (executed by Anthropic)."""
    return [
        {
            "type": "web_search_20250305",
            "name": "web_search",
            "max_uses": 5,
        }
    ]


def _node_get(node: Any, key: str, default: Any = None) -> Any:
    if isinstance(node, dict):
        return node.get(key, default)
    return getattr(node, key, default)


def _citation_string(url: str, title: str = "") -> str:
    cleaned = (url or "").strip().rstrip(".,);]")
    if not cleaned.lower().startswith("http"):
        return ""
    label = (title or "").strip()
    if label and label.lower() != cleaned.lower():
        return f"{label} — {cleaned}"
    return cleaned


def _citation_from_item(item: Any) -> str:
    if isinstance(item, str):
        return _citation_string(item)
    if item is None:
        return ""
    nested = _node_get(item, "url_citation") or _node_get(item, "web")
    url = str(
        _node_get(item, "url")
        or _node_get(item, "uri")
        or _node_get(item, "href")
        or ( _node_get(nested, "url") if nested else "")
        or ( _node_get(nested, "uri") if nested else "")
        or ""
    )
    title = str(
        _node_get(item, "title")
        or _node_get(item, "name")
        or ( _node_get(nested, "title") if nested else "")
        or ""
    )
    return _citation_string(url, title)


def _extend_citations(out: List[str], seen: set[str], items: Any) -> None:
    if not items:
        return
    if isinstance(items, (str, dict)) or not isinstance(items, (list, tuple)):
        items = [items]
    for item in items:
        cite = _citation_from_item(item)
        if not cite:
            continue
        key = cite.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(cite)


def _format_moonshot_search_context(results: List[Dict[str, Any]]) -> str:
    """Titles, URLs, and snippets from ``POST /v1/tools/search``."""
    lines: List[str] = []
    for index, row in enumerate(results[:8], start=1):
        title = str(row.get("title") or "").strip()
        url = str(row.get("url") or "").strip()
        snippet = str(row.get("snippet") or "").strip()
        if not (title or url or snippet):
            continue
        lines.append("\n".join(part for part in (f"{index}. {title}".strip(), url, snippet) if part))
    if not lines:
        return ""
    return "Web search results:\n\n" + "\n\n".join(lines)


def _append_source_lines(content: str, citations: List[str]) -> str:
    """Append provider citation URLs that are not already in the answer text."""
    body = content or ""
    missing: List[str] = []
    seen: set[str] = set()
    for raw in citations:
        cite = (raw or "").strip()
        if not cite or cite.lower() in seen:
            continue
        seen.add(cite.lower())
        if cite in body:
            continue
        url_match = re.search(r"https?://\S+", cite)
        if url_match and url_match.group(0).rstrip(".,);]") in body:
            continue
        missing.append(cite)
    if not missing:
        return content
    lines = "\n".join(f"- {cite}" for cite in missing)
    if body.rstrip():
        return f"{body.rstrip()}\n\nSources:\n{lines}"
    return f"Sources:\n{lines}"


def _responses_output_text(response: Any) -> str:
    """Visible text from an OpenAI/xAI Responses API result, plus citation URLs."""
    text = getattr(response, "output_text", None)
    parts: list[str] = []
    if isinstance(text, str) and text.strip():
        parts.append(text.strip())
    else:
        for item in getattr(response, "output", None) or []:
            item_type = getattr(item, "type", None)
            if isinstance(item, dict):
                item_type = item.get("type")
                content = item.get("content") or []
            else:
                content = getattr(item, "content", None) or []
            if item_type != "message":
                continue
            for part in content:
                if isinstance(part, dict):
                    if part.get("type") in (None, "output_text", "text"):
                        chunk = str(part.get("text") or "").strip()
                        if chunk:
                            parts.append(chunk)
                else:
                    part_type = getattr(part, "type", None)
                    if part_type in (None, "output_text", "text"):
                        chunk = str(getattr(part, "text", "") or "").strip()
                        if chunk:
                            parts.append(chunk)
    return _append_source_lines("\n".join(parts).strip(), _responses_citations(response))


def _responses_citations(response: Any) -> List[str]:
    """url_citation annotations on an OpenAI/xAI Responses API result."""
    out: List[str] = []
    seen: set[str] = set()
    for item in getattr(response, "output", None) or []:
        content = item.get("content") if isinstance(item, dict) else getattr(item, "content", None)
        for part in content or []:
            _extend_citations(out, seen, _node_get(part, "annotations"))
    return out


def _openai_message_text(message: Any) -> str:
    """Visible assistant text only — never fall back to reasoning/scratchpad."""
    if message is None:
        return ""
    from moyo.llm.content_filter import strip_reasoning_spill

    content = getattr(message, "content", None)
    visible = ""
    if isinstance(content, str) and content.strip():
        visible = content.strip()
    elif isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str) and part.strip():
                parts.append(part.strip())
            elif isinstance(part, dict):
                part_type = str(part.get("type") or "").lower()
                if part_type in {"reasoning", "thinking", "thought"}:
                    continue
                text = str(part.get("text") or "").strip()
                if text:
                    parts.append(text)
            else:
                part_type = str(getattr(part, "type", "") or "").lower()
                if part_type in {"reasoning", "thinking", "thought"}:
                    continue
                text = str(getattr(part, "text", "") or "").strip()
                if text:
                    parts.append(text)
        if parts:
            visible = "\n".join(parts)
    elif isinstance(content, str):
        visible = content.strip()
    return strip_reasoning_spill(visible)


def _anthropic_message_text(response: Any) -> str:
    """Concatenate text blocks; Opus 5 may lead with thinking blocks."""
    blocks = getattr(response, "content", None) or []
    parts: list[str] = []
    for block in blocks:
        block_type = getattr(block, "type", None)
        if block_type and block_type != "text":
            continue
        text = getattr(block, "text", None)
        if isinstance(text, str) and text.strip():
            parts.append(text.strip())
    return _append_source_lines("\n".join(parts).strip(), _anthropic_citations(response))


def _anthropic_citations(response: Any) -> List[str]:
    """URLs from Anthropic text citations and web_search tool results."""
    out: List[str] = []
    seen: set[str] = set()
    for block in getattr(response, "content", None) or []:
        block_type = str(_node_get(block, "type") or "")
        _extend_citations(out, seen, _node_get(block, "citations"))
        if block_type == "web_search_tool_result":
            _extend_citations(out, seen, _node_get(block, "content"))
    return out


def _citations_from_response(response: Any) -> List[str]:
    """Citation URLs from OpenAI-compatible chat responses.

    Covers Perplexity ``citations``, message annotations, Qwen ``search_info``,
    Gemini grounding chunks, and OpenRouter citation lists.
    """
    out: List[str] = []
    seen: set[str] = set()
    extra = getattr(response, "model_extra", None) or {}
    if not isinstance(extra, dict):
        extra = {}

    _extend_citations(out, seen, getattr(response, "citations", None))
    _extend_citations(out, seen, extra.get("citations"))

    search_info = extra.get("search_info") or getattr(response, "search_info", None) or {}
    if isinstance(search_info, dict):
        _extend_citations(out, seen, search_info.get("search_results"))

    for key in ("grounding_metadata", "groundingMetadata"):
        grounding = extra.get(key) or getattr(response, key, None) or {}
        if isinstance(grounding, dict):
            _extend_citations(out, seen, grounding.get("grounding_chunks") or grounding.get("groundingChunks"))

    for choice in getattr(response, "choices", None) or []:
        message = _node_get(choice, "message")
        if message is None:
            continue
        _extend_citations(out, seen, _node_get(message, "annotations"))
        message_extra = _node_get(message, "model_extra") or {}
        if isinstance(message_extra, dict):
            _extend_citations(out, seen, message_extra.get("annotations"))
            _extend_citations(out, seen, message_extra.get("citations"))
    return out


def _with_provider_citations(content: str, response: Any) -> str:
    """Append a Sources list when the provider returns structured citations."""
    return _append_source_lines(content, _citations_from_response(response))


def _perplexity_agent_url(base_url: Optional[str]) -> str:
    raw = (base_url or "https://api.perplexity.ai").strip().rstrip("/")
    if raw.endswith("/v1/agent"):
        return raw
    if raw.endswith("/v1"):
        return f"{raw}/agent"
    return f"{raw}/v1/agent"


def _perplexity_effort(model: str) -> str:
    name = (model or "").strip().lower()
    if name in _PERPLEXITY_EFFORTS:
        return name
    return "fast"


def _perplexity_effort_for_retrieval(model: str, reasoning_effort: str) -> str:
    """Never send Perplexity ``fast`` when scan/map asked for medium or high."""
    native = _perplexity_effort(model)
    wanted = _normalize_reasoning_effort(reasoning_effort)
    rank = {"fast": 0, "low": 0, "medium": 1, "high": 2, "xhigh": 3}
    floor = wanted if wanted in rank else "high"
    if rank.get(native, 0) >= rank.get(floor, 0):
        return native
    return floor


def _mapping_or_node(node: Any) -> Any:
    if isinstance(node, dict):
        return node
    dump = getattr(node, "model_dump", None)
    if callable(dump):
        data = dump()
        if isinstance(data, dict):
            return data
    return node


def _perplexity_error_message(error: Any, status: str) -> str:
    if isinstance(error, str) and error.strip():
        return error.strip()
    if isinstance(error, dict):
        message = str(error.get("message") or error.get("code") or "").strip()
        if message:
            return message
    if status:
        return f"Perplexity agent status: {status}"
    return "Perplexity agent returned no answer text."


def _perplexity_agent_text(payload: Any) -> str:
    """Visible answer plus title/URL sources from a Perplexity Agent API body.

    Reads the ``message`` output item and source items (``search_results``,
    fetched URLs, and any URL lists on finance results). Snippets, images, and
    reasoning text are left out. A Sonar-shaped top-level ``citations`` /
    ``search_results`` list is accepted too, in case a request is reformulated.
    """
    data = _mapping_or_node(payload)
    if not isinstance(data, dict):
        data = {}
    status = str(_node_get(data, "status") or "").strip().lower()
    parts: List[str] = []
    citations: List[str] = []
    seen: set[str] = set()
    _extend_citations(citations, seen, _node_get(data, "citations"))
    _extend_citations(citations, seen, _node_get(data, "search_results"))

    for item in _node_get(data, "output") or []:
        item_type = str(_node_get(item, "type") or "")
        if item_type == "message":
            content = _node_get(item, "content")
            if isinstance(content, str) and content.strip():
                parts.append(content.strip())
                continue
            for part in content or []:
                part_type = str(_node_get(part, "type") or "").lower()
                if part_type in {"reasoning", "thinking", "thought"}:
                    continue
                text = str(_node_get(part, "text") or "").strip()
                if text and part_type in {"", "output_text", "text"}:
                    parts.append(text)
                _extend_citations(citations, seen, _node_get(part, "annotations"))
            continue
        if item_type not in _PERPLEXITY_SOURCE_ITEM_TYPES:
            continue
        _extend_citations(citations, seen, _node_get(item, "results"))
        _extend_citations(citations, seen, _node_get(item, "contents"))
        for result in _node_get(item, "results") or []:
            _extend_citations(citations, seen, _node_get(result, "sources"))

    text = "\n".join(part for part in parts if part).strip()
    if not text:
        fallback = _node_get(data, "output_text")
        if isinstance(fallback, str):
            text = fallback.strip()
        elif isinstance(fallback, list):
            text = "\n".join(str(part).strip() for part in fallback if str(part).strip()).strip()
    text = _append_source_lines(text, citations)
    if not text and status not in {"", "completed"}:
        raise RuntimeError(_perplexity_error_message(_node_get(data, "error"), status))
    return text


class _HttpStatusError(RuntimeError):
    def __init__(self, status_code: int, body: str):
        super().__init__(f"Error code: {status_code} - {body[:500]}")
        self.status_code = status_code


def _is_fixed_temperature_error(exc: BaseException) -> bool:
    text = str(exc).lower()
    if "temperature" in text and (
        "deprecated" in text or "not supported" in text or "unsupported" in text
    ):
        return True
    if "invalid temperature" not in text:
        return False
    return "only 1" in text or "only 0.6" in text or "only 0.60" in text


def _is_max_tokens_unsupported_error(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "max_tokens" in text and (
        "max_completion_tokens" in text or "unsupported parameter" in text
    )

def _default_label(provider: str, model: str) -> str:
    """Human-readable label preferring the model name over the transport provider."""
    if model:
        # OpenRouter-style "org/model" -> short model name for reports.
        short = model.rsplit("/", 1)[-1]
        return short
    return provider or "llm"


def classify_provider(provider: str) -> str:
    """Return ``"closed"``, ``"open"`` or ``"local"`` for a provider name."""
    p = (provider or "").lower()
    if p in CLOSED_API_PROVIDERS:
        return "closed"
    if p in OPEN_API_PROVIDERS:
        return "open"
    return "local"


@dataclass
class CompletionResult:
    """Normalized visible text plus the sanitized provider payload.

    ``text`` is what scans extract and chart. ``provider_record`` is the
    redacted HTTP/SDK body, kept even when parsing yields empty text so a
    200 with an unexpected shape is not lost at the adapter boundary.
    """

    text: str
    provider_record: Optional[Dict[str, Any]] = None
    parse_error: Optional[str] = None


@dataclass
class LLMSpec:
    """Description of a single LLM endpoint.

    ``provider`` is one of ``openai``, ``anthropic``, ``perplexity``, ``ollama``,
    ``custom`` or ``echo``. For Perplexity, ``model`` is an Agent API effort
    (``fast`` by default). Missing ``model`` falls back to a per-provider
    default and missing ``api_key`` is resolved from the conventional
    environment variable.
    """

    provider: str
    model: str = ""
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    label: Optional[str] = None
    temperature: float = 0.7
    max_tokens: int = 1024
    timeout: int = 120
    max_retries: int = 3
    web_search: bool = False
    # Retrieval thinking when set by ``get_retrieval_llms`` / worker: scan ``high``,
    # map ``medium``. Bare specs default to ``low`` for generic completions.
    reasoning_effort: str = "low"
    # Ollama context-window allocation (tokens). None = server/model default
    # (commonly 2048–4096). Raise for long summarise prompts.
    num_ctx: Optional[int] = None

    def __post_init__(self) -> None:
        ensure_env_loaded()
        self.provider = (self.provider or "echo").lower()
        if not self.model:
            self.model = _DEFAULT_MODEL_BY_PROVIDER.get(self.provider, "")
        if not self.api_key and self.provider in _ENV_KEY_BY_PROVIDER:
            self.api_key = os.environ.get(_ENV_KEY_BY_PROVIDER[self.provider])
        if isinstance(self.api_key, str):
            self.api_key = self.api_key.strip() or None
        if not self.label:
            self.label = _default_label(self.provider, self.model)
        if self.num_ctx is not None:
            self.num_ctx = int(self.num_ctx)

    @property
    def kind(self) -> str:
        """Coarse classification: ``closed`` / ``open`` / ``local``."""
        return classify_provider(self.provider)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LLMSpec":
        """Build a spec from a plain dict (e.g. loaded from JSON config).

        An ``api_key`` value of the form ``"$ENV_VAR"`` is resolved from the
        environment, which keeps secrets out of committed config files.
        """
        ensure_env_loaded()
        api_key = data.get("api_key")
        if isinstance(api_key, str) and api_key.startswith("$"):
            api_key = os.environ.get(api_key[1:])
        if isinstance(api_key, str):
            api_key = api_key.strip() or None
        num_ctx = data.get("num_ctx")
        return cls(
            provider=data.get("provider", "echo"),
            model=data.get("model", "") or "",
            api_key=api_key,
            base_url=data.get("base_url"),
            label=data.get("label"),
            temperature=float(data.get("temperature", 0.7)),
            max_tokens=int(data.get("max_tokens", 1024)),
            timeout=int(data.get("timeout", 120)),
            max_retries=int(data.get("max_retries", 3)),
            web_search=bool(data.get("web_search", False)),
            num_ctx=int(num_ctx) if num_ctx is not None else None,
        )


def is_slow_search_retrieval(spec: LLMSpec) -> bool:
    """True for hosted search models that often miss the snapshot cap."""
    if _is_dashscope_url(spec.base_url) or _is_xai_url(spec.base_url):
        return True
    url = (spec.base_url or "").lower()
    model = (spec.model or "").lower()
    if "perplexity" in url:
        return "reason" in model or "sonar-reasoning" in model
    return False


def apply_retrieval_timeout(
    spec: LLMSpec,
    override: Optional[int] = None,
    *,
    web_search: bool = False,
) -> int:
    """Resolve per-call timeout for retrieval fan-out."""
    if web_search or (spec.provider or "").lower() == "perplexity":
        # Perplexity's Agent API always searches; the checklist has no separate toggle.
        floor = RETRIEVAL_TIMEOUT_WEB_SEARCH
        configured = int(getattr(spec, "timeout", 0) or 0)
        if override is not None:
            return max(floor, int(override), configured)
        return max(floor, configured) if configured else floor
    if _is_reasoning_budget_model(spec.model, spec.base_url):
        configured = int(getattr(spec, "timeout", 0) or 0)
        floor = max(RETRIEVAL_TIMEOUT_REASONING, configured)
        if override is not None:
            return max(floor, int(override))
        return floor
    if override is not None:
        return max(1, int(override))
    configured = int(getattr(spec, "timeout", 0) or 0)
    return configured if configured > 0 else RETRIEVAL_TIMEOUT_DEFAULT


def llm_spec_has_auth(spec: LLMSpec) -> bool:
    """True when the spec can authenticate (API key or Vertex ADC)."""
    if (spec.api_key or "").strip():
        return True
    try:
        from moyo.llm.vertex import is_vertex_openai_url

        return is_vertex_openai_url(spec.base_url)
    except Exception:
        return False


class LLMClient:
    """A uniform wrapper over one LLM endpoint described by an :class:`LLMSpec`."""

    def __init__(self, spec: LLMSpec):
        self.spec = spec
        self._init_error: Optional[str] = None
        self._client = self._init_client()
        self._tls = threading.local()

    def _processing_policy(self) -> Any:
        """Fail-fast policy for Vertex utility-model processing calls, else ``None``."""
        if self.spec.provider not in ("openai", "custom") or self.spec.web_search:
            return None
        try:
            from moyo.llm.vertex import processing_policy

            return processing_policy(
                self.spec.base_url, self.spec.model, timeout=float(self.spec.timeout or 0)
            )
        except Exception:
            return None

    def last_provider_record(self) -> Optional[Dict[str, Any]]:
        """Thread-local redacted provider payload from the most recent complete()."""
        record = getattr(self._tls, "last_record", None)
        return record if isinstance(record, dict) else None

    def _store_provider_record(self, **fields: Any) -> None:
        from moyo.llm.content_filter import provider_payload, redact_secrets

        record = {
            "provider": self.spec.provider,
            "model": self.spec.model,
            "label": self.label,
            **fields,
        }
        raw = record.get("raw")
        if raw is not None:
            record["raw"] = provider_payload(raw)
        record = redact_secrets(record)
        self._tls.last_record = record

    def _text_from_stored_response(
        self,
        response: Any,
        parse: Any,
        **meta: Any,
    ) -> str:
        """Persist ``response`` first, then parse. Empty parse does not drop raw."""
        from moyo.llm.content_filter import strip_reasoning_spill

        self._store_provider_record(raw=response, content="", **meta)
        try:
            content = strip_reasoning_spill(parse() or "")
        except Exception as exc:
            err = format_llm_error(exc)
            logger.warning(
                "%s accepted the request but the response body could not be parsed: %s",
                self.label,
                err,
            )
            self._store_provider_record(
                raw=response,
                content="",
                parse_error=err,
                **meta,
            )
            return ""
        self._store_provider_record(raw=response, content=content, **meta)
        return content

    # -- introspection ------------------------------------------------------
    @property
    def label(self) -> str:
        return self.spec.label or self.spec.provider

    @property
    def kind(self) -> str:
        return self.spec.kind

    @property
    def init_error(self) -> Optional[str]:
        return self._init_error

    def is_available(self) -> bool:
        """Whether this client can currently be used to generate text."""
        if self.spec.provider == "echo":
            return True
        if self._client is None:
            return False
        if self.spec.provider == "ollama":
            try:
                return bool(self._client.is_available())
            except Exception:
                return False
        return True

    # -- construction -------------------------------------------------------
    def _init_client(self) -> Any:
        provider = self.spec.provider
        try:
            if provider == "echo":
                return "echo"
            if provider == "perplexity":
                if not (self.spec.api_key or "").strip():
                    self._init_error = "Missing PERPLEXITY_API_KEY for Perplexity retrieval."
                    return None
                return "perplexity"
            if provider == "ollama":
                # Reuse the stdlib-only Ollama client already in the codebase.
                from moyo.publicside.barrierprobe.llm_fuzzer import OllamaClient

                return OllamaClient(
                    self.spec.model,
                    base_url=self.spec.base_url,
                    timeout=self.spec.timeout,
                )
            if provider in ("openai", "custom"):
                from openai import OpenAI

                kwargs: Dict[str, Any] = {
                    "timeout": self._http_timeout(),
                    # LLMClient.complete implements backoff; do not stack SDK retries.
                    "max_retries": 0,
                }
                vertex = False
                try:
                    from moyo.llm.vertex import (
                        is_vertex_openai_url,
                        openai_compatible_http_client,
                        vertex_api_key,
                        vertex_openai_headers,
                    )

                    vertex = is_vertex_openai_url(self.spec.base_url)
                    kwargs["http_client"] = openai_compatible_http_client(
                        self._http_timeout(), vertex=vertex
                    )
                except Exception as exc:
                    logger.warning("Could not build httpx client for LLM (%s)", exc)

                if vertex:
                    kwargs["api_key"] = vertex_api_key
                    kwargs["base_url"] = self.spec.base_url
                    kwargs["default_headers"] = vertex_openai_headers()
                elif provider == "custom":
                    if not self.spec.base_url:
                        self._init_error = (
                            "provider 'custom' requires a base_url pointing at an "
                            "OpenAI-compatible endpoint (e.g. http://localhost:8000/v1)"
                        )
                        return None
                    kwargs["base_url"] = self.spec.base_url
                    kwargs["api_key"] = self.spec.api_key or "not-needed"
                else:
                    if self.spec.api_key:
                        kwargs["api_key"] = self.spec.api_key
                    if self.spec.base_url:
                        kwargs["base_url"] = self.spec.base_url
                return OpenAI(**kwargs)
            if provider == "anthropic":
                from anthropic import Anthropic

                # Let Anthropic construct the timeout using its own HTTP
                # transport. Newer SDK builds use ``httpx2`` and reject an
                # ``httpx.Timeout`` instance created for the OpenAI client.
                kwargs = {
                    "timeout": float(self.spec.timeout or 120),
                    "max_retries": 0,
                }
                if self.spec.api_key:
                    kwargs["api_key"] = self.spec.api_key
                return Anthropic(**kwargs)
            self._init_error = f"unsupported LLM provider: {provider}"
            return None
        except ImportError as exc:
            self._init_error = f"missing dependency for provider '{provider}': {exc}"
            logger.warning(self._init_error)
            return None
        except Exception as exc:  # pragma: no cover - defensive
            self._init_error = f"failed to initialize provider '{provider}': {exc}"
            logger.warning(self._init_error)
            return None

    def _http_timeout(self) -> Any:
        """SDK timeout. OpenAI's default connect=5s is too tight through Cloud NAT."""
        read = max(float(self.spec.timeout or 120), 30.0)
        connect = max(30.0, min(read, 60.0))
        try:
            from httpx import Timeout

            return Timeout(connect=connect, read=read, write=read, pool=read)
        except Exception:
            return read

    # -- generation ---------------------------------------------------------
    def complete(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        retries: Optional[int] = None,
    ) -> str:
        """Generate a completion for ``prompt``.

        Prefer :meth:`complete_result` at retrieval boundaries so the sanitized
        provider body is retained even when parsed text is empty.
        """
        return self.complete_result(
            prompt,
            system=system,
            temperature=temperature,
            max_tokens=max_tokens,
            retries=retries,
        ).text

    def complete_result(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        retries: Optional[int] = None,
    ) -> CompletionResult:
        """Return normalized text and the sanitized provider payload together."""
        temperature = self.spec.temperature if temperature is None else temperature
        omit_temperature = _omit_temperature_for_model(self.spec.model)
        fixed = _fixed_temperature_for_model(self.spec.model)
        if omit_temperature:
            temperature = None  # type: ignore[assignment]
        elif fixed is not None:
            temperature = fixed
        max_tokens = self.spec.max_tokens if max_tokens is None else max_tokens
        max_tokens = max(MIN_COMPLETION_TOKENS, int(max_tokens))
        if _is_reasoning_budget_model(self.spec.model, self.spec.base_url):
            max_tokens = max(max_tokens, MIN_REASONING_COMPLETION_TOKENS)
        if _reasoning_uses_thinking(self.spec.reasoning_effort):
            max_tokens = max(max_tokens, MAP_BUILD_MIN_COMPLETION_TOKENS)
        provider = self.spec.provider

        try:
            from moyo.llm.prompt_log import record_llm_prompt

            record_llm_prompt(
                prompt=prompt,
                system=system,
                provider=provider,
                model=self.spec.model,
                label=self.label,
                temperature=temperature,
                max_tokens=max_tokens,
                meta={"web_search": bool(self.spec.web_search)},
            )
        except Exception:
            logger.debug("prompt log write skipped", exc_info=True)

        try:
            from moyo.llm.testing import is_test_mode
            if provider == "echo" or is_test_mode():
                text = self._echo(prompt, system)
                self._store_provider_record(content=text, raw={"echo": True})
                return CompletionResult(text=text, provider_record=self.last_provider_record())
        except Exception:
            if provider == "echo":
                text = self._echo(prompt, system)
                self._store_provider_record(content=text, raw={"echo": True})
                return CompletionResult(text=text, provider_record=self.last_provider_record())

        if self._client is None:
            raise RuntimeError(self._init_error or f"LLM provider '{provider}' unavailable")

        max_retries = self.spec.max_retries if retries is None else max(0, int(retries))
        attempts = max(1, int(max_retries) + 1)
        policy = self._processing_policy()
        if policy is not None:
            attempts = min(attempts, policy.max_attempts)
        model_override: Optional[str] = None
        if policy is not None and policy.fallback_model and processing_primary_down(self.spec.model):
            model_override = policy.fallback_model
        last_exc: Optional[BaseException] = None
        use_max_completion_tokens = _is_openai_max_completion_tokens_model(self.spec.model)
        self._tls.last_record = None
        for attempt in range(attempts):
            try:
                text = self._complete_once(
                    prompt,
                    system=system,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    use_max_completion_tokens=use_max_completion_tokens,
                    policy=policy,
                    model=model_override,
                )
                record = self.last_provider_record()
                parse_error = None
                if isinstance(record, dict):
                    parse_error = record.get("parse_error")
                    if parse_error is not None:
                        parse_error = str(parse_error)
                return CompletionResult(
                    text=text or "",
                    provider_record=record,
                    parse_error=parse_error,
                )
            except Exception as exc:
                last_exc = exc
                if (
                    not use_max_completion_tokens
                    and provider in ("openai", "custom")
                    and _is_max_tokens_unsupported_error(exc)
                ):
                    logger.warning(
                        "%s rejected max_tokens; retrying with max_completion_tokens",
                        self.label,
                    )
                    use_max_completion_tokens = True
                    continue
                if temperature is not None and _is_fixed_temperature_error(exc):
                    logger.warning(
                        "%s rejected temperature=%s; retrying without temperature",
                        self.label,
                        temperature,
                    )
                    temperature = None  # type: ignore[assignment]
                    omit_temperature = True
                    continue
                forced = _fixed_temperature_for_model(self.spec.model)
                if (
                    forced is not None
                    and temperature is not None
                    and _is_fixed_temperature_error(exc)
                    and temperature != forced
                ):
                    logger.warning(
                        "%s rejected temperature=%s; retrying with temperature=%s",
                        self.label,
                        temperature,
                        forced,
                    )
                    temperature = forced
                    continue
                if attempt + 1 >= attempts or not is_retryable_llm_error(exc):
                    record = self.last_provider_record()
                    if record:
                        return CompletionResult(
                            text="",
                            provider_record=record,
                            parse_error=format_llm_error(exc),
                        )
                    raise
                delay = retry_delay_seconds(exc, attempt)
                if policy is not None and policy.fallback_model and model_override is None:
                    # Same-model retries on a stalled endpoint just wait again.
                    mark_processing_primary_down(self.spec.model)
                    model_override = policy.fallback_model
                    delay = min(delay, 1.0)
                logger.warning(
                    "Transient LLM error from %s (attempt %d/%d); retrying%s in %.1fs: %s",
                    self.label,
                    attempt + 1,
                    attempts,
                    f" on {model_override}" if model_override else "",
                    delay,
                    exc,
                )
                time.sleep(delay)
        assert last_exc is not None
        record = self.last_provider_record()
        if record:
            return CompletionResult(
                text="",
                provider_record=record,
                parse_error=format_llm_error(last_exc),
            )
        raise last_exc

    def _complete_once(
        self,
        prompt: str,
        system: Optional[str],
        temperature: Optional[float],
        max_tokens: int,
        *,
        use_max_completion_tokens: bool = False,
        policy: Any = None,
        model: Optional[str] = None,
    ) -> str:
        provider = self.spec.provider

        if provider == "ollama":
            raw_out = self._client.generate(
                prompt,
                system=system,
                temperature=0.7 if temperature is None else temperature,
                max_tokens=max_tokens,
                num_ctx=self.spec.num_ctx,
            )
            raw_payload: Any = (
                {"text": raw_out} if isinstance(raw_out, str) else raw_out
            )
            return self._text_from_stored_response(
                raw_payload,
                lambda: raw_out if isinstance(raw_out, str) else str(raw_out or ""),
            )

        web_search = bool(self.spec.web_search)

        if provider == "perplexity":
            return self._complete_perplexity(
                prompt,
                system=system,
                max_tokens=max_tokens,
            )

        if web_search and _uses_responses_web_search(provider, self.spec.base_url):
            return self._complete_via_responses(
                prompt,
                system=system,
                temperature=temperature,
                max_tokens=max_tokens,
            )

        if provider in ("openai", "custom"):
            if (
                web_search
                and _is_gemini_model(self.spec.model, self.spec.base_url)
            ):
                return self._complete_gemini_with_web_search(
                    prompt,
                    system=system,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            if (
                web_search
                and _is_moonshot_url(self.spec.base_url)
                and not _is_kimi_k3(self.spec.model)
            ):
                return self._complete_moonshot_with_web_search(
                    prompt,
                    system=system,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    use_max_completion_tokens=use_max_completion_tokens,
                )
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})
            create_kwargs: Dict[str, Any] = {
                "model": model or self.spec.model,
                "messages": messages,
            }
            if (
                use_max_completion_tokens
                or _is_openai_max_completion_tokens_model(self.spec.model)
                or _is_kimi_k3(self.spec.model)
            ):
                create_kwargs["max_completion_tokens"] = max_tokens
            else:
                create_kwargs["max_tokens"] = max_tokens
            if temperature is not None and not _omit_temperature_for_model(self.spec.model):
                create_kwargs["temperature"] = temperature
            create_kwargs.update(
                _openai_create_extras(
                    self.spec.model,
                    self.spec.base_url,
                    web_search=web_search,
                    reasoning_effort=self.spec.reasoning_effort,
                )
            )
            if policy is not None:
                return self._complete_openai_streamed(create_kwargs, policy)
            response = self._client.chat.completions.create(**create_kwargs)

            def _parse_openai() -> str:
                from moyo.llm.content_filter import strip_reasoning_spill

                message = response.choices[0].message if response.choices else None
                content = strip_reasoning_spill(_openai_message_text(message))
                return _with_provider_citations(content, response)

            return self._text_from_stored_response(response, _parse_openai)

        if provider == "anthropic":
            kwargs: Dict[str, Any] = {}
            if system:
                kwargs["system"] = system
            create_kwargs: Dict[str, Any] = {
                "model": _anthropic_api_model_name(self.spec.model),
                "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": prompt}],
                **kwargs,
            }
            create_kwargs.update(
                _anthropic_retrieval_thinking_kwargs(
                    self.spec.model, reasoning_effort=self.spec.reasoning_effort
                )
            )
            if web_search:
                create_kwargs["tools"] = _anthropic_web_search_tools()
            if temperature is not None and not _omit_temperature_for_model(self.spec.model):
                create_kwargs["temperature"] = temperature
            response = self._client.messages.create(**create_kwargs)
            return self._text_from_stored_response(
                response,
                lambda: _anthropic_message_text(response),
            )

        raise RuntimeError(f"unsupported LLM provider: {provider}")

    def _complete_openai_streamed(self, create_kwargs: Dict[str, Any], policy: Any) -> str:
        """Stream a chat completion; fail on ``idle_timeout`` or ``deadline``.

        A non-streamed call shows nothing until the whole reply is done, so a
        stalled request can only fail on the full timeout. Streaming lets the
        read timeout act as a first-token / between-chunk idle timeout.
        """
        from httpx import Timeout

        started = time.monotonic()
        stream = self._client.chat.completions.create(
            **create_kwargs,
            stream=True,
            timeout=Timeout(
                connect=min(30.0, policy.deadline),
                read=policy.idle_timeout,
                write=30.0,
                pool=30.0,
            ),
        )
        parts: List[str] = []
        finish_reason: Optional[str] = None
        usage: Any = None
        response_model = create_kwargs.get("model")
        try:
            for chunk in stream:
                if time.monotonic() - started > policy.deadline:
                    raise TimeoutError(
                        f"Request timed out after {policy.deadline:.0f}s processing deadline."
                    )
                response_model = getattr(chunk, "model", None) or response_model
                chunk_usage = getattr(chunk, "usage", None)
                if chunk_usage is not None:
                    usage = chunk_usage
                for choice in getattr(chunk, "choices", None) or []:
                    delta = getattr(choice, "delta", None)
                    piece = getattr(delta, "content", None) if delta is not None else None
                    if isinstance(piece, str) and piece:
                        parts.append(piece)
                    if getattr(choice, "finish_reason", None):
                        finish_reason = choice.finish_reason
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                close()
        text = "".join(parts)
        if usage is not None and hasattr(usage, "model_dump"):
            usage = usage.model_dump()
        raw = {
            "object": "chat.completion",
            "model": response_model,
            "streamed": True,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": finish_reason,
                }
            ],
            "usage": usage,
        }
        return self._text_from_stored_response(raw, lambda: text)

    def _complete_via_responses(
        self,
        prompt: str,
        *,
        system: Optional[str],
        temperature: Optional[float],
        max_tokens: int,
    ) -> str:
        """OpenAI / xAI Responses API with hosted ``web_search`` enabled."""
        create_kwargs: Dict[str, Any] = {
            "model": self.spec.model,
            "input": prompt,
            "tools": [{"type": "web_search"}],
            "max_output_tokens": max_tokens,
        }
        if system:
            create_kwargs["instructions"] = system
        if temperature is not None and not _omit_temperature_for_model(self.spec.model):
            create_kwargs["temperature"] = temperature
        if _is_openai_max_completion_tokens_model(self.spec.model):
            create_kwargs["reasoning"] = {
                "effort": _normalize_reasoning_effort(self.spec.reasoning_effort)
            }
        responses = getattr(self._client, "responses", None)
        if responses is None or not hasattr(responses, "create"):
            raise RuntimeError(
                f"{self.label} requires the Responses API for web search, but the "
                "SDK client has no responses.create"
            )
        response = responses.create(**create_kwargs)
        return self._text_from_stored_response(
            response,
            lambda: _responses_output_text(response),
        )

    def _complete_perplexity(
        self,
        prompt: str,
        *,
        system: Optional[str],
        max_tokens: int,
    ) -> str:
        """Perplexity Agent API (``POST /v1/agent``) at the spec's effort level.

        ``fast`` is the Sonar / Sonar Pro replacement. Search is part of that
        preset, so this does not send a separate tools array (that would replace
        the preset). The answer is the message text; sources are appended from
        ``search_results`` and citation annotations.
        """
        import httpx

        effort = _perplexity_effort_for_retrieval(
            self.spec.model, self.spec.reasoning_effort
        )
        body: Dict[str, Any] = {
            "effort": effort,
            "input": prompt,
            "max_output_tokens": max_tokens,
            "stream": False,
        }
        if system:
            body["instructions"] = system
        url = _perplexity_agent_url(self.spec.base_url)
        response = httpx.post(
            url,
            headers={
                "Authorization": f"Bearer {self.spec.api_key}",
                "Content-Type": "application/json",
            },
            json=body,
            timeout=self._http_timeout(),
        )
        if response.status_code >= 400:
            raise _HttpStatusError(response.status_code, response.text or "")
        try:
            payload = response.json()
        except Exception as exc:
            raise RuntimeError(
                f"Perplexity agent returned a non-JSON body: {response.text[:300]}"
            ) from exc
        return self._text_from_stored_response(
            payload,
            lambda: _perplexity_agent_text(payload),
        )

    def _complete_gemini_with_web_search(
        self,
        prompt: str,
        *,
        system: Optional[str],
        temperature: Optional[float],
        max_tokens: int,
    ) -> str:
        """Gemini AI Studio generateContent with Google Search grounding.

        The OpenAI-compat endpoint rejects ``web_search_options`` and does not
        accept ``google_search`` tools, so web search must use the native REST
        API.
        """
        import json
        import urllib.error
        import urllib.request

        api_key = _gemini_native_api_key(self.spec)
        if not api_key:
            raise RuntimeError(
                f"{self.label} web search requires GEMINI_API_KEY (or GOOGLE_API_KEY)"
            )

        generation_config = _gemini_generation_config(
            self.spec.model,
            temperature=temperature,
            max_tokens=max_tokens,
            reasoning_effort=self.spec.reasoning_effort,
        )
        body: Dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "tools": [{"google_search": {}}],
            "generationConfig": generation_config,
        }
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}

        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{_gemini_api_model_name(self.spec.model)}:generateContent"
        )

        def _post(payload_body: Dict[str, Any]) -> Dict[str, Any]:
            request = urllib.request.Request(
                url,
                data=json.dumps(payload_body).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": api_key,
                },
                method="POST",
            )
            timeout = max(30, int(getattr(self.spec, "timeout", 0) or 120))
            try:
                with urllib.request.urlopen(request, timeout=timeout) as resp:
                    parsed = json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                detail = ""
                try:
                    detail = exc.read().decode("utf-8", "replace")
                except Exception:
                    detail = ""
                message = detail.strip() or str(exc)
                raise RuntimeError(
                    f"Gemini generateContent web search failed ({exc.code}): {message[:800]}"
                ) from exc
            if not isinstance(parsed, dict):
                raise RuntimeError(f"{self.label} returned a non-object generateContent body")
            return parsed

        try:
            payload = _post(body)
        except RuntimeError as exc:
            if not _gemini_grounding_unsupported(str(exc)):
                raise
            logger.warning("%s Google Search grounding unavailable; retrying without it", self.label)
            fallback = dict(body)
            fallback.pop("tools", None)
            payload = _post(fallback)

        if not isinstance(payload, dict):
            raise RuntimeError(f"{self.label} returned a non-object generateContent body")

        def _parse() -> str:
            from moyo.llm.content_filter import strip_reasoning_spill

            text = strip_reasoning_spill(_text_from_gemini_generate_content(payload))
            return _append_source_lines(text, _citations_from_gemini_generate_content(payload))

        return self._text_from_stored_response(payload, _parse)

    def _moonshot_search_results(self, query: str) -> List[Dict[str, Any]]:
        """Moonshot web search. ``$web_search`` on chat completions was retired."""
        import json
        import urllib.error
        import urllib.request

        text = " ".join((query or "").split())[:400]
        if not text:
            return []
        base = (self.spec.base_url or "https://api.moonshot.ai/v1").rstrip("/")
        request = urllib.request.Request(
            f"{base}/tools/search",
            data=json.dumps({"text_query": text, "limit": 5}).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.spec.api_key or ''}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            logger.warning("Moonshot web search failed; continuing without results: %s", exc)
            return []
        rows = payload.get("search_results") if isinstance(payload, dict) else None
        return [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []

    def _complete_moonshot_with_web_search(
        self,
        prompt: str,
        *,
        system: Optional[str],
        temperature: Optional[float],
        max_tokens: int,
        use_max_completion_tokens: bool,
    ) -> str:
        """Kimi K2: search via ``POST /v1/tools/search``, then answer without builtin tools.

        ``builtin_function.$web_search`` on ``/v1/chat/completions`` returns HTTP 400.
        Kimi K3 does not use this path.
        """
        results = self._moonshot_search_results(prompt)
        context = _format_moonshot_search_context(results)
        user = f"{prompt.rstrip()}\n\n{context}" if context else prompt
        messages: List[Dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})
        create_kwargs: Dict[str, Any] = {
            "model": self.spec.model,
            "messages": messages,
        }
        if (
            use_max_completion_tokens
            or _is_openai_max_completion_tokens_model(self.spec.model)
            or _is_kimi_k3(self.spec.model)
        ):
            create_kwargs["max_completion_tokens"] = max_tokens
        else:
            create_kwargs["max_tokens"] = max_tokens
        if temperature is not None and not _omit_temperature_for_model(self.spec.model):
            create_kwargs["temperature"] = temperature
        create_kwargs.update(
            _openai_create_extras(
                self.spec.model,
                self.spec.base_url,
                web_search=False,
                reasoning_effort=self.spec.reasoning_effort,
            )
        )
        response = self._client.chat.completions.create(**create_kwargs)
        message = response.choices[0].message if response.choices else None
        content = _openai_message_text(message)
        cites = [
            str(row.get("url") or "").strip()
            for row in results
            if str(row.get("url") or "").strip()
        ]
        return self._finish_moonshot_response(
            _append_source_lines(_with_provider_citations(content, response), cites),
            response,
            message,
        )

    def _finish_moonshot_response(
        self,
        text: str,
        response: Any,
        message: Any,
    ) -> str:
        from moyo.llm.content_filter import openai_reasoning_text, strip_reasoning_spill

        content = strip_reasoning_spill(text)
        self._store_provider_record(
            content=content,
            reasoning=openai_reasoning_text(message) or None,
            raw=response,
        )
        return content

    # -- offline stub -------------------------------------------------------
    def _echo(self, prompt: str, system: Optional[str]) -> str:
        """Deterministic offline response.

        Useful for tests and air-gapped smoke runs. When the prompt looks like a
        request for ``N`` reworded variants, it emits a numbered list so the
        exploration pipeline can be exercised without any network access.
        """
        lowered = prompt.lower()
        import re

        match = re.search(r"give me (\d+) different", lowered)
        if match:
            n = int(match.group(1))
            topic = self._extract_quoted(prompt) or "the topic"
            variants = [
                f"{topic} overview and key facts",
                f"detailed explanation of {topic}",
                f"history and background of {topic}",
                f"technical specifics of {topic}",
                f"common questions and answers about {topic}",
                f"authoritative sources on {topic}",
            ]
            return "\n".join(f"{i + 1}. {v}" for i, v in enumerate(variants[:n]))

        return textwrap.dedent(
            f"""\
            [echo:{self.spec.model}] Offline stub response.
            This provider does not contact any network; it returns placeholder
            text so the pipeline can be tested end to end. Query was:
            {prompt.strip()[:500]}"""
        )

    @staticmethod
    def _extract_quoted(text: str) -> Optional[str]:
        import re

        match = re.search(r'"([^"]+)"', text)
        return match.group(1) if match else None
