"""Default-LLM resolution and the retrieval-LLM registry.

This module is the single place moyo decides *which* LLM is the "default" and
*which* LLMs to fan a query out to during public exploration.

``config/retrieval_llms.json`` is the catalog source of truth. MoyoMap menus
and chat specs are generated from that file (``npm run models:catalog``).

Hot-swapping the default model across moyo:

- Persistent: set ``MOYO_LLM_PROVIDER`` / ``MOYO_LLM_MODEL`` /
  ``MOYO_LLM_API_KEY`` / ``MOYO_LLM_BASE_URL`` (env or ``.env``).
- Runtime / in-process: call :func:`set_default_llm`.

Configuring the retrieval LLMs (the closed/open/local models a query is sent
to), in order of precedence:

1. ``MOYO_RETRIEVAL_LLMS`` env var holding a JSON list of specs.
2. A JSON file at ``MOYO_RETRIEVAL_LLMS_FILE`` (default
   ``config/retrieval_llms.json``) with either a top-level list or a
   ``{"retrieval_llms": [...]}`` object.
3. Fallback: just the default LLM.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import replace
from pathlib import Path
from typing import List, Optional, Set, Union

from moyo.llm.client import (
    LLMClient,
    LLMSpec,
    MAP_BUILD_MIN_COMPLETION_TOKENS,
    apply_retrieval_timeout,
    _normalize_reasoning_effort,
)

logger = logging.getLogger(__name__)

_DEFAULT_RETRIEVAL_CONFIG = "config/retrieval_llms.json"

# In-process override for the default LLM (highest precedence).
_default_override: Optional[LLMSpec] = None


def default_spec() -> LLMSpec:
    """Resolve the current default LLM spec.

    Precedence: runtime override (:func:`set_default_llm`) > ``--test`` /
    ``MOYO_TEST_MODE`` (echo) > ``MOYO_LLM_*`` settings / ``.env`` > field
    defaults.
    """
    if _default_override is not None:
        return _default_override

    try:
        from moyo.llm.testing import is_test_mode, test_llm_spec
        if is_test_mode():
            return test_llm_spec()
    except Exception:
        pass

    try:
        from moyo.config.settings import get_settings

        llm = get_settings().llm
        return LLMSpec(
            provider=llm.provider,
            model=llm.model,
            api_key=llm.api_key,
            base_url=getattr(llm, "base_url", None),
            temperature=llm.temperature,
            max_tokens=llm.max_tokens,
            timeout=llm.timeout,
        )
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Falling back to echo default LLM (%s)", exc)
        return LLMSpec(provider="echo")


def get_default_llm() -> LLMClient:
    """Return an :class:`LLMClient` for the current default LLM."""
    return LLMClient(default_spec())


def set_default_llm(spec: Union[LLMSpec, dict, None]) -> None:
    """Hot-swap the process-wide default LLM.

    Pass ``None`` to clear the override and fall back to settings/env.
    """
    global _default_override
    if spec is None:
        _default_override = None
    elif isinstance(spec, LLMSpec):
        _default_override = spec
    else:
        _default_override = LLMSpec.from_dict(spec)


def _load_retrieval_entries() -> List[dict]:
    raw = os.environ.get("MOYO_RETRIEVAL_LLMS")
    if raw:
        try:
            parsed = json.loads(raw)
            entries = parsed.get("retrieval_llms", []) if isinstance(parsed, dict) else parsed
            if isinstance(entries, list) and entries:
                return [d for d in entries if isinstance(d, dict)]
        except Exception as exc:
            logger.warning("Ignoring invalid MOYO_RETRIEVAL_LLMS: %s", exc)

    path = Path(os.environ.get("MOYO_RETRIEVAL_LLMS_FILE", _DEFAULT_RETRIEVAL_CONFIG))
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            entries = data.get("retrieval_llms", []) if isinstance(data, dict) else data
            if isinstance(entries, list) and entries:
                return [d for d in entries if isinstance(d, dict)]
        except Exception as exc:
            logger.warning("Ignoring invalid retrieval-LLM config %s: %s", path, exc)

    return []


def _load_retrieval_specs(*, include_optional: bool = False) -> List[LLMSpec]:
    entries = _load_retrieval_entries()
    specs: List[LLMSpec] = []
    for data in entries:
        if data.get("optional") and not include_optional:
            continue
        try:
            specs.append(LLMSpec.from_dict(data))
        except Exception as exc:
            logger.warning("Ignoring invalid retrieval LLM spec %s: %s", data.get("model"), exc)
    return specs or [default_spec()]


def get_retrieval_specs(*, include_optional: bool = False) -> List[LLMSpec]:
    """Return the configured retrieval-LLM specs (see module docstring).

    Local Ollama is intentionally excluded: it is used for prompt rewording
    and report clustering, not as a ``moyo-gather explore`` retrieval target.
    Optional storefront extras are omitted unless ``include_optional`` is true
    (used when an order names specific extra model ids).
    """
    try:
        from moyo.llm.testing import is_test_mode, test_llm_spec
        if is_test_mode():
            return [test_llm_spec()]
    except Exception:
        pass
    specs = _load_retrieval_specs(include_optional=include_optional)
    kept: List[LLMSpec] = []
    for spec in specs:
        provider = (spec.provider or "").lower()
        if provider == "ollama":
            logger.info(
                "Skipping local Ollama retrieval LLM %s (not used for explore fan-out)",
                spec.label or spec.model,
            )
            continue
        kept.append(spec)
    return kept if kept else specs


def retrieval_model_id(spec: LLMSpec) -> str:
    """Stable id for storefront / order filtering (``provider:model``)."""
    provider = (spec.provider or "echo").strip().lower()
    model = (spec.model or "").strip()
    return f"{provider}:{model}"


# A MoyoMap names one OpenAI frontier. Astra is the default. Sol stays Sol when
# an order asks for it. Either one falls back to Claude, never the scan list.
OPENAI_ASTRA_MODEL_ID = "openai:gpt-6.2-astra"
OPENAI_ASTRA_MODEL = "gpt-6.2-astra"
OPENAI_SOL_MODEL_ID = "openai:gpt-6.2-sol"
OPENAI_SOL_MODEL = "gpt-6.2-sol"
# Single stand-in when the requested OpenAI frontier cannot be called.
CLAUDE_FRONTIER_MODEL_ID = "anthropic:claude-opus-5.5"
CLAUDE_FRONTIER_MODEL = "claude-opus-5.5"
_OPENAI_SOL_IDS = {
    OPENAI_SOL_MODEL_ID,
    "openai:gpt-5.6-sol",
}
_CLAUDE_FRONTIER_IDS = {
    CLAUDE_FRONTIER_MODEL_ID,
    "anthropic:claude-opus-5",
}


def _spec_has_auth(spec: LLMSpec) -> bool:
    from moyo.llm.client import llm_spec_has_auth

    return llm_spec_has_auth(spec)


def requested_openai_frontier_model(model_ids: Optional[List[str]]) -> Optional[str]:
    """Model name when the run asked for only Astra or only Sol. Otherwise None."""
    wanted = {str(x).strip() for x in (model_ids or []) if str(x).strip()}
    if len(wanted) != 1:
        return None
    only = next(iter(wanted))
    lowered = only.lower()
    if only == OPENAI_ASTRA_MODEL_ID or "gpt-6.2-astra" in lowered or lowered in {
        "chatgpt (openai gpt-6.2-astra)",
        "gpt-6.2 astra",
    }:
        return OPENAI_ASTRA_MODEL
    if only in _OPENAI_SOL_IDS or "gpt-6.2-sol" in lowered or lowered in {
        "chatgpt (openai gpt-6.2-sol)",
        "gpt-6.2 sol",
    }:
        return OPENAI_SOL_MODEL
    return None


def is_single_openai_frontier_request(model_ids: Optional[List[str]]) -> bool:
    """True when a MoyoMap run asked only for Astra or only for Sol."""
    return requested_openai_frontier_model(model_ids) is not None


def _is_single_claude_frontier_request(wanted: Set[str]) -> bool:
    if len(wanted) != 1:
        return False
    only = next(iter(wanted))
    if only in _CLAUDE_FRONTIER_IDS:
        return True
    lowered = only.lower()
    return "claude-opus-5.5" in lowered or lowered in {
        "claude (anthropic opus 5.5)",
        "claude opus 5.5",
    }


def _openai_frontier_spec(catalog: List[LLMSpec], model_name: str) -> Optional[LLMSpec]:
    for spec in catalog:
        if (spec.provider or "").lower() == "openai" and (spec.model or "").strip() == model_name:
            return spec
    default = default_spec()
    if (default.provider or "").lower() == "openai" and (default.model or "").strip() == model_name:
        return default
    return None


def _claude_frontier_spec(catalog: List[LLMSpec]) -> LLMSpec:
    preferred = (CLAUDE_FRONTIER_MODEL, "claude-fable-5.2", "claude-opus-5")
    by_model = {
        (spec.model or "").strip(): spec
        for spec in catalog
        if (spec.provider or "").lower() == "anthropic"
    }
    for model in preferred:
        spec = by_model.get(model)
        if spec is not None and _spec_has_auth(spec):
            return spec
    for model in preferred:
        spec = by_model.get(model)
        if spec is not None:
            return spec
    return LLMSpec(
        provider="anthropic",
        model=CLAUDE_FRONTIER_MODEL,
        label="Claude (Anthropic Opus 5.5)",
        max_tokens=8192,
        timeout=240,
    )


def single_frontier_specs(wanted: Set[str], catalog: List[LLMSpec]) -> Optional[List[LLMSpec]]:
    """One model for a desk / default MoyoMap scan.

    The requested OpenAI frontier (Astra or Sol) when that endpoint can
    authenticate. Otherwise one Claude frontier model — never the scan list.
    """
    model_name = requested_openai_frontier_model(list(wanted))
    if model_name is not None:
        openai = _openai_frontier_spec(catalog, model_name)
        if openai is not None and _spec_has_auth(openai):
            return [openai]
        claude = _claude_frontier_spec(catalog)
        logger.warning(
            "OpenAI frontier %s is not available; building this MoyoMap with %s",
            model_name,
            claude.label or claude.model,
        )
        return [claude]
    if _is_single_claude_frontier_request(wanted):
        return [_claude_frontier_spec(catalog)]
    return None


def get_retrieval_llms(
    model_ids: Optional[List[str]] = None,
    *,
    timeout: Optional[int] = None,
    max_retries: Optional[int] = None,
    web_search_model_ids: Optional[Set[str]] = None,
    require_match: bool = False,
    reasoning_effort: str = "high",
) -> List[LLMClient]:
    """Return an :class:`LLMClient` for each configured retrieval LLM.

    When ``model_ids`` is set, only specs whose :func:`retrieval_model_id`
    or label appears in that list are included (order preserved), including
    optional extras. Unknown ids are ignored. If nothing matches, falls back
    to the default (non-optional) configured set unless ``require_match``.

    ``reasoning_effort`` is ``high`` for Moyo Scan and ``medium`` for MoyoMap
    builds. Maps never send ``fast``. It does not change which models are selected.

    A request for only Astra (``openai:gpt-6.2-astra``) or only Sol
    (``openai:gpt-6.2-sol``) stays that one model when it can authenticate,
    otherwise Claude frontier. It does not expand to the default retrieval list.

    ``web_search_model_ids`` lists retrieval ids that should use hosted web
    search (300s timeout, or higher when ``timeout`` is set). Reasoning-budget
    models use 240s. Others use 120s. Pass ``timeout`` (e.g. admin model
    reruns at 480s) to raise the per-call floor. The same per-model caps apply
    to Exposure Data, Snapshot, and Basis unless overridden. ``max_retries``
    overrides each spec.
    """
    wanted = {str(x).strip() for x in (model_ids or []) if str(x).strip()}
    web_search_wanted = {str(x).strip() for x in (web_search_model_ids or set()) if str(x).strip()}
    specs = get_retrieval_specs(include_optional=bool(wanted))
    if wanted:
        filtered = [
            spec
            for spec in specs
            if retrieval_model_id(spec) in wanted or (spec.label or "").strip() in wanted
        ]
        single = single_frontier_specs(wanted, specs)
        if single is not None:
            filtered = single
            if wanted & web_search_wanted:
                web_search_wanted.add(retrieval_model_id(single[0]))
        elif not filtered:
            if require_match:
                raise ValueError(
                    "No retrieval LLMs matched " + ", ".join(sorted(wanted))
                )
            logger.warning(
                "No retrieval LLMs matched model_ids=%s; using default configured set",
                sorted(wanted),
            )
            filtered = get_retrieval_specs(include_optional=False)
        specs = filtered
    clients: List[LLMClient] = []
    for spec in specs:
        # Retrieval Gemini stays on AI Studio. Vertex
        # is used for extract / cluster / synthesize, not this fan-out.
        model_id = retrieval_model_id(spec)
        use_web_search = model_id in web_search_wanted
        effort = _normalize_reasoning_effort(reasoning_effort)
        max_tokens = int(spec.max_tokens or 0)
        if effort in {"medium", "high"}:
            max_tokens = max(max_tokens, MAP_BUILD_MIN_COMPLETION_TOKENS)
        spec = replace(
            spec,
            web_search=use_web_search,
            reasoning_effort=effort,
            max_tokens=max_tokens or spec.max_tokens,
            timeout=apply_retrieval_timeout(
                spec, timeout, web_search=use_web_search
            ),
        )
        if max_retries is not None:
            spec = replace(spec, max_retries=max(0, int(max_retries)))
        clients.append(LLMClient(spec))
    return clients


def prefer_reachable_frontier(
    clients: List[LLMClient],
    model_ids: Optional[List[str]],
    *,
    web_search_model_ids: Optional[Set[str]] = None,
    timeout: Optional[int] = None,
    max_retries: Optional[int] = None,
    reasoning_effort: str = "high",
) -> List[LLMClient]:
    """If the only selected model is frontier ChatGPT and it does not answer, use Claude.

    Skipped in test mode so offline runs are not probed. A configured key is not
    enough: the provider must accept a one-token call.
    """
    model_name = requested_openai_frontier_model(model_ids)
    if model_name is None:
        return clients
    if len(clients) != 1 or (clients[0].spec.model or "").strip() != model_name:
        return clients
    try:
        from moyo.llm.testing import is_test_mode

        if is_test_mode():
            return clients
    except Exception:
        pass
    if os.environ.get("MOYO_CLOUD_TEST", "").strip().lower() in {"1", "true", "yes"}:
        return clients
    from moyo.publicside.gatherpublicsources.explorer import probe_llm

    status = probe_llm(clients[0], use_cache=True)
    if status.status == "ok":
        return clients
    logger.warning(
        "OpenAI frontier did not answer (%s); building this MoyoMap with Claude frontier",
        status.reason or status.status,
    )
    web = {str(x).strip() for x in (web_search_model_ids or set()) if str(x).strip()}
    if web:
        web.add(CLAUDE_FRONTIER_MODEL_ID)
    return get_retrieval_llms(
        [CLAUDE_FRONTIER_MODEL_ID],
        timeout=timeout,
        max_retries=max_retries,
        web_search_model_ids=web,
        reasoning_effort=reasoning_effort,
    )
