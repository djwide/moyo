"""Cross-provider checkers: a claim is never checked by its own provider.

Every check of a claim (the scan's citation fact-check, map citation support
review, second opinion) must run on a model whose *provider* (model maker) is
not among the providers of the models that stated the claim.

The website mirrors this rule in ``src/lib/crossProviderChecker.ts``. Keep the
two in step: same provider names, same pool env var, same ordering.

Rule ``pick_cross_provider_checker(claim_models, pool, n, seed, load)``:

1. Map each source model (label or retrieval id) to a provider.
2. Candidates are pool entries whose provider is not among those providers.
3. Sort by ``(load[provider] ascending, sha256(seed + provider))``; take ``n``.
4. No candidates means no independent checker (``independence: 'none'``).
5. An unknown source provider (``other``) excludes nothing extra.
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from typing import Iterable, Mapping

PROVIDERS = ("openai", "anthropic", "google", "xai", "deepseek", "mistral", "meta", "other")

CHECKER_MODELS_ENV = "MOYO_CHECKER_MODELS"

# One frontier per provider, from config/retrieval_llms.json (non-optional rows).
DEFAULT_CHECKER_MODELS = (
    "openai:gpt-6.2-astra",
    "anthropic:claude-opus-5.5",
    "custom:gemini-4-hydrogen",
    "custom:grok-4.7",
)

INDEPENDENT = "cross_provider"
NOT_INDEPENDENT = "none"

# "Claude (Anthropic Opus 5) (Spanish)" -> "Claude (Anthropic Opus 5)"
_LANGUAGE_SUFFIX = re.compile(r"^(.*\))\s*\(\s*[A-Z][A-Za-z]+\s*\)\s*$")


@dataclass(frozen=True)
class CheckerModel:
    model: str  # retrieval id, e.g. "anthropic:claude-opus-5.5"
    provider: str

    def as_dict(self) -> dict[str, str]:
        return {"model": self.model, "provider": self.provider}


def normalize_source_label(label: str) -> str:
    """Drop a trailing language tag so per-language runs count as one model."""
    text = " ".join(str(label or "").split())
    match = _LANGUAGE_SUFFIX.match(text)
    return match.group(1).strip() if match else text


def provider_for_model(name: str) -> str:
    """Provider (model maker) for a source model label or retrieval id."""
    lower = normalize_source_label(name).lower()
    if not lower:
        return "other"
    if lower.startswith("openai:") or "openai" in lower or "chatgpt" in lower or re.search(r"\bgpt[-\d]", lower):
        return "openai"
    if lower.startswith("anthropic:") or "anthropic" in lower or "claude" in lower:
        return "anthropic"
    if "gemini" in lower or "gemma" in lower or "google" in lower:
        return "google"
    if "grok" in lower or "xai" in lower or "x.ai" in lower:
        return "xai"
    if "deepseek" in lower:
        return "deepseek"
    if "mistral" in lower:
        return "mistral"
    if "llama" in lower or "meta/" in lower or "meta " in lower or "(meta" in lower or "muse" in lower:
        return "meta"
    return "other"


def claim_providers(models: Iterable[str]) -> set[str]:
    """Providers that stated a claim. ``other`` is dropped (rule 5)."""
    return {p for p in (provider_for_model(m) for m in models or []) if p != "other"}


def checker_pool(raw: str | None = None) -> list[CheckerModel]:
    """Checker pool from ``MOYO_CHECKER_MODELS`` (comma-separated retrieval ids).

    One entry per provider: a later id for a provider already in the pool is
    ignored, so the pool never holds two checkers from the same maker.
    """
    text = raw if raw is not None else os.environ.get(CHECKER_MODELS_ENV, "")
    ids = [part.strip() for part in (text or "").split(",") if part.strip()]
    if not ids:
        ids = list(DEFAULT_CHECKER_MODELS)
    pool: list[CheckerModel] = []
    seen: set[str] = set()
    for model in ids:
        provider = provider_for_model(model)
        if provider in seen:
            continue
        seen.add(provider)
        pool.append(CheckerModel(model=model, provider=provider))
    return pool


def _tiebreak(seed: str, provider: str) -> str:
    return hashlib.sha256(f"{seed}{provider}".encode("utf-8")).hexdigest()


def pick_cross_provider_checker(
    claim_models: Iterable[str],
    pool: list[CheckerModel] | None = None,
    n: int = 1,
    seed: str = "",
    load: Mapping[str, int] | None = None,
) -> list[CheckerModel]:
    """Up to ``n`` checkers from providers that did not state the claim.

    An empty list means no independent checker exists for this claim.
    """
    pool = checker_pool() if pool is None else pool
    excluded = claim_providers(claim_models)
    load = load or {}
    candidates = [entry for entry in pool if entry.provider not in excluded]
    candidates.sort(key=lambda entry: (int(load.get(entry.provider, 0)), _tiebreak(seed, entry.provider)))
    return candidates[: max(0, n)]


def independence_for(checkers: list[CheckerModel]) -> str:
    return INDEPENDENT if checkers else NOT_INDEPENDENT
