"""[3c] What the models know, found, and inferred about the topic.

Every finding is tagged with a *knowledge mode*:

- ``recalled``  – stated from the model's own training data (closed-book
  ``recall`` probe, or a normal answer from a model without web search).
- ``retrieved`` – stated only in an answer that used hosted web search.
- ``inferred``  – stated only in the ``infer`` probe, as a reasoned
  conclusion rather than a known fact.

A finding stated by several models takes the strongest mode any of them used
(recalled > retrieved > inferred): if any model knew it from memory, the AIs
"know" it. The per-model split is kept on ``knowledge_by_model``.

The report also gets a consensus profile: how many models stated each
finding, out of the models that answered.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Iterable

from .counts import answering_names, is_majority, model_count

KNOWLEDGE_MODES = ("recalled", "retrieved", "inferred")
MODE_LABELS = {
    "recalled": "Generated without web search",
    "retrieved": "Surfaced with web search",
    "inferred": "Model-generated inference",
}
MODE_RANK = {mode: rank for rank, mode in enumerate(KNOWLEDGE_MODES)}

CONSENSUS_TIERS = ("consensus", "shared", "single")
CONSENSUS_LABELS = {
    "consensus": "Majority agreement (more than half of the models)",
    "shared": "Shared (two or more models)",
    "single": "Single model",
}

# Providers whose answers always come from live search, even when asked not to.
ALWAYS_SEARCH_MARKERS = ("perplexity", "sonar")

_BECAUSE_RE = re.compile(r"(?im)^\s*[-*]?\s*(?:because|premises?|based on)\s*[:：]\s*(.+)$")
_CONFIDENCE_RE = re.compile(r"(?im)^\s*[-*]?\s*confidence\s*[:：]\s*(low|medium|high)\b")


def _norm(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip().lower()


def _model_matches(model: str, wanted: Iterable[str]) -> bool:
    key = _norm(model)
    if not key:
        return False
    for raw in wanted:
        other = _norm(raw)
        if not other:
            continue
        if key == other or other in key or key in other:
            return True
    return False


def always_searches(model: str) -> bool:
    key = _norm(model)
    return any(marker in key for marker in ALWAYS_SEARCH_MARKERS)


def _finding_models(finding: dict[str, Any]) -> list[str]:
    models = finding.get("source_models")
    if isinstance(models, list) and models:
        return [str(m) for m in models if str(m).strip()]
    model = str(finding.get("source_model") or "").strip()
    return [model] if model else []


def _probes_by_model(finding: dict[str, Any]) -> dict[str, set[str]]:
    probes: dict[str, set[str]] = {}
    raw = finding.get("probes_by_model")
    if isinstance(raw, dict):
        for model, strategies in raw.items():
            probes[str(model)] = {
                str(s).strip().lower() for s in (strategies or []) if str(s).strip()
            }
    strategy = str(finding.get("strategy") or "").strip().lower()
    for model in _finding_models(finding):
        bucket = probes.setdefault(model, set())
        if strategy and not raw:
            bucket.add(strategy)
    # Legacy runs (no probe tags) count as a normal answer.
    for model, bucket in probes.items():
        if not bucket:
            bucket.add("original")
    return probes


def model_mode(model: str, probes: set[str], web_search_models: Iterable[str]) -> str:
    """Knowledge mode for one model's statement of a finding."""
    searched = always_searches(model) or _model_matches(model, web_search_models)
    answered = probes - {"infer"}
    if "recall" in probes and not always_searches(model):
        return "recalled"
    if answered:
        return "retrieved" if searched else "recalled"
    return "inferred"


def _has_probe_signal(finding: dict[str, Any]) -> bool:
    return bool(finding.get("probes_by_model")) or bool(str(finding.get("strategy") or "").strip())


def classify_finding(
    finding: dict[str, Any],
    web_search_models: Iterable[str],
    *,
    unknown_without_signal: bool = False,
) -> tuple[str, dict[str, str]]:
    """Knowledge mode for a finding, plus the per-model split.

    A mode already on the finding (e.g. from the MoyoMap scan that produced
    it) is kept when there are no probe tags to re-derive it from. With
    ``unknown_without_signal`` a finding with neither is ``unclassified``
    rather than guessed (map report builds, where search use is unknown).
    """
    wanted = list(web_search_models)
    if not _has_probe_signal(finding):
        prior = str(finding.get("knowledge_mode") or "")
        if prior in MODE_RANK:
            prior_by_model = finding.get("knowledge_by_model")
            return prior, dict(prior_by_model) if isinstance(prior_by_model, dict) else {}
        if unknown_without_signal:
            return "unclassified", {}
    by_model = {
        model: model_mode(model, probes, wanted)
        for model, probes in _probes_by_model(finding).items()
    }
    if not by_model:
        return "recalled", {}
    best = min(by_model.values(), key=lambda mode: MODE_RANK[mode])
    return best, dict(sorted(by_model.items()))


def inference_premises(finding: dict[str, Any], limit: int = 4) -> tuple[list[str], str | None]:
    """Premises and stated confidence from an ``infer`` probe excerpt."""
    excerpt = str(finding.get("raw_excerpt") or "")
    premises: list[str] = []
    match = _BECAUSE_RE.search(excerpt)
    if match:
        for part in re.split(r"[;；]", match.group(1)):
            text = part.strip().strip(".").strip()
            if text and text.lower() not in {p.lower() for p in premises}:
                premises.append(text[:160])
            if len(premises) >= limit:
                break
    conf = _CONFIDENCE_RE.search(excerpt)
    return premises, (conf.group(1).lower() if conf else None)


def consensus_tier(n_models: int, n_answering: int) -> str:
    """``consensus`` needs more than half of the answering models."""
    if is_majority(n_models, n_answering):
        return "consensus"
    if n_models >= 2:
        return "shared"
    return "single"


def build_knowledge_profile(
    report_data: dict[str, Any],
    *,
    web_search_models: Iterable[str] = (),
    probes_enabled: bool | None = None,
    max_inferences: int = 6,
    unknown_without_signal: bool = False,
    aliases: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Tag every finding and write ``report_data["knowledge"]``. Returns the profile."""
    wanted = [str(m) for m in web_search_models if str(m).strip()]
    findings_all = list(report_data.get("findings_all") or report_data.get("findings") or [])
    ranked = list(report_data.get("findings") or [])
    # Display names, so one model prompted in two languages counts once.
    n_answering = len(answering_names(findings_all, aliases))
    answering = list(dict.fromkeys(m for f in findings_all for m in _finding_models(f)))

    def annotate(finding: dict[str, Any]) -> None:
        mode, by_model = classify_finding(
            finding, wanted, unknown_without_signal=unknown_without_signal
        )
        finding["knowledge_mode"] = mode
        finding["knowledge_by_model"] = by_model
        finding["consensus_tier"] = consensus_tier(model_count(finding, aliases), n_answering)
        from .refine import annotate_claim

        annotate_claim(finding)
        if mode == "inferred":
            premises, confidence = inference_premises(finding)
            if premises:
                finding["inference_premises"] = premises
            if confidence:
                finding["inference_confidence"] = confidence

    seen_ids: set[int] = set()
    for finding in findings_all + ranked:
        if id(finding) in seen_ids:
            continue
        seen_ids.add(id(finding))
        annotate(finding)

    rows = ranked or findings_all
    modes = Counter(str(f.get("knowledge_mode")) for f in rows)
    tiers = Counter(str(f.get("consensus_tier")) for f in rows)

    per_model: dict[str, Counter] = {model: Counter() for model in answering}
    for finding in rows:
        for model, mode in (finding.get("knowledge_by_model") or {}).items():
            if mode in MODE_RANK:
                per_model.setdefault(model, Counter())[mode] += 1

    histogram = Counter(model_count(f, aliases) for f in rows)
    used = probes_enabled
    if used is None:
        used = any(
            {"recall", "infer"} & set(strategies or [])
            for f in rows
            for strategies in (f.get("probes_by_model") or {}).values()
        )

    inferences = []
    for finding in rows:
        if finding.get("knowledge_mode") != "inferred":
            continue
        inferences.append(
            {
                "claim_id": finding.get("claim_id"),
                "claim": finding.get("claim") or finding.get("summary"),
                "models": _finding_models(finding),
                "premises": list(finding.get("inference_premises") or []),
                "confidence": finding.get("inference_confidence"),
                "consensus_tier": finding.get("consensus_tier"),
            }
        )
    inferences.sort(
        key=lambda row: (
            -len(row["models"]),
            -len(row["premises"]),
            {"high": 0, "medium": 1, "low": 2}.get(str(row.get("confidence")), 3),
        )
    )

    profile = {
        "probes_used": bool(used),
        "web_search_models": wanted,
        "models_answering": n_answering,
        "modes": {mode: modes.get(mode, 0) for mode in KNOWLEDGE_MODES},
        "unclassified": modes.get("unclassified", 0),
        "mode_labels": dict(MODE_LABELS),
        "consensus": {tier: tiers.get(tier, 0) for tier in CONSENSUS_TIERS},
        "consensus_labels": dict(CONSENSUS_LABELS),
        "agreement_histogram": [
            {"models": k, "claims": histogram[k]} for k in sorted(histogram)
        ],
        "by_model": [
            {
                "model": model,
                **{mode: counts.get(mode, 0) for mode in KNOWLEDGE_MODES},
                "total": sum(counts.values()),
            }
            for model, counts in sorted(
                per_model.items(), key=lambda item: (-sum(item[1].values()), item[0])
            )
        ],
        "inferences": inferences[:max_inferences],
        "total": len(rows),
    }
    report_data["knowledge"] = profile
    return profile


def knowledge_takeaway(profile: dict[str, Any]) -> str:
    """One sentence for the report: how much is known vs found vs inferred."""
    total = int(profile.get("total") or 0)
    if not total:
        return "No findings were extracted, so there is no knowledge profile."
    modes = profile.get("modes") or {}
    known = int(modes.get("recalled") or 0)
    found = int(modes.get("retrieved") or 0)
    inferred = int(modes.get("inferred") or 0)
    consensus = int((profile.get("consensus") or {}).get("consensus") or 0)
    parts = [f"{known} of {total} findings were generated without web search"]
    if found:
        parts.append(f"{found} surfaced only with web search")
    if inferred:
        parts.append(f"{inferred} are model-generated inferences")
    sentence = ", ".join(parts[:-1]) + (" and " if len(parts) > 1 else "") + parts[-1]
    sentence = sentence[0].upper() + sentence[1:] + "."
    if consensus:
        sentence += (
            f" {consensus} finding{'s were' if consensus != 1 else ' was'} stated by more than half of the models,"
            " which shows the claim is widely repeated, not that it is accurate."
        )
    return sentence
