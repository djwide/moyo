"""One definition for every figure a report prints more than once.

Every page, chart, and export counts through this module. When two pages each
had their own rule for "source-linked" or "stated by two models", one report
printed 170 and 171 for the same thing. The definitions:

- **Cites a source**: the finding carries a source URL. Contested findings
  count too; "contested" is a separate flag, not an evidence level.
- **Models that returned it**: distinct models by display name. One model
  prompted in two languages is one model. A stored corroboration number is
  used only when the finding does not list its models.
- **Majority agreement**: more than half of the answering models. Two of four
  is not a majority.
- **Citation support rate**: fully supporting ÷ judged. Pages nobody could
  read (paywalled, unreadable) are not judged and are reported apart.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Mapping, Sequence

from .provenance import has_source_url, research_significance

SUPPORTED = ("supported",)
PARTIAL = ("partial",)
FAILED = ("unsupported", "contradicted", "broken", "fabricated")
JUDGED = SUPPORTED + PARTIAL + FAILED
UNJUDGED = ("blocked", "unreadable")


# --------------------------------------------------------------------------
# Models and agreement
# --------------------------------------------------------------------------


def models_of(finding: Mapping[str, Any], aliases: Mapping[str, str] | None = None) -> list[str]:
    """Distinct display names of the models that returned a finding."""
    from graphics.style import raw_finding_models, short_model_name

    names = (short_model_name(raw, dict(aliases or {})) for raw in raw_finding_models(dict(finding)))
    return [name for name in dict.fromkeys(names) if name and name != "unknown"]


def model_count(finding: Mapping[str, Any], aliases: Mapping[str, str] | None = None) -> int:
    names = models_of(finding, aliases)
    if finding.get("source_models"):
        return max(1, len(names))
    # Only the representative model was stored; the corroboration number is
    # then the only record of the others.
    try:
        stated = int(finding.get("corroboration") or 1)
    except (TypeError, ValueError):
        stated = 1
    return max(1, stated, len(names))


def answering_names(
    findings: Iterable[Mapping[str, Any]], aliases: Mapping[str, str] | None = None
) -> list[str]:
    return list(dict.fromkeys(name for f in findings for name in models_of(f, aliases)))


def majority_min(n_answering: int) -> int:
    """Smallest number of models that is more than half, and at least two."""
    return max(2, int(n_answering or 0) // 2 + 1)


def is_majority(n_models: int, n_answering: int) -> bool:
    return n_answering >= 2 and n_models >= majority_min(n_answering)


# --------------------------------------------------------------------------
# Findings
# --------------------------------------------------------------------------


def is_contested(finding: Mapping[str, Any]) -> bool:
    return str(finding.get("status") or "").strip().upper() == "CONTESTED"


def tally(
    findings: Sequence[Mapping[str, Any]], aliases: Mapping[str, str] | None = None
) -> dict[str, int]:
    """The headline counts of a report, once."""
    high = [f for f in findings if research_significance(dict(f)) == "High"]
    return {
        "findings": len(findings),
        "high": len(high),
        "source_cited": sum(1 for f in findings if has_source_url(dict(f))),
        "multi_model": sum(1 for f in findings if model_count(f, aliases) >= 2),
        # Findings that name no model cannot be drawn by model, so they are left out.
        "high_single_model": sum(1 for f in high if models_of(f, aliases) and model_count(f, aliases) < 2),
        "contested": sum(1 for f in findings if is_contested(f)),
        "contested_cited": sum(1 for f in findings if is_contested(f) and has_source_url(dict(f))),
    }


# --------------------------------------------------------------------------
# Citation checks
# --------------------------------------------------------------------------


def pct(part: int, whole: int) -> int:
    return round(100 * part / whole) if whole else 0


def citation_rate(outcomes: Mapping[str, Any]) -> dict[str, Any]:
    """Counts and support rate for one set of citation outcomes."""

    def total(keys: Iterable[str]) -> int:
        return sum(int(outcomes.get(k) or 0) for k in keys)

    supported, judged = total(SUPPORTED), total(JUDGED)
    return {
        "supported": supported,
        "partial": total(PARTIAL),
        "failed": total(FAILED),
        "judged": judged,
        "unjudged": total(UNJUDGED),
        "supported_pct": pct(supported, judged) if judged else None,
        "label": f"{supported} of {judged} ({pct(supported, judged)}%)" if judged else "none judged",
    }


# --------------------------------------------------------------------------
# Claim references
# --------------------------------------------------------------------------

# ``C0042`` is an extraction id. Pages print cluster ids (``CL028``). Live map
# claims have their own C numbers, always written "map claim C0004".
_REF = r"C\d{3,6}"
_REF_RE = re.compile(rf"(?<!map claim )(?<![\w/=#-])({_REF})(?![\w-])")
_LIST_RE = re.compile(r"(?:CL\d+|C\d{3,6})(?:\s*(?:,|;|and|&)\s*(?:CL\d+|C\d{3,6}))+")


def normalize_refs(text: str, id_map: Mapping[str, str]) -> str:
    """Rewrite extraction ids in prose to the ids the inventory prints.

    An id the run does not contain was invented by the writing model, so it is
    removed together with the brackets around it.
    """
    if not text or not _REF_RE.search(text):
        return text
    marker = "\x00"
    out = _REF_RE.sub(lambda m: id_map.get(m.group(1)) or marker, text)

    def one_list(match: re.Match[str]) -> str:
        ids = list(dict.fromkeys(re.findall(r"CL\d+|C\d{3,6}", match.group(0))))
        return ", ".join(ids)

    out = re.sub(rf"\s*(?:,|;|and|&)\s*{marker}", "", out)
    out = re.sub(rf"{marker}\s*(?:,|;|and|&)\s*", "", out)
    out = re.sub(rf"\s*[(\[]\s*(?:claims?|findings?|see)?\s*{marker}\s*[)\]]", "", out, flags=re.I)
    out = re.sub(rf"\s*(?:claims?|findings?)?\s*{marker}", "", out, flags=re.I)
    return _LIST_RE.sub(one_list, out).strip()


# Fields that hold ids or a model's or source's own words. Never rewritten.
VERBATIM_KEYS = frozenset(
    {
        "claim_id", "claim_ids", "cluster_id", "merged_from", "representative_id", "leads", "raw_excerpt",
        "excerpt", "quote", "url", "href", "citations", "id", "nodeId", "number", "claimNumber",
    }
)


def normalize_refs_deep(value: Any, id_map: Mapping[str, str]) -> Any:
    if isinstance(value, str):
        return normalize_refs(value, id_map)
    if isinstance(value, list):
        return [normalize_refs_deep(v, id_map) for v in value]
    if isinstance(value, dict):
        return {
            k: (
                {cid: normalize_refs_deep(row, id_map) for cid, row in v.items()}
                if k == "leads" and isinstance(v, dict)
                else v
                if k in VERBATIM_KEYS
                else normalize_refs_deep(v, id_map)
            )
            for k, v in value.items()
        }
    return value
