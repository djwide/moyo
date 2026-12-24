"""Three independent dimensions for every finding: significance, evidence, agreement.

The old single evidence ladder (source-linked → cross-model → single-model →
contested) mixed two questions: did the model name a source, and how many
models said it. Reports now keep three dimensions apart:

- **Significance** (High / Medium / Low): how much it matters *if true*.
- **Evidence** (Supported / Partial / Unsupported / Unchecked): what the cited
  sources establish, from the citation fact-check (and human review in MoyoMap
  when present). A URL alone is *Unchecked*, not supported.
- **Agreement** ("2 of 4"): how many of the answering models independently
  returned the claim. Agreement never implies accuracy.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable

from .counts import answering_names, citation_rate, is_contested, model_count, pct
from .provenance import has_source_url, research_significance

SIGNIFICANCE_LEVELS = ("High", "Medium", "Low")
EVIDENCE_LEVELS = ("Supported", "Partial", "Unsupported", "Unchecked")

# Citation-check outcomes → evidence level. Paywalled / unreadable pages were
# opened but not judged, so they leave the claim unchecked.
OUTCOME_EVIDENCE = {
    "supported": "Supported",
    "partial": "Partial",
    "unsupported": "Unsupported",
    "contradicted": "Unsupported",
    "broken": "Unsupported",
    "fabricated": "Unsupported",
}
# Best citation wins when one claim has several checked sources.
_EVIDENCE_RANK = {level: rank for rank, level in enumerate(EVIDENCE_LEVELS)}

# Report categories for citation checks (counts table on the evidence page).
CHECK_CATEGORIES = (
    ("supported", "Fully supports", ("supported",)),
    ("partial", "Partly supports", ("partial",)),
    ("unsupported", "Does not support", ("unsupported",)),
    ("contradicted", "Contradicts", ("contradicted",)),
    ("dead", "Broken or nonexistent link", ("broken", "fabricated")),
    ("unjudged", "Paywalled or unreadable (not judged)", ("blocked", "unreadable")),
)

EVIDENCE_DEFINITIONS = {
    "Supported": "An opened source states the claim.",
    "Partial": "An opened source states part of the claim.",
    "Unsupported": "The cited source does not state the claim, contradicts it, or is dead.",
    "Unchecked": "No cited source has been opened and judged yet.",
}


def _human(check: dict[str, Any]) -> bool:
    return str(check.get("checked_by") or check.get("checkedBy") or "").lower() == "human"


def evidence_level(finding: dict[str, Any]) -> tuple[str, str, bool]:
    """(level, note, human_confirmed) for one finding.

    A human verdict from MoyoMap outranks the automated check for the same
    claim. The note says why a claim is unchecked: no source, or not opened.
    """
    checks = [c for c in finding.get("citation_checks") or [] if isinstance(c, dict)]
    human = [c for c in checks if _human(c)]
    pool = human or checks
    levels = [OUTCOME_EVIDENCE[o] for o in (str(c.get("outcome") or "") for c in pool) if o in OUTCOME_EVIDENCE]
    if levels:
        best = min(levels, key=lambda level: _EVIDENCE_RANK[level])
        judged = len(levels)
        note = f"{judged} cited source{'s' if judged != 1 else ''} checked"
        if human:
            note += ", confirmed by a human reviewer"
        return best, note, bool(human)
    if checks:
        return "Unchecked", "Cited source paywalled or unreadable", False
    if has_source_url(finding):
        return "Unchecked", "Source cited, not yet checked", False
    return "Unchecked", "No source cited", False


def dimensions(
    finding: dict[str, Any], n_answering: int, aliases: dict[str, str] | None = None
) -> dict[str, Any]:
    level, note, human = evidence_level(finding)
    agree = model_count(finding, aliases)
    of = max(int(n_answering or 0), agree)
    contested = is_contested(finding)
    return {
        "significance": research_significance(finding),
        "evidence": level,
        "evidence_note": note,
        "human_confirmed": human,
        "source_cited": has_source_url(finding),
        "agreement": agree,
        "agreement_of": of,
        "agreement_label": f"{agree} of {of}",
        "contested": contested,
    }


def annotate_dimensions(
    findings: Iterable[dict[str, Any]], n_answering: int, aliases: dict[str, str] | None = None
) -> None:
    for finding in findings:
        finding["dimensions"] = dimensions(finding, n_answering, aliases)


def answering_models(findings: Iterable[dict[str, Any]], aliases: dict[str, str] | None = None) -> int:
    return len(answering_names(findings, aliases))


def dimension_profile(findings: list[dict[str, Any]]) -> dict[str, Any]:
    """Counts per level on each dimension, plus the cross-tab the reports use."""
    sig = Counter()
    ev = Counter()
    agree = Counter()
    high_by_evidence = Counter()
    for finding in findings:
        dims = finding.get("dimensions") or {}
        sig[dims.get("significance")] += 1
        ev[dims.get("evidence")] += 1
        agree[int(dims.get("agreement") or 1)] += 1
        if dims.get("significance") == "High":
            high_by_evidence[dims.get("evidence")] += 1
    total = len(findings)
    multi = sum(v for k, v in agree.items() if k >= 2)
    return {
        "total": total,
        "significance": {level: sig.get(level, 0) for level in SIGNIFICANCE_LEVELS},
        "evidence": {level: ev.get(level, 0) for level in EVIDENCE_LEVELS},
        "high_by_evidence": {level: high_by_evidence.get(level, 0) for level in EVIDENCE_LEVELS},
        "agreement": {str(k): agree[k] for k in sorted(agree)},
        "multi_model": multi,
        "contested": sum(1 for f in findings if (f.get("dimensions") or {}).get("contested")),
        "source_cited": sum(1 for f in findings if (f.get("dimensions") or {}).get("source_cited")),
        "human_confirmed": sum(1 for f in findings if (f.get("dimensions") or {}).get("human_confirmed")),
    }


def citation_check_summary(fact: dict[str, Any] | None) -> dict[str, Any] | None:
    """Selected-citation check results in report categories, with shares.

    These are the checks we ran (highest-ranked findings first, up to the
    budget), not a verification rate for every claim in the corpus.
    """
    fact = fact or {}
    checks = [row for row in fact.get("checks") or [] if isinstance(row, dict)]
    total = len(checks) or int(fact.get("checked") or 0)
    if not total:
        return None
    totals = dict(fact.get("totals") or {})
    if checks:
        totals = Counter(str(row.get("outcome") or "") for row in checks)
    rate = citation_rate(totals)
    judged = rate["judged"]
    rows = []
    for key, label, members in CHECK_CATEGORIES:
        count = sum(int(totals.get(m) or 0) for m in members)
        rows.append(
            {
                "key": key,
                "label": label,
                "count": count,
                # Share of judged checks. Unread pages have no share.
                "pct": pct(count, judged) if key != "unjudged" else None,
            }
        )
    human = sum(1 for row in checks if _human(row))
    claims = len({str(row.get("claim_id") or row.get("claim") or "") for row in checks}) if checks else None
    supported = rows[0]["count"]
    return {
        "checked": total,
        "claims": claims,
        "budget": fact.get("budget"),
        "rows": rows,
        "supported": supported,
        "judged": judged,
        "unjudged": rate["unjudged"],
        "supported_pct": rate["supported_pct"] or 0,
        "human_confirmed": human,
        "headline": (
            f"{supported} of {judged} citations we could judge ({rate['supported_pct']}%) fully "
            "support the claim they were cited for."
            if judged
            else f"None of the {total} cited sources we opened could be read and judged."
        ),
        "scope_note": (
            "These are selected citation checks on the highest-ranked findings, "
            "not a verification rate for every finding in the report."
            + (
                f" {total} citations were checked; {rate['unjudged']} could not be read (paywalled or "
                "unreadable) and are left out of the percentages."
                if rate["unjudged"]
                else ""
            )
            + (
                f" {human} {'check was' if human == 1 else 'checks were'} confirmed by a human reviewer."
                if human
                else " No check has been confirmed by a human reviewer yet."
            )
        ),
    }


def dims_chips(finding: dict[str, Any]) -> list[dict[str, str]]:
    """Three labeled chips for templates: Significance · Evidence · Agreement."""
    dims = finding.get("dimensions") or {}
    return [
        {"dim": "significance", "label": "Significance", "value": str(dims.get("significance") or "Low")},
        {"dim": "evidence", "label": "Evidence", "value": str(dims.get("evidence") or "Unchecked")},
        {"dim": "agreement", "label": "Agreement", "value": str(dims.get("agreement_label") or "1 of 1")},
    ]
