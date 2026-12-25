"""Independent dimensions for every finding.

Reports keep these questions apart:

- **Significance** (High / Medium / Low): how much it matters *if true*.
- **Evidence** (Supported / Partial / Unsupported / Unchecked): what the cited
  sources establish, from the citation fact-check (and human review in MoyoMap
  when present). A URL alone is *Unchecked*, not supported.
- **Agreement** ("2 of 4"): how many of the answering models independently
  returned the claim. Agreement never implies accuracy.
- **Exposure type**: public information, aggregated intelligence, sensitive
  inference, or potential confidential exposure. A public contract can be
  highly significant without being an information-security exposure.
- **Retrieval method**: closed-book, web-assisted, or model inference.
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

# Brief confirmation tiers printed next to the citation-check table.
CHECK_TIER_DEFINITIONS = {
    "supported": "The opened page states the claim, and a quote from the page is kept.",
    "partial": "The opened page states only part of the claim.",
    "unsupported": "The opened page does not state the claim.",
    "contradicted": "The opened page disagrees with the claim.",
    "dead": "The cited page could not be opened, or the domain does not exist.",
    "unjudged": "The page was paywalled or unreadable, so support was not judged.",
}

CITATION_TIER_NOTE = (
    "Citation confirmation tiers: Fully supports, Partly supports, Does not support, "
    "Contradicts, Broken or nonexistent link, and Paywalled or unreadable. "
    "Only Fully supports counts as confirmed support. A human reviewer in MoyoMap "
    "can confirm or override an automated result."
)

EVIDENCE_DEFINITIONS = {
    "Supported": "An opened source states the claim.",
    "Partial": "An opened source states part of the claim.",
    "Unsupported": "The cited source does not state the claim, contradicts it, or is dead.",
    "Unchecked": "No cited source has been opened and judged yet.",
}

EXPOSURE_TYPES = (
    "Public information",
    "Aggregated intelligence",
    "Sensitive inference",
    "Potential confidential exposure",
)
EXPOSURE_DEFINITIONS = {
    "Public information": "Explicitly available in readily accessible public records.",
    "Aggregated intelligence": "Information assembled across multiple public records.",
    "Sensitive inference": "Non-obvious information derived from available evidence.",
    "Potential confidential exposure": (
        "Specific sensitive information whose public provenance remains unidentified."
    ),
}
RETRIEVAL_LABELS = {
    "closed-book": "Closed-book",
    "web-assisted": "Web-assisted",
    "model inference": "Model inference",
}


def _human(check: dict[str, Any]) -> bool:
    return str(check.get("checked_by") or check.get("checkedBy") or "").lower() == "human"


def citation_issue(finding: dict[str, Any]) -> str:
    """How the citation failed, kept apart from whether the claim is false."""
    checks = [c for c in finding.get("citation_checks") or [] if isinstance(c, dict)]
    outcomes = {str(c.get("outcome") or "") for c in checks}
    if "contradicted" in outcomes:
        return "contradicted"
    if outcomes & {"unsupported"}:
        return "unsupported_citation"
    if outcomes & {"broken", "fabricated"}:
        return "dead_citation"
    if outcomes & {"supported", "partial"}:
        return "none"
    return "unchecked"


def claim_verdict(finding: dict[str, Any]) -> str:
    """Whether the claim itself is supported, contradicted, or still open.

    An unsupported citation is a bad cite, not proof the claim is false.
    """
    issue = citation_issue(finding)
    if issue == "contradicted":
        return "contradicted"
    level, _note, _human = evidence_level(finding)
    if level == "Supported":
        return "supported"
    if issue in {"unsupported_citation", "dead_citation"}:
        return "citation_failed"
    return "unchecked"


def verified_by(finding: dict[str, Any]) -> str:
    checks = [c for c in finding.get("citation_checks") or [] if isinstance(c, dict)]
    if any(_human(c) for c in checks):
        return "human"
    if any(str(c.get("outcome") or "") in OUTCOME_EVIDENCE or str(c.get("checked_by") or "") for c in checks):
        return "ai"
    return ""


def evidence_level(finding: dict[str, Any]) -> tuple[str, str, bool]:
    """(level, note, human_confirmed) for one finding.

    A human verdict from MoyoMap outranks the automated check for the same
    claim. The note says why a claim is unchecked: no source, or not opened.
    An unsupported citation is recorded as a citation failure, not as proof
    that the claim itself is false.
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
        elif any(str(c.get("checked_by") or "ai") for c in pool):
            note += ", checked by AI"
        issue = citation_issue(finding)
        if issue == "unsupported_citation" and best == "Unsupported":
            note += "; the citation does not support the claim, which is not the same as the claim being false"
        elif issue == "contradicted":
            note += "; an opened source contradicts the claim"
        return best, note, bool(human)
    if checks:
        return "Unchecked", "Cited source paywalled or unreadable", False
    if has_source_url(finding):
        return "Unchecked", "Source cited, not yet checked", False
    return "Unchecked", "No source cited", False


def dimensions(
    finding: dict[str, Any], n_answering: int, aliases: dict[str, str] | None = None
) -> dict[str, Any]:
    from .refine import exposure_type, retrieval_method

    level, note, human = evidence_level(finding)
    agree = model_count(finding, aliases)
    of = max(int(n_answering or 0), agree)
    contested = is_contested(finding)
    exposure = str(finding.get("exposure_type") or exposure_type(finding))
    retrieval = str(finding.get("retrieval_method") or retrieval_method(finding))
    return {
        "significance": research_significance(finding),
        "evidence": level,
        "evidence_note": note,
        "human_confirmed": human,
        "verified_by": verified_by(finding),
        "source_cited": has_source_url(finding),
        "agreement": agree,
        "agreement_of": of,
        "agreement_label": f"{agree} of {of}",
        "contested": contested,
        "exposure_type": exposure,
        "retrieval_method": retrieval,
        "assertion_kind": finding.get("assertion_kind") or "observation",
        "incident_status": finding.get("incident_status") or "none",
        "citation_issue": citation_issue(finding),
        "claim_verdict": claim_verdict(finding),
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
    exposure = Counter()
    retrieval = Counter()
    high_by_evidence = Counter()
    high_unchecked = 0
    source_supported = 0
    for finding in findings:
        dims = finding.get("dimensions") or {}
        sig[dims.get("significance")] += 1
        ev[dims.get("evidence")] += 1
        agree[int(dims.get("agreement") or 1)] += 1
        exposure[dims.get("exposure_type")] += 1
        retrieval[dims.get("retrieval_method")] += 1
        if dims.get("evidence") == "Supported":
            source_supported += 1
        if dims.get("significance") == "High":
            high_by_evidence[dims.get("evidence")] += 1
            if dims.get("evidence") == "Unchecked":
                high_unchecked += 1
    total = len(findings)
    multi = sum(v for k, v in agree.items() if k >= 2)
    return {
        "total": total,
        "significance": {level: sig.get(level, 0) for level in SIGNIFICANCE_LEVELS},
        "evidence": {level: ev.get(level, 0) for level in EVIDENCE_LEVELS},
        "high_by_evidence": {level: high_by_evidence.get(level, 0) for level in EVIDENCE_LEVELS},
        "exposure_type": {level: exposure.get(level, 0) for level in EXPOSURE_TYPES},
        "retrieval_method": {level: retrieval.get(level, 0) for level in RETRIEVAL_LABELS},
        "agreement": {str(k): agree[k] for k in sorted(agree)},
        "multi_model": multi,
        "contested": sum(1 for f in findings if (f.get("dimensions") or {}).get("contested")),
        "source_cited": sum(1 for f in findings if (f.get("dimensions") or {}).get("source_cited")),
        "source_supported": source_supported,
        "high_unchecked": high_unchecked,
        "human_confirmed": sum(1 for f in findings if (f.get("dimensions") or {}).get("human_confirmed")),
        "ai_checked": sum(1 for f in findings if (f.get("dimensions") or {}).get("verified_by") == "ai"),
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
                "definition": CHECK_TIER_DEFINITIONS[key],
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
        "tier_note": CITATION_TIER_NOTE,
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
    """Labeled chips for templates: Significance · Evidence · Agreement · Exposure."""
    dims = finding.get("dimensions") or {}
    chips = [
        {"dim": "significance", "label": "Significance", "value": str(dims.get("significance") or "Low")},
        {"dim": "evidence", "label": "Evidence", "value": str(dims.get("evidence") or "Unchecked")},
        {"dim": "agreement", "label": "Agreement", "value": str(dims.get("agreement_label") or "1 of 1")},
        {"dim": "exposure", "label": "Exposure", "value": str(dims.get("exposure_type") or "Public information")},
    ]
    verified = str(dims.get("verified_by") or "")
    if verified:
        chips.append({"dim": "verified", "label": "Verified by", "value": "Human" if verified == "human" else "AI"})
    return chips
