"""Client-facing section content built on the three dimensions.

Merged into the content document by :func:`pipeline.content.build_content_doc`:

- executive summary in five blocks (principal / critical / discoveries / quality / actions)
- five to eight analyzed priority leads (implications, missing evidence, action, link)
- one-page evidence and source quality summary with citation-check categories
- verification plan as specific investigation tasks by area
- knowledge-map theme table
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Mapping, Sequence

from .analysis import IMPLICATIONS, lead_analysis
from .dimensions import EVIDENCE_DEFINITIONS, EVIDENCE_LEVELS, dims_chips
from .provenance import claim_tokens
from .textclean import plain_text
from .verification import area_label, classify_area, verification_action

_SIG = {"High": 0, "Medium": 1, "Low": 2}
_EV = {"Supported": 0, "Partial": 1, "Unchecked": 2, "Unsupported": 3}


def _pct(part: int, whole: int) -> int:
    return round(100 * part / whole) if whole else 0


def _clip(text: Any, n: int = 160) -> str:
    words = " ".join(str(text or "").split())
    return words if len(words) <= n else words[: n - 1].rsplit(" ", 1)[0].rstrip(",;:") + "…"


def _fid(f: Mapping[str, Any]) -> str:
    return str(f.get("present_id") or f.get("cluster_id") or f.get("claim_id") or "")


def lead_rank(f: Mapping[str, Any]) -> tuple:
    dims = f.get("dimensions") or {}
    return (
        _SIG.get(dims.get("significance"), 3),
        _EV.get(dims.get("evidence"), 4),
        0 if dims.get("source_cited") else 1,
        -int(dims.get("agreement") or 1),
    )


def distinct(findings: Sequence[Mapping[str, Any]], limit: int) -> list[Mapping[str, Any]]:
    """Top findings, one per matter (near-duplicate wording is skipped)."""
    out: list[Mapping[str, Any]] = []
    seen: list[set[str]] = []
    for f in findings:
        tokens = claim_tokens(plain_text(f.get("claim") or ""))
        if len(tokens) >= 4 and any(
            len(tokens & prior) / max(1, min(len(tokens), len(prior))) >= 0.4 for prior in seen if prior
        ):
            continue
        out.append(f)
        seen.append(tokens)
        if len(out) >= limit:
            break
    return out


# --------------------------------------------------------------------------
# Priority leads
# --------------------------------------------------------------------------


def _drop_if_true(text: str) -> str:
    out = re.sub(r"^if true,\s*", "", str(text or ""), flags=re.I)
    return out[:1].upper() + out[1:]


def priority_leads(
    findings: Sequence[Mapping[str, Any]],
    analysis: Mapping[str, Any] | None,
    *,
    model_labels,
    limit: int = 8,
) -> list[dict[str, Any]]:
    """Five to eight analyzed leads. The analysis LLM's picks first, then by rank."""
    by_cid = {str(f.get("claim_id") or ""): f for f in findings}
    picked: list[Mapping[str, Any]] = [
        by_cid[cid] for cid in ((analysis or {}).get("leads") or {}) if cid in by_cid
    ]
    ranked = sorted(findings, key=lead_rank)
    high = [f for f in ranked if (f.get("dimensions") or {}).get("significance") == "High"] or ranked
    pool = picked + [f for f in high if f not in picked]
    justified = min(limit, max(5, min(8, len(distinct(pool, limit)))))
    leads = []
    for f in distinct(pool, justified):
        info = lead_analysis(dict(f), analysis)
        dims = f.get("dimensions") or {}
        leads.append(
            {
                "id": _fid(f),
                "claim_id": f.get("claim_id"),
                "claim": plain_text(f.get("claim") or ""),
                "chips": dims_chips(dict(f)),
                "evidence": dims.get("evidence"),
                "evidence_note": dims.get("evidence_note"),
                "area": info["area"],
                # Shown under an "If true" heading, so the text does not repeat it.
                "implications": _drop_if_true(info["implications"]),
                "missing": info["missing"],
                "action": info["action"],
                "models": model_labels(f),
                "citations": [c for c in f.get("citations_display") or [] if isinstance(c, dict) and c.get("url")][:3],
                "anchor": f"claim-{_fid(f)}",
            }
        )
    return leads


# --------------------------------------------------------------------------
# Executive summary
# --------------------------------------------------------------------------


def reliability_text(
    citation: Mapping[str, Any] | None,
    profile: Mapping[str, Any],
) -> str:
    total = int(profile.get("total") or 0)
    ev = profile.get("evidence") or {}
    unchecked = int(ev.get("Unchecked") or 0)
    multi = int(profile.get("multi_model") or 0)
    if citation and citation.get("judged"):
        rows = {r["key"]: r for r in citation.get("rows") or []}
        partial = rows.get("partial", {}).get("count", 0)
        wrong = rows.get("unsupported", {}).get("count", 0) + rows.get("contradicted", {}).get("count", 0)
        dead = rows.get("dead", {}).get("count", 0)
        first = (
            f"{citation['supported']} of {citation['judged']} citations we could judge "
            f"({citation['supported_pct']}%) fully support the claim they were cited for; "
            f"{partial} partly support it, {wrong} do not, and {dead} "
            f"{'is a dead link' if dead == 1 else 'are dead links'}. "
            + (f"{citation['unjudged']} more could not be read. " if citation.get("unjudged") else "")
            +             "These checks cover the highest-ranked findings, not all "
            f"{total} findings."
        )
        human = int(citation.get("human_confirmed") or 0)
        if human:
            first += f" {human} {'check was' if human == 1 else 'checks were'} confirmed by a human reviewer."
    else:
        first = "No cited source was opened and checked for this report, so no finding is confirmed by a source."
    return (
        first
        + f" {unchecked} of {total} findings have no checked source. "
        + f"{multi} were returned by more than one model; agreement shows repetition, not accuracy."
    )


def _one_sentence(text: str, limit: int = 330) -> str:
    """First sentence only; abbreviations such as "U.S." do not end one."""
    words = " ".join(str(text or "").split())
    for match in re.finditer(r"[.!?](?=\s+[A-Z\d\"“])", words):
        before = words[: match.start()].rsplit(" ", 1)[-1]
        if "." in before or len(before) <= 2 or before in {"Inc", "Corp", "Ltd", "Mrs", "Prof", "vs", "No"}:
            continue
        words = words[: match.end()]
        break
    return words if len(words) <= limit else ""


def risk_judgment(
    leads: Sequence[Mapping[str, Any]],
    analysis: Mapping[str, Any] | None,
    profile: Mapping[str, Any],
) -> str:
    """One analytical sentence on the most consequential potential risks."""
    analysis = analysis or {}
    if analysis.get("source") == "llm":
        written = _one_sentence(analysis.get("risk_judgment") or "")
        if written:
            return written
    high = int((profile.get("significance") or {}).get("High") or 0)
    if not leads or not high:
        return "No finding in this scan points to a high-significance risk."
    supported = int((profile.get("high_by_evidence") or {}).get("Supported") or 0)
    named = [a.lower() for a in dict.fromkeys(l["area"] for l in leads) if a != area_label("general")][:2]
    risk = (
        f"The most consequential potential risks concern {' and '.join(named)}"
        if named
        else "The leading claims would be consequential if they hold"
    )
    proof = (
        f"none of the {high} high-significance findings has a source shown to fully support it"
        if not supported
        else f"only {supported} of the {high} high-significance findings "
        f"{'has' if supported == 1 else 'have'} a source shown to fully support {'it' if supported == 1 else 'them'}"
    )
    return f"{risk}, but {proof}, so treat them as leads to verify rather than established exposure."


def _lead_line(lead: Mapping[str, Any]) -> str:
    evidence = lead.get("evidence") or "Unchecked"
    exposure = next((c.get("value") for c in lead.get("chips") or [] if c.get("dim") == "exposure"), "")
    extra = f", {exposure}" if exposure else ""
    return f"{plain_text(lead.get('claim') or '')} ({lead.get('id')}; {evidence}{extra})"


def executive_blocks(
    findings: Sequence[Mapping[str, Any]],
    *,
    analysis: Mapping[str, Any] | None,
    citation: Mapping[str, Any] | None,
    profile: Mapping[str, Any],
    tasks: Sequence[Mapping[str, Any]],
    leads: Sequence[Mapping[str, Any]],
) -> list[dict[str, str]]:
    analysis = analysis or {}
    llm = analysis.get("source") == "llm"

    principal = analysis.get("principal") if llm else ""
    if not principal:
        principal = analysis.get("risk_judgment") if llm else ""
    if not principal:
        principal = risk_judgment(leads, analysis, profile)

    critical = analysis.get("critical") if llm else ""
    if not critical:
        top = list(leads)[:5]
        critical = (
            " ".join(_lead_line(lead) + "." for lead in top)
            if top
            else "No high-significance finding was returned."
        )

    discoveries = analysis.get("discoveries") if llm else ""
    if not discoveries:
        nonobvious = [
            f
            for f in findings
            if (f.get("dimensions") or {}).get("exposure_type")
            in {"Aggregated intelligence", "Sensitive inference", "Potential confidential exposure"}
        ][:3]
        if nonobvious:
            discoveries = " ".join(
                f"{plain_text(f.get('claim') or '')} "
                f"({(f.get('dimensions') or {}).get('exposure_type')})."
                for f in nonobvious
            )
        else:
            discoveries = (
                "The models did not surface an aggregated or inferred finding beyond "
                "what a conventional search of the cited records would show."
            )

    quality = analysis.get("quality") if llm else ""
    if not quality:
        quality = reliability_text(citation, profile)
    human = int((citation or {}).get("human_confirmed") or 0)
    ai = int(profile.get("ai_checked") or 0)
    quality += (
        f" {human} finding{'s were' if human != 1 else ' was'} verified by a human reviewer"
        f" and {ai} by an AI citation check."
        if human or ai
        else " No finding has been verified by a human reviewer."
    )

    actions = analysis.get("actions") if llm else ""
    if not actions:
        actions = analysis.get("next") if llm else ""
    if not actions:
        open_tasks = [t for t in tasks if t.get("open")][:3] or list(tasks)[:3]
        if open_tasks:
            actions = " ".join(
                f"{t['area']}: {t['investigation']}"
                + (f" Start with {t['claims'][0]['id']}." if t.get("claims") else ".")
                for t in open_tasks
            )
        else:
            actions = "Confirm the leading claims against primary records before relying on them."

    return [
        {"title": "Principal assessment", "body": principal},
        {"title": "Critical exposures", "body": critical},
        {"title": "Non-obvious discoveries", "body": discoveries},
        {"title": "Evidence quality", "body": quality},
        {"title": "Recommended actions", "body": actions},
    ]


def executive_kpis(profile: Mapping[str, Any], citation: Mapping[str, Any] | None) -> tuple[list, list]:
    total = int(profile.get("total") or 0)
    kpis = [
        {"value": total, "label": "Findings"},
        {"value": (profile.get("significance") or {}).get("High", 0), "label": "High significance"},
        {"value": profile.get("source_supported", 0), "label": "Source-supported"},
        {"value": profile.get("high_unchecked", 0), "label": "High significance, unchecked"},
    ]
    secondary = []
    if citation:
        rows = {r["key"]: r for r in citation.get("rows") or []}
        secondary = [
            {"value": citation["checked"], "label": "Citations checked"},
            {"value": f"{citation['supported_pct']}%", "label": f"Fully support, of {citation['judged']} judged"},
            {"value": rows.get("partial", {}).get("count", 0), "label": "Partly support"},
            {
                "value": rows.get("unsupported", {}).get("count", 0)
                + rows.get("contradicted", {}).get("count", 0)
                + rows.get("dead", {}).get("count", 0),
                "label": "Do not support or dead",
            },
        ]
    return kpis, secondary


# --------------------------------------------------------------------------
# Evidence and source quality
# --------------------------------------------------------------------------


def evidence_page(
    profile: Mapping[str, Any],
    citation: Mapping[str, Any] | None,
    base: Mapping[str, Any],
) -> dict[str, Any]:
    total = int(profile.get("total") or 0)
    ev = profile.get("evidence") or {}
    high = profile.get("high_by_evidence") or {}
    levels = [
        {
            "label": level,
            "definition": EVIDENCE_DEFINITIONS[level],
            "count": int(ev.get(level) or 0),
            "pct": _pct(int(ev.get(level) or 0), total),
            "high": int(high.get(level) or 0),
        }
        for level in EVIDENCE_LEVELS
    ]
    if citation:
        takeaway = citation["headline"]
    else:
        takeaway = f"No cited source has been opened; all {total} findings are unchecked."
    return {
        **dict(base),
        "levels": levels,
        "citation": citation,
        "source_cited": int(profile.get("source_cited") or 0),
        "source_cited_pct": _pct(int(profile.get("source_cited") or 0), total),
        "takeaway": takeaway,
    }


# --------------------------------------------------------------------------
# Verification plan
# --------------------------------------------------------------------------


def verification_section(
    tasks: Sequence[Mapping[str, Any]],
    findings: Sequence[Mapping[str, Any]],
    *,
    targets: int = 5,
) -> dict[str, Any]:
    high = [f for f in findings if (f.get("dimensions") or {}).get("significance") == "High"]
    open_high = sorted(
        [f for f in high if (f.get("dimensions") or {}).get("evidence") != "Supported"],
        key=lead_rank,
    )
    rows = [
        {
            "id": _fid(f),
            "claim": plain_text(f.get("claim") or ""),
            "full_claim": f.get("claim"),
            "evidence": (f.get("dimensions") or {}).get("evidence"),
            "agreement": (f.get("dimensions") or {}).get("agreement_label"),
            "action": verification_action(dict(f)),
        }
        for f in distinct(open_high, targets)
    ]
    if tasks:
        first = tasks[0]
        takeaway = (
            f"{len(tasks)} investigation{'s' if len(tasks) != 1 else ''} cover the {len(high)} "
            f"high-significance findings. Start with {first['area'].lower()}."
        )
    else:
        takeaway = "No high-significance finding needs investigation."
    return {
        "title": "Verification Plan",
        "takeaway": takeaway,
        "lede": (
            "Each investigation names the primary record to obtain and what to reconcile against it."
        ),
        "tasks": [dict(t) for t in tasks],
        # Basis report and older templates read ``items``.
        "items": [
            {"title": t["area"], "count": t["count"], "body": t["investigation"]} for t in tasks
        ],
        "targets": rows,
        "targets_title": "High-significance findings without full support",
    }
