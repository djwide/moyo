"""Client-facing section content built on the three dimensions.

Merged into the content document by :func:`pipeline.content.build_content_doc`:

- executive summary in four questions (discovered / means / reliable / next)
- five analyzed priority leads (implications, missing evidence, action, link)
- one-page evidence and source quality summary with citation-check categories
- verification plan as specific investigation tasks by area
- knowledge-map theme table
"""

from __future__ import annotations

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


def priority_leads(
    findings: Sequence[Mapping[str, Any]],
    analysis: Mapping[str, Any] | None,
    *,
    model_labels,
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Five analyzed leads. The analysis LLM's picks first, then by rank."""
    by_cid = {str(f.get("claim_id") or ""): f for f in findings}
    picked: list[Mapping[str, Any]] = [
        by_cid[cid] for cid in ((analysis or {}).get("leads") or {}) if cid in by_cid
    ]
    ranked = sorted(findings, key=lead_rank)
    high = [f for f in ranked if (f.get("dimensions") or {}).get("significance") == "High"] or ranked
    pool = picked + [f for f in high if f not in picked]
    leads = []
    for f in distinct(pool, limit):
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
                "implications": info["implications"],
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
    if citation:
        rows = {r["key"]: r for r in citation.get("rows") or []}
        partial = rows.get("partial", {}).get("count", 0)
        wrong = rows.get("unsupported", {}).get("count", 0) + rows.get("contradicted", {}).get("count", 0)
        dead = rows.get("dead", {}).get("count", 0)
        first = (
            f"{citation['supported']} of {citation['checked']} selected citation checks "
            f"({citation['supported_pct']}%) fully support the claim they were cited for; "
            f"{partial} partly support it, {wrong} do not, and {dead} "
            f"{'is a dead link' if dead == 1 else 'are dead links'}. "
            "These checks cover the highest-ranked findings, not all "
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

    discovery = analysis.get("discovery") if llm else ""
    if not discovery:
        top = leads[:3]
        if top:
            items = "; ".join(f"{_clip(l['claim'], 120)} ({l['id']})" for l in top)
            areas = [a for a in dict.fromkeys(l["area"] for l in top) if a != area_label("general")]
            discovery = f"The most material matters the models returned: {items}." + (
                f" They concern {', '.join(a.lower() for a in areas)}." if areas else ""
            )
        else:
            discovery = "The models returned no finding of high significance."

    meaning = analysis.get("meaning") if llm else ""
    if not meaning:
        areas = Counter(
            classify_area(dict(f)) for f in findings if (f.get("dimensions") or {}).get("significance") == "High"
        )
        named = [k for k, _ in areas.most_common(3) if k != "general"][:2]
        if named:
            meaning = (
                "If the leading claims hold, the main exposure is in "
                + " and ".join(area_label(k).lower() for k in named)
                + ". "
                + IMPLICATIONS.get(named[0], IMPLICATIONS["general"])
            )
        else:
            meaning = (
                "The findings describe what any AI user can learn about the subject today, "
                "whether or not each claim is accurate."
            )

    nxt = analysis.get("next") if llm else ""
    if not nxt:
        open_tasks = [t for t in tasks if t.get("open")][:2] or list(tasks)[:2]
        if open_tasks:
            nxt = " ".join(
                f"{t['area']}: {t['investigation']} ({t['open']} open high-significance finding"
                f"{'s' if t['open'] != 1 else ''}"
                + (f", starting with {t['claims'][0]['id']}" if t.get("claims") else "")
                + ")."
                for t in open_tasks
            )
        else:
            nxt = "Confirm the leading claims against primary records before relying on them."

    return [
        {"title": "What we discovered", "body": discovery},
        {"title": "What it means for you", "body": meaning},
        {"title": "How reliable the information is", "body": reliability_text(citation, profile)},
        {"title": "What to investigate next", "body": nxt},
    ]


def executive_kpis(profile: Mapping[str, Any], citation: Mapping[str, Any] | None) -> tuple[list, list]:
    total = int(profile.get("total") or 0)
    kpis = [
        {"value": total, "label": "Distinct findings"},
        {"value": (profile.get("significance") or {}).get("High", 0), "label": "High significance"},
        {"value": profile.get("source_cited", 0), "label": "Cite a source"},
        {"value": profile.get("multi_model", 0), "label": "Returned by 2+ models"},
    ]
    secondary = []
    if citation:
        rows = {r["key"]: r for r in citation.get("rows") or []}
        secondary = [
            {"value": citation["checked"], "label": "Citation checks run"},
            {"value": f"{citation['supported_pct']}%", "label": "Fully support the claim"},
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
            "claim": _clip(f.get("claim"), 150),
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
            "Specific investigations by area. Each names the primary record to obtain and what to "
            "reconcile against it. The same tasks are exported as verification-tasks.json, keyed "
            "by claim and MoyoMap node, so they can be flagged for investigation in MoyoMap."
        ),
        "tasks": [dict(t) for t in tasks],
        # Basis report and older templates read ``items``.
        "items": [
            {"title": t["area"], "count": t["count"], "body": t["investigation"]} for t in tasks
        ],
        "targets": rows,
        "targets_title": "High-significance findings without supporting evidence",
    }
