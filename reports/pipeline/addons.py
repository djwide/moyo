"""Optional report sections, chosen per customer instead of lengthening every report.

Keys (use these in ``config.yaml`` ``sections.addons``, ``--sections``, or the
order field ``addonSections``):

========================  ==========================================  ========
key                       section                                     length
========================  ==========================================  ========
``judgments``             Key Analytical Judgments                    1 page
``disagreements``         Material Disagreements                      ½–1 page
``beyond_public``         Exposure Beyond Public Information          1 page
``gaps``                  Information Gaps                            ½ page
``changes``               Changes Since Previous Assessment           1 page
``risk_opportunity``      Risk and Opportunity Assessment             1 page
========================  ==========================================  ========

Each builder works without the analysis LLM (deterministic fallback) so a
purchased section never renders empty.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

from .analysis import fallback_gaps, fallback_risks

ADDONS: dict[str, dict[str, str]] = {
    "judgments": {
        "title": "Key Analytical Judgments",
        "value": "Synthesizes what the investigation actually indicates",
    },
    "disagreements": {
        "title": "Material Disagreements",
        "value": "Highlights competing accounts and conflicting evidence",
    },
    "beyond_public": {
        "title": "Exposure Beyond Public Information",
        "value": "Distinguishes documented facts from sensitive inferences",
    },
    "gaps": {
        "title": "Information Gaps",
        "value": "Identifies what the models could not establish",
    },
    "changes": {
        "title": "Changes Since Previous Assessment",
        "value": "Supports recurring intelligence monitoring",
    },
    "risk_opportunity": {
        "title": "Risk and Opportunity Assessment",
        "value": "Explains practical implications of the findings",
    },
}
ALIASES = {
    "key_judgments": "judgments",
    "analytical_judgments": "judgments",
    "disagreement": "disagreements",
    "material_disagreements": "disagreements",
    "exposure_beyond_public": "beyond_public",
    "beyond_public_information": "beyond_public",
    "information_gaps": "gaps",
    "drift": "changes",
    "changes_since_previous": "changes",
    "risk": "risk_opportunity",
    "risks": "risk_opportunity",
    "risk_and_opportunity": "risk_opportunity",
}


def normalize_keys(raw: Any) -> list[str]:
    """Accept a list or a comma string; unknown keys are dropped; order kept."""
    if raw is None:
        return []
    items = raw.split(",") if isinstance(raw, str) else list(raw)
    out: list[str] = []
    for item in items:
        key = str(item or "").strip().lower().replace("-", "_").replace(" ", "_")
        if key in {"all", "*"}:
            return list(ADDONS)
        key = ALIASES.get(key, key)
        if key in ADDONS and key not in out:
            out.append(key)
    return out


def resolve_addons(*sources: Any) -> list[str]:
    """Union of every source (config, CLI, order), in registry order."""
    wanted: set[str] = set()
    for source in sources:
        wanted.update(normalize_keys(source))
    return [key for key in ADDONS if key in wanted]


def _ids(rows: Iterable[str], id_map: Mapping[str, str]) -> list[str]:
    return [id_map.get(str(r), str(r)) for r in rows or [] if str(r)]


def _theme_judgments(theme_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for row in sorted(theme_rows, key=lambda r: -int(r.get("high") or 0))[:5]:
        if not row.get("high") or row.get("title") in {"Other matters", "Other findings"}:
            continue
        ev = row.get("evidence") or {}
        supported = int(ev.get("Supported") or 0)
        partial = int(ev.get("Partial") or 0)
        share = (supported + partial) / max(1, int(row.get("findings") or 1))
        out.append(
            {
                "judgment": f"{row['title']} is a material area of exposure.",
                "basis": (
                    f"{row['high']} high-significance finding{'s' if row['high'] != 1 else ''} "
                    f"in this theme. Of its {row['findings']} findings, {supported} "
                    f"{'has' if supported == 1 else 'have'} a supporting source and {partial} partial support."
                ),
                "confidence": "Medium" if share >= 0.25 else "Low",
            }
        )
    return out[:4]


def build_addons(
    keys: Sequence[str],
    *,
    findings: Sequence[dict[str, Any]],
    analysis: Mapping[str, Any] | None,
    id_map: Mapping[str, str],
    theme_rows: Sequence[Mapping[str, Any]] = (),
    drift: Mapping[str, Any] | None = None,
    companion_disputes: Sequence[Mapping[str, Any]] = (),
    fact_problems: Sequence[Mapping[str, Any]] = (),
    aliases: Mapping[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Content for each requested add-on section, keyed by add-on key."""
    from graphics.style import short_model_name

    analysis = analysis or {}
    llm = analysis.get("source") == "llm"
    out: dict[str, dict[str, Any]] = {}

    def models(f: Mapping[str, Any]) -> str:
        raw = f.get("source_models") or [f.get("source_model")]
        return ", ".join(dict.fromkeys(short_model_name(str(m), dict(aliases or {})) for m in raw if m))

    for key in keys:
        meta = ADDONS[key]
        section: dict[str, Any] = {"key": key, "title": meta["title"], "items": [], "note": ""}
        if key == "judgments":
            rows = (analysis.get("judgments") if llm else None) or _theme_judgments(theme_rows)
            section["lede"] = (
                "What the investigation indicates, as analytical judgments. Each states its basis and a "
                "confidence level; confidence reflects the evidence, not how many models agreed."
            )
            section["items"] = [
                {
                    "title": r.get("judgment"),
                    "body": r.get("basis"),
                    "tag": f"{r['confidence']} confidence" if r.get("confidence") else None,
                    "refs": _ids(r.get("claim_ids") or [], id_map),
                }
                for r in rows
            ]
        elif key == "disagreements":
            items = []
            for d in companion_disputes[:4]:
                who = ", ".join(x.get("model") for x in d.get("disputed_by") or [] if x.get("model"))
                reason = next((x.get("reason") for x in d.get("disputed_by") or [] if x.get("reason")), "")
                items.append(
                    {
                        "title": d.get("claim"),
                        "body": (f"Stated by {', '.join(d.get('stated_by') or [])}. Disputed by {who}. " if who else "")
                        + (reason or ""),
                        "tag": "Disputed",
                    }
                )
            for f in findings:
                if len(items) >= 6:
                    break
                if (f.get("dimensions") or {}).get("contested"):
                    items.append(
                        {
                            "title": f.get("claim"),
                            "body": f"Models disagree on a material point. Stated by {models(f)}.",
                            "tag": "Contested",
                            "refs": _ids([f.get("claim_id")], id_map),
                        }
                    )
            for row in fact_problems:
                if len(items) >= 6:
                    break
                if row.get("outcome") == "contradicted":
                    items.append(
                        {
                            "title": row.get("claim"),
                            "body": f"The source cited for this claim contradicts it. {row.get('rationale') or ''}".strip(),
                            "tag": "Source contradicts",
                            "refs": _ids([row.get("claim_id")], id_map),
                        }
                    )
            section["lede"] = (
                "Competing accounts and conflicting evidence: claims models disputed, claims marked contested, "
                "and citations whose source says the opposite."
            )
            section["items"] = items
            if not items:
                section["note"] = (
                    "No material disagreement was detected. The models mostly returned different facts "
                    "rather than conflicting versions of the same fact."
                )
        elif key == "beyond_public":
            beyond = analysis.get("beyond_public") if llm else None
            documented = (beyond or {}).get("documented") or []
            sensitive = (beyond or {}).get("sensitive") or []
            if not documented and not sensitive:
                high = [f for f in findings if (f.get("dimensions") or {}).get("significance") == "High"]
                documented = [
                    {"point": f.get("claim"), "claim_ids": [f.get("claim_id")]}
                    for f in high
                    if (f.get("dimensions") or {}).get("evidence") in {"Supported", "Partial"}
                ][:5]
                sensitive = [
                    {"point": f.get("claim"), "claim_ids": [f.get("claim_id")]}
                    for f in high
                    if f.get("knowledge_mode") == "inferred"
                    or not (f.get("dimensions") or {}).get("source_cited")
                ][:5]
            section["lede"] = (
                "Left: facts an opened source documents. Right: sensitive conclusions the models inferred or "
                "stated without a checked source. The right column is what AI adds beyond the public record."
            )
            section["columns"] = [
                {"title": "Documented facts", "items": [{**r, "refs": _ids(r.get("claim_ids") or [], id_map)} for r in documented]},
                {"title": "Sensitive inferences", "items": [{**r, "refs": _ids(r.get("claim_ids") or [], id_map)} for r in sensitive]},
            ]
        elif key == "gaps":
            rows = (analysis.get("gaps") if llm else None) or fallback_gaps(list(findings))
            section["lede"] = "What the models could not establish with a checked source, and why it matters."
            section["items"] = [
                {"title": r.get("gap"), "body": r.get("why"), "refs": _ids(r.get("claim_ids") or [], id_map)}
                for r in rows
            ]
        elif key == "changes":
            section["drift"] = dict(drift or {})
            if not drift:
                section["note"] = (
                    "No previous assessment is on file for this subject. This report is the baseline; the next "
                    "scan will show what was added, retained, and no longer stated."
                )
        elif key == "risk_opportunity":
            risks = (analysis.get("risks") if llm else None) or fallback_risks(list(findings))
            opps = (analysis.get("opportunities") if llm else None) or []
            section["lede"] = "Practical implications of the findings if the leading claims hold."
            section["columns"] = [
                {
                    "title": "Risks",
                    "items": [
                        {"point": r.get("risk"), "body": r.get("implication"), "refs": _ids(r.get("claim_ids") or [], id_map)}
                        for r in risks
                    ],
                },
                {
                    "title": "Opportunities",
                    "items": [
                        {"point": r.get("opportunity"), "body": r.get("implication"), "refs": _ids(r.get("claim_ids") or [], id_map)}
                        for r in opps
                    ],
                    "empty": "No opportunity is supported by the findings.",
                },
            ]
        out[key] = section
    return out
