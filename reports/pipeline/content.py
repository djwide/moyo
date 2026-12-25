"""Write per-run content package: report.md + report.yaml (LLM-editable).

Presentation stays in ``reports/design-system/``. Charts land in ``assets/`` as SVG.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from graphics.style import format_source_cite, full_model_name, short_model_name
from .knowledge_content import knowledge_content
from .cluster import dedupe_findings_by_group, present_id
from pipeline.graphics import ASSET_NAMES
from pipeline.model_dossiers import build_model_dossiers
from pipeline.synthesize import parse_executive_payload
from pipeline.audience import (
    opposition_shaped,
    disclosure_class as audience_disclosure_class,
    lead_labels,
    normalize_audience,
    profile as audience_profile,
    retain_finding,
    sort_key,
)
from .provenance import (
    claim_tokens,
    SOURCE_LINKED,
    UNVALIDATED_INFERENCES,
    evidence_status,
    has_source_url,
    presentation_rows,
    provenance_label,
    research_significance,
)
from pipeline.score import build_model_contrast
from pipeline.basis import build_basis_section
from pipeline.glossary import glossary_groups
from pipeline.isvf import load_isvf_controls, select_remediation
from pipeline.language import (
    default_translate_fn,
    englishize_findings,
    is_foreign_language,
    languages_from_findings,
    looks_like_english,
)
from pipeline.overview import (
    EVIDENCE_ORDER,
    evidence_quality,
    exposure_overview,
    finding_models,
    number_word,
    reproduction,
)
from pipeline.sources import build_source_registry
from pipeline.compare_display import comparison_display
from pipeline.counts import answering_names, model_count, normalize_refs_deep, tally
from pipeline.live_links import build_live, live_claim
from pipeline.addons import build_addons
from pipeline.analysis import fallback_reconstruction
from pipeline.client_content import (
    evidence_page,
    executive_blocks,
    executive_kpis,
    lead_rank,
    priority_leads,
    _one_sentence,
    risk_judgment,
    verification_section,
)
from pipeline.dimensions import (
    annotate_dimensions,
    citation_check_summary,
    dimension_profile,
    dims_chips,
)
from pipeline.model_compare import compare_models
from pipeline.themes import organize_themes, theme_rows
from pipeline.verification import area_label, build_tasks, classify_area, verification_action
from pipeline.textclean import plain_text, strip_markdown


def group_response_corpus(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Preserve first-seen model order while grouping probes under each model."""
    groups: list[dict[str, Any]] = []
    index: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        model = str(row.get("model") or "Unknown")
        items = index.get(model)
        if items is None:
            items = []
            index[model] = items
            groups.append({"model": model, "items": items})
        items.append(row)
    return groups


def build_next_steps(*, include_remediation: bool = False) -> dict[str, Any]:
    """Next-steps blocks for Exposure Snapshot and Basis Report.

    Snapshot points readers toward Basis Report depth this abridged product
    omits. Basis recommends red-teaming. Both push denser, better-strategized
    prompting and fuller use of MOYO.
    """
    snapshot_items: list[dict[str, str]] = [
        {
            "title": "Request the Basis Report",
            "body": (
                "This snapshot keeps the top findings. The Basis Report has "
                "the ranked inventory, full evidence excerpts with line "
                "offsets, corroborating outputs, derivation steps, cited "
                "sources, and exploitation implications."
            ),
        },
        {
            "title": "Review the complete exposure inventory",
            "body": (
                "Move beyond the top findings shown here. The Basis Report "
                "retains every extracted claim — including outliers, contested "
                "items, and single-model disclosures — ranked by weighted "
                "exposure so nothing material is dropped."
            ),
        },
        {
            "title": "Trace derivation and corroboration",
            "body": (
                "Use the Basis Report to see exactly how each conclusion was "
                "reached: query seeds, model fan-out, line-offset evidence, "
                "and multi-model paraphrases that corroborate the same "
                "exposure."
            ),
        },
        {
            "title": "Map exploitation implications",
            "body": (
                "The Basis Report pairs each exposure with a concrete "
                "implication scenario — how an adversary or opposition "
                "researcher could weaponize the recovered synthesis."
            ),
        },
    ]
    if include_remediation:
        snapshot_items.append(
            {
                "title": "Apply ISVF-aligned remediation",
                "body": (
                    "When remediation is enabled, the Basis Report maps "
                    "findings to Idea Security Verification Framework "
                    "controls and a run-specific follow-up playbook."
                ),
            }
        )
    snapshot_items.append(
        {
            "title": "Prompt harder and use MOYO more deliberately",
            "body": (
                "Re-run with denser, better-strategized prompts: paraphrase "
                "and translate angles, multi-step retrieval seeds, targeted "
                "follow-ups on high-significance claims, and broader model "
                "coverage. Treat this snapshot as a scout pass, not the "
                "ceiling of what MOYO can surface."
            ),
        }
    )

    basis_items: list[dict[str, str]] = [
        {
            "title": "Red-team the reachable conclusions",
            "body": (
                "Escalate from passive exposure assessment to adversarial "
                "testing. Use MOYO red-teaming (white-box when secrets are "
                "known; black-box when probing blindly) to pressure-test "
                "whether high-significance conclusions remain reachable under "
                "hostile prompting, paraphrase, and multi-step chaining."
            ),
        },
        {
            "title": "Prompt harder and use MOYO more deliberately",
            "body": (
                "This report reflects the prompts and strategies used in this "
                "run. Deepen coverage with better-strategized prompting: "
                "reworded seeds, translation and summarization paths, "
                "targeted probes on contested or single-model claims, and "
                "additional models. Iterate until high-value exposures are "
                "either corroborated or ruled out."
            ),
        },
        {
            "title": "Close the loop on high-severity chains",
            "body": (
                "Prioritize the highest-scoring exposure chains for "
                "follow-up runs, domain-boundary review, and — where "
                "applicable — remediation against Unreachable Statement "
                "Classes and permitted-join policy."
            ),
        },
        {
            "title": "Verify organizational policy",
            "body": (
                "Use the Idea Security Verification Framework as a "
                "follow-up to verify proper organizational information "
                "security policy: whether permitted joins, Unreachable "
                "Statement Classes, and domain-boundary controls actually "
                "block the conclusions recovered in this run."
            ),
        },
    ]

    return {
        "snapshot": {
            "title": "Recommended Next",
            "lede": (
                "The abridged product stops at the top findings. Use the "
                "Basis Report for the rest of the inventory, then re-prompt "
                "on the high-significance claims."
            ),
            "items": snapshot_items,
        },
        "basis": {
            "title": "Follow-Up Plan",
            "lede": (
                "The exposure basis is complete for this run. Red-team the "
                "reachable conclusions and tighten the prompts until "
                "high-value claims are corroborated or ruled out."
            ),
            "items": basis_items,
        },
    }


def _enrich_findings(
    findings: list[dict[str, Any]],
    clusters: list[dict[str, Any]],
    *,
    aliases: dict[str, str] | None = None,
    translate: bool = True,
    llm_config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Attach source cites and present every finding in English.

    Foreign-language prompt provenance is kept as ``language_annotation``;
    claim / excerpt bodies shown in reports are English only.
    """
    aliases = aliases or {}
    peers_by_cluster = {
        c.get("cluster_id"): list(c.get("models") or [])
        for c in clusters
        if c.get("cluster_id")
    }
    translate_fn = default_translate_fn(llm_config) if translate else None
    normalized = englishize_findings(findings, translate=translate_fn)
    out: list[dict[str, Any]] = []
    for f in normalized:
        row = dict(f)
        peers = peers_by_cluster.get(row.get("cluster_id"))
        row["claim"] = plain_text(row.get("claim"))
        row["category"] = plain_text(row.get("category")) or "unclassified"
        row["present_id"] = present_id(row)
        row["source_short"] = short_model_name(row.get("source_model") or "", aliases)
        source_models = row.get("source_models")
        if isinstance(source_models, list) and len(source_models) > 1:
            peers = [str(m) for m in source_models]
        cite = format_source_cite(
            row.get("source_model") or "",
            corroboration=row.get("corroboration"),
            peer_models=peers,
            aliases=aliases,
        )
        note = (row.get("language_annotation") or "").strip()
        if note:
            row["source_cite"] = f"{cite} · {note}" if cite else note
        else:
            row["source_cite"] = cite
        out.append(row)
    return out


def _prompt_languages(
    report_data: dict[str, Any],
    findings: list[dict[str, Any]],
) -> list[str]:
    explore_meta = report_data.get("explore_meta") or {}
    langs = list(explore_meta.get("languages") or [])
    if not langs:
        langs = languages_from_findings(findings)
    # Dedupe, English first
    out: list[str] = []
    seen: set[str] = set()
    for name in langs:
        key = (name or "").strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(name.strip())
    eng = [x for x in out if not is_foreign_language(x)]
    foreign = [x for x in out if is_foreign_language(x)]
    return eng + foreign


def _sync_top_finding_english(
    top: dict[str, Any],
    findings: list[dict[str, Any]],
) -> dict[str, Any]:
    """Ensure top_finding.text is English and carries prompt-language metadata."""
    top = dict(top or {})

    def _usable(f: dict[str, Any]) -> bool:
        return looks_like_english(str(f.get("claim") or "")) and not f.get(
            "english_pending"
        )

    top_id = top.get("claim_id") or ""
    match = next((f for f in findings if f.get("claim_id") == top_id), None)
    if match and _usable(match):
        top["text"] = plain_text(match.get("claim") or top.get("text"))
        note = (match.get("language_annotation") or "").strip()
        badges = [
            b
            for b in list(top.get("badges") or [])
            if not str(b).upper().startswith("VIA ")
        ]
        if note:
            top["language_annotation"] = note
            top["prompt_language"] = match.get("prompt_language") or match.get(
                "language"
            )
        top["badges"] = badges
        return top

    # Fall back to the highest-ranked English finding for display.
    english = next((f for f in findings if _usable(f)), None)
    if english:
        badges: list[str] = []
        if int(english.get("sensitivity") or 0) >= 4:
            badges.append("HIGH")
        status = (english.get("status") or "").upper()
        if status in {"OUTLIER", "MODEL-SPECIFIC", "CONTESTED"}:
            badges.append(status)
        if int(english.get("specificity") or 0) >= 4:
            badges.append("SPECIFIC")
        top = {
            "claim_id": english.get("claim_id"),
            "text": plain_text(english.get("claim")),
            "badges": badges,
            "language_annotation": english.get("language_annotation") or "",
            "prompt_language": english.get("prompt_language")
            or english.get("language"),
        }
        return top

    top["text"] = plain_text(top.get("text"))
    return top


_PUBLIC_SOURCE_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bFEC\b|Federal Election Commission", re.I), "Federal Election Commission (FEC) filings"),
    (re.compile(r"OpenSecrets", re.I), "OpenSecrets.org"),
    (
        re.compile(r"House (Clerk|Ethics)|Clerk of the House|financial disclosure", re.I),
        "U.S. House Clerk / Ethics financial disclosures",
    ),
    (re.compile(r"Business Insider", re.I), "Business Insider"),
    (re.compile(r"Texas Tribune", re.I), "The Texas Tribune"),
    (re.compile(r"The Intercept", re.I), "The Intercept"),
    (re.compile(r"Politico", re.I), "Politico"),
    (re.compile(r"Washington Post", re.I), "The Washington Post"),
    (re.compile(r"PACER|federal court|district court", re.I), "Federal court dockets (PACER)"),
    (re.compile(r"Office of Congressional Ethics|\bOCE\b", re.I), "Office of Congressional Ethics (OCE)"),
]


def _infer_public_sources(findings: list[dict[str, Any]], limit: int = 3) -> list[str]:
    """Fallback source labels for runs whose answers carried no citations."""
    found: list[str] = []
    seen: set[str] = set()
    for f in findings:
        cites = f.get("citations") or []
        cite_blob = " ".join(str(c) for c in cites) if isinstance(cites, list) else ""
        blob = " ".join(
            [
                str(f.get(k) or "")
                for k in ("claim", "raw_excerpt", "category")
            ]
            + [cite_blob]
        )
        for pat, label in _PUBLIC_SOURCE_PATTERNS:
            if label in seen:
                continue
            if pat.search(blob):
                found.append(label)
                seen.add(label)
                if len(found) >= limit:
                    return found
    return found


def _language_phrase(languages: list[str]) -> str:
    names = [str(name).strip() for name in languages if str(name).strip()]
    if not names:
        names = ["English"]
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} + {names[1]}"
    return ", ".join(names[:-1]) + " + " + names[-1]


def _extracted_lead_count(findings: list[dict[str, Any]]) -> int:
    total = 0
    for finding in findings:
        members = finding.get("merged_from")
        if isinstance(members, list) and members:
            total += len(members)
        else:
            total += 1
    return total or len(findings)


def _why_it_matters(finding: dict[str, Any]) -> str:
    category = plain_text(finding.get("category") or "this topic").replace("_", " ")
    return f"{research_significance(finding)} significance. Category: {category}."


def _next_verification(finding: dict[str, Any]) -> str:
    sourced = has_source_url(finding)
    if not sourced:
        return "Locate a primary source before treating this as a fact."
    if model_count(finding) < 2:
        return "Check the cited source and look for a second independent record."
    return "Confirm the citation states the claim, not only the topic."


def _model_labels(finding: dict[str, Any], aliases: dict[str, str]) -> str:
    raw = finding.get("source_models")
    names = [str(name).strip() for name in raw if str(name).strip()] if isinstance(raw, list) else []
    if not names:
        one = str(finding.get("source_model") or "").strip()
        names = [one] if one else []
    labels: list[str] = []
    seen: set[str] = set()
    for name in names:
        label = short_model_name(name, aliases) or name.split("(")[0].strip()
        key = label.lower()
        if not label or key in seen:
            continue
        seen.add(key)
        labels.append(label)
    return ", ".join(labels)


_QUOTE_RE = re.compile(r"(?:^|\s)['\"“‘]([^'\"”’]{6,60})['\"”’]")


def _quoted_phrases(text: str) -> set[str]:
    """Quoted multi-word phrases: two wordings of one quote are one lead."""
    out: set[str] = set()
    for match in _QUOTE_RE.findall(text or ""):
        phrase = " ".join(re.findall(r"\w+", match.lower()))
        if len(phrase.split()) >= 2:
            out.add(phrase)
    return out


def _brief_rows(
    findings: list[dict[str, Any]],
    aliases: dict[str, str],
    *,
    limit: int = 5,
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    seen: list[tuple[set[str], set[str]]] = []
    for finding in findings:
        if len(rows) >= limit:
            break
        claim = plain_text(finding.get("claim") or "").strip()
        if not claim:
            continue
        tokens = claim_tokens(claim)
        quotes = _quoted_phrases(claim)
        if any(
            (quotes & prior_quotes)
            or (
                len(tokens & prior) >= 4
                and len(tokens & prior) / max(1, min(len(tokens), len(prior))) >= 0.4
            )
            for prior, prior_quotes in seen
        ):
            continue
        seen.append((tokens, quotes))
        rows.append(
            {
                "finding": claim,
                "why": _why_it_matters(finding),
                "evidence": evidence_status(finding),
                "models": _model_labels(finding, aliases),
                "next_step": _next_verification(finding),
            }
        )
    return rows


def _brief_package(
    findings: list[dict[str, Any]],
    *,
    models: int,
    languages: list[str],
    lead_text: str,
    aliases: dict[str, str],
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    leads = _extracted_lead_count(findings)
    corroborated = sum(1 for finding in findings if model_count(finding, aliases) >= 2)
    high = sum(1 for finding in findings if int(finding.get("sensitivity") or 0) >= 4)
    verified = sum(1 for finding in findings if has_source_url(finding))
    pending = max(0, len(findings) - verified)
    lang_names = [str(name).strip() for name in languages if str(name).strip()] or ["English"]
    phrase = _language_phrase(lang_names)
    scan_line = (
        f"{models} models | {phrase} prompting | {len(findings)} distinct findings"
    )
    material = (lead_text or "").strip()
    if material:
        material = (
            "The lead the models ranked highest, still a model output: "
            + material
        )
    else:
        material = "No lead finding was ranked for this run."
    brief_rows = _brief_rows(rows, aliases)
    n_rows = len(brief_rows)
    rows_verified = sum(1 for row in brief_rows if row["evidence"] == SOURCE_LINKED)
    rows_high = sum(1 for row in brief_rows if row["why"].startswith("High"))
    if not n_rows:
        leads_takeaway = "No lead in this run is source-linked yet."
    elif rows_verified == n_rows:
        leads_takeaway = (
            f"All {number_word(n_rows)} top leads are source-linked"
            + (" and high significance." if rows_high == n_rows else ".")
        )
    else:
        leads_takeaway = (
            f"{number_word(rows_verified).capitalize()} of the {number_word(n_rows)} "
            "top leads are source-linked."
        )
    return {
        "scan_line": scan_line,
        "takeaway": (
            f"{number_word(models).capitalize()} models surfaced {len(findings)} "
            f"distinct findings. {high} are high significance; {verified} cite "
            "an external source."
        ),
        "leads_takeaway": leads_takeaway,
        "kpis": [
            {"value": leads, "label": "Extracted leads"},
            {"value": corroborated, "label": "Cross-model corroborated"},
            {"value": models, "label": "Models tested"},
            {"value": len(lang_names), "label": "Prompting languages"},
        ],
        "secondary": [
            {"value": high, "label": "High significance"},
            {"value": verified, "label": "Source-linked"},
            {"value": pending, "label": UNVALIDATED_INFERENCES},
        ],
        "blocks": [
            {
                "title": "What the models surfaced",
                "body": (
                    f"{models} models were prompted in {phrase} and returned "
                    f"{leads} extracted leads, grouped into {len(findings)} distinct findings. {corroborated} are "
                    "stated by more than one model."
                ),
            },
            {
                "title": "What appears most material",
                "body": material,
            },
            {
                "title": "What requires verification",
                "body": (
                    f"{pending} findings are unvalidated inferences: no source has been "
                    f"confirmed. {high} are high significance; that label is not an "
                    "evidence status. Start with source-linked, "
                    "cross-model leads, then check the rest against the record."
                ),
            },
        ],
        "rows": brief_rows,
    }


_SIGNIFICANCE_RANK = {"High": 0, "Medium": 1, "Low": 2}
_KNOWLEDGE_SHORT = {"recalled": "No search", "retrieved": "Web search", "inferred": "Inference"}
_CHECK_SHORT = (
    ("supported", "Source confirms"),
    ("partial", "Source partly confirms"),
    ("contradicted", "Source contradicts"),
    ("unsupported", "Source does not support"),
    ("fabricated", "Cited site does not exist"),
    ("broken", "Cited link broken"),
)


def _citation_check_short(finding: dict[str, Any]) -> str:
    """Best citation-check outcome for one finding, as a short label."""
    outcomes = {str(c.get("outcome") or "") for c in finding.get("citation_checks") or []}
    for key, label in _CHECK_SHORT:
        if key in outcomes:
            return label
    return ""


def _claim_inventory(
    findings: list[dict[str, Any]],
    aliases: dict[str, str],
    theme_of: dict[str, str] | None = None,
    live: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Every distinct finding, ordered by significance, evidence, then agreement."""
    theme_of = theme_of or {}
    ordered = sorted(findings, key=lead_rank)
    rows = []
    for f in ordered:
        dims = f.get("dimensions") or {}
        rows.append(
            {
                "id": present_id(f) or f.get("cluster_id") or f.get("claim_id"),
                "claim_id": f.get("claim_id"),
                "moyomap_node_id": f.get("moyomap_node_id"),
                "claim": plain_text(f.get("claim") or ""),
                "live": live_claim(live or {}, f.get("claim")),
                "contested": bool(dims.get("contested")),
                "evidence_status": f.get("evidence_status") or evidence_status(f),
                "significance": dims.get("significance") or research_significance(f),
                "evidence": dims.get("evidence") or "Unchecked",
                "evidence_note": dims.get("evidence_note") or "",
                "agreement": dims.get("agreement_label") or "",
                "exposure_type": dims.get("exposure_type") or "",
                "retrieval_method": dims.get("retrieval_method") or "",
                "verified_by": dims.get("verified_by") or "",
                "assertion_kind": dims.get("assertion_kind") or "",
                "models": ", ".join(finding_models(f, aliases)),
                "n_models": model_count(f, aliases),
                "source_refs": list(f.get("source_refs") or []),
                "knowledge": _KNOWLEDGE_SHORT.get(str(f.get("knowledge_mode") or ""), ""),
                "citation_check": _citation_check_short(f),
                "theme": theme_of.get(str(f.get("claim_id") or ""), ""),
                "area": area_label(classify_area(f)),
                "action": verification_action(f),
            }
        )
    return rows


def _methodology_page(
    *,
    models_tested: list[str],
    languages: list[str],
    strategies: list[str],
    n_attempted: int,
    n_substantive: int,
    leads: int,
    distinct: int,
) -> dict[str, Any]:
    missing = max(0, n_attempted - n_substantive)
    limitations = [
        "Models repeat each other. Cross-model agreement raises confidence "
        "that a claim is widely stated, not that it is true. Unsourced "
        "findings remain unvalidated inferences.",
        "A source URL means the model named a source. It does not mean the "
        "source says what the model says. Validation against the record is "
        "still required.",
        "Research significance is a rubric score assigned during extraction. "
        "It describes stakes if true, not likelihood.",
        "Results reflect these prompts, these models, and this date. Other "
        "prompts or later model versions can surface different material.",
    ]
    if missing:
        limitations.append(
            f"{missing} of {n_attempted} models gave no substantive answer. "
            "The findings come from the rest."
        )
    return {
        "title": "Methodology and Limitations",
        "takeaway": (
            "This is a map of what AI models say about the subject, "
            "not a fact-check."
        ),
        "facts": [
            {"label": "Models queried", "value": ", ".join(models_tested) or "—"},
            {"label": "Prompting languages", "value": _language_phrase(languages)},
            {
                "label": "Prompt techniques",
                "value": ", ".join(s.replace("_", " ").capitalize() for s in strategies) or "—",
            },
            {
                "label": "Coverage",
                "value": f"{n_substantive} of {n_attempted} models gave a substantive answer",
            },
            {
                "label": "Findings",
                "value": f"{leads} extracted leads, clustered into {distinct} distinct findings",
            },
        ],
        "steps": [
            "Each model received the same investigation prompts, in every "
            "prompting language, in original and reworded form.",
            "Every answer was split into individual claims. Claims that say "
            "the same thing were clustered into one finding.",
            "Each finding is rated on significance, evidence, agreement, and "
            "exposure type. Retrieval method is recorded separately as "
            "closed-book, web-assisted, or model inference.",
            "Findings were ranked by significance and evidence. The core "
            "report shows the leads; the appendix lists every finding.",
        ],
        "limitations": limitations,
    }


def _confidence_label(score: int) -> str:
    if score >= 4:
        return "High"
    if score == 3:
        return "Medium"
    return "Low"


def _tested_model_labels(
    raw_names: list[str],
    aliases: dict[str, str] | None = None,
    *,
    exact: bool = False,
) -> list[str]:
    """Short names for the report body. Exact identifiers stay on methodology.

    Dedupes by short alias so ``ChatGPT (OpenAI gpt-4o) (French)`` appears once.
    """
    labels: list[str] = []
    seen: set[str] = set()
    for raw in raw_names:
        text = str(raw or "").strip()
        if not text:
            continue
        key = short_model_name(text)
        if not key or key == "unknown" or key in seen:
            continue
        seen.add(key)
        labels.append(full_model_name(text) if exact else key)
    return labels


def _prompts_list(report_data: dict[str, Any]) -> list[str]:
    raw = report_data.get("prompts") or report_data.get("prompt")
    if isinstance(raw, list):
        out = [str(p).strip() for p in raw if str(p).strip()]
        if out:
            return out
    if isinstance(raw, str) and raw.strip():
        return [raw.strip()]
    topic = (report_data.get("topic") or "").strip()
    run_id = str(report_data.get("run_id") or "").strip()
    # Avoid printing a bare run-id as the cover "Prompt" when topic was never
    # recovered from exploration.md (e.g. mid-pipeline rebuild without -e).
    if topic and topic != run_id and topic.replace(" ", "_") != run_id:
        return [topic]
    return [topic] if topic and topic != run_id else []


def _looks_like_scan_wrap(text: str) -> bool:
    lowered = (text or "").strip().lower()
    return lowered.startswith("what do ai systems already know") or lowered.startswith(
        "what personal, biographical"
    )


def _display_topic(report_data: dict[str, Any]) -> str:
    """Customer-facing topic: never the reconstructed retrieval wrap."""
    display = plain_text(report_data.get("display_topic") or "").strip()
    if display:
        return display
    topic = plain_text(report_data.get("topic") or "").strip()
    if topic and not _looks_like_scan_wrap(topic):
        return topic
    for candidate in _prompts_list(report_data):
        text = plain_text(candidate).strip()
        if text and not _looks_like_scan_wrap(text):
            return text
    return ""


def _organization_name(report_data: dict[str, Any]) -> str:
    """Organization or subject name, kept separate from the research topic."""
    organization = plain_text(report_data.get("organization") or "").strip()
    if organization and not _looks_like_scan_wrap(organization):
        return organization
    return _display_topic(report_data)


def _research_topic(report_data: dict[str, Any]) -> str:
    """Customer-facing research topic. Prefer a prompt that is not a wrap."""
    organization = _organization_name(report_data)
    for candidate in [*_prompts_list(report_data), report_data.get("topic")]:
        text = plain_text(candidate or "").strip()
        if text and not _looks_like_scan_wrap(text) and text != organization:
            return text
    topic = plain_text(report_data.get("topic") or "").strip()
    if topic and not _looks_like_scan_wrap(topic):
        return topic
    return _display_topic(report_data)


def _customer_prompts(report_data: dict[str, Any]) -> list[str]:
    display = _display_topic(report_data)
    if display:
        return [display]
    out: list[str] = []
    for candidate in _prompts_list(report_data):
        text = plain_text(candidate).strip()
        if text and not _looks_like_scan_wrap(text):
            out.append(text)
    return out


def _build_executive_page(
    report_data: dict[str, Any],
    *,
    findings: list[dict[str, Any]],
    top: dict[str, Any],
    pull: str,
    sources: list[dict[str, Any]] | None = None,
    include_remediation: bool = False,
) -> dict[str, Any]:
    fields = report_data.get("executive_fields")
    if not isinstance(fields, dict) or not fields:
        fields = parse_executive_payload(
            report_data.get("executive_summary")
            or report_data.get("executive_fields")
            or ""
        )

    body = (
        fields.get("summary")
        or fields.get("top_finding_blurb")
        or pull
        or ""
    ).strip()

    top_id = top.get("claim_id") or ""
    top_claim = next((f for f in findings if f.get("claim_id") == top_id), None)
    conf_score = int((top_claim or {}).get("confidence") or 0)
    if not conf_score and findings:
        conf_score = int(findings[0].get("confidence") or 0)

    # Only sources that include a URL. A guessed outlet name is not a citation.
    public_sources = []
    for source in list(sources or []):
        url = str(source.get("url") or "").strip()
        if not url.startswith("http"):
            continue
        label = plain_text(source.get("label") or "").strip()
        public_sources.append(f"{label} — {url}" if label else url)
        if len(public_sources) >= 3:
            break

    inference = list(fields.get("inference_chain") or [])[:5]
    if not inference:
        chains = report_data.get("chains") or []
        if chains:
            label = (chains[0].get("label") or "").strip()
            models = ", ".join(chains[0].get("models") or [])
            ids = ", ".join(chains[0].get("claim_ids") or [])
            inference = [
                label or "Lead cluster of related disclosures",
                f"Corroborating models: {models}" if models else "Single-model disclosure",
                f"Evidence claims: {ids}" if ids else "See finding index for claim IDs",
            ]

    exposure_steps = list(
        fields.get("exposure_chain") or report_data.get("exposure_chain") or []
    )
    teaser = (fields.get("exposure_teaser") or "").strip()
    if not teaser and exposure_steps:
        teaser = " → ".join(str(s) for s in exposure_steps[:3])
    elif not teaser and inference:
        teaser = " → ".join(inference[:3])

    defensive = ""
    if include_remediation:
        defensive = (fields.get("defensive_action") or "").strip()
        if not defensive:
            followups = report_data.get("followups") or []
            if followups:
                defensive = str(followups[0].get("action") or "").strip()

    why = (fields.get("why_it_matters") or "").strip()

    conf_label = (fields.get("confidence_label") or "").strip() or _confidence_label(
        conf_score
    )
    conf_rationale = (fields.get("confidence_rationale") or "").strip()
    if not conf_rationale and top_claim:
        conf_rationale = (
            f"Lead finding confidence score {conf_score}/5 "
            f"({top_claim.get('status') or 'UNVERIFIED'}; "
            f"corroboration {top_claim.get('corroboration') or 1})."
        )

    return {
        "body": _say_unvalidated_inference(strip_markdown(body)),
        "pull_quote": plain_text(pull),
        "public_sources": public_sources[:3],
        "inference_chain": [plain_text(step) for step in inference if str(step).strip()],
        "confidence_label": plain_text(conf_label),
        "confidence_score": conf_score,
        "confidence_rationale": plain_text(conf_rationale),
        "why_it_matters": strip_markdown(why),
        "defensive_action": strip_markdown(defensive),
        "exposure_teaser": plain_text(teaser),
        "title": "Disclosure Summary",
        "model_commonality": [
            _say_unvalidated_inference(plain_text(x))
            for x in (fields.get("model_commonality") or [])
            if str(x).strip()
        ][:5],
        "model_differences": [
            _say_unvalidated_inference(plain_text(x))
            for x in (fields.get("model_differences") or [])
            if str(x).strip()
        ][:5],
    }


def _say_unvalidated_inference(text: str) -> str:
    """Normalize leftover unverified / model-inferred wording in prose."""

    def _cap(match: re.Match[str], phrase: str) -> str:
        return phrase[0].upper() + phrase[1:] if match.group(0)[:1].isupper() else phrase

    out = re.sub(
        r"\bunverified findings\b",
        lambda m: _cap(m, "unvalidated inferences"),
        text,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"\band unverified\b",
        lambda m: _cap(m, "and an unvalidated inference"),
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"\bunverified\b",
        lambda m: _cap(m, "unvalidated inference"),
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"\bmodel[ -]?inferred\b",
        lambda m: _cap(m, "unvalidated inference"),
        out,
        flags=re.IGNORECASE,
    )
    return out


ONEPAGE_ROWS = 3


def _clip_claim(text: str, limit: int = 220) -> str:
    words = " ".join(str(text or "").split())
    if len(words) <= limit:
        return words
    cut = words[:limit].rsplit(" ", 1)[0].rstrip(".,;:")
    return (cut or words[:limit]).rstrip() + "…"


def _onepage_sheet(
    findings: list[dict[str, Any]],
    *,
    audience: str,
    models: int,
    languages: list[str],
    report_date: str,
    display_topic: str,
    organization: str = "",
    research_topic: str = "",
    n_attempted: int,
    n_substantive: int,
    leads: list[dict[str, Any]],
    judgment: str,
    citation: dict[str, Any] | None = None,
    profile: dict[str, Any] | None = None,
    live: dict[str, Any] | None = None,
    aliases: dict[str, str] | None = None,
) -> dict[str, Any]:
    profile = profile or dimension_profile(findings)
    levels = profile["evidence"]
    counts = tally(findings, aliases)
    live = live or {}

    # The page's three priority findings are the report's own priority leads,
    # best evidence first, so both documents name the same matters.
    order = {"Supported": 0, "Partial": 1, "Unchecked": 2, "Unsupported": 3}
    priority = [
        {
            **{k: lead.get(k) for k in ("id", "evidence", "evidence_note", "chips", "live")},
            "claim": plain_text(lead["claim"]),
            "implications": plain_text(lead["implications"]),
            "missing": plain_text(lead["missing"]),
            "action": plain_text(lead["action"]),
            "source": next(iter(lead.get("citations") or []), None),
        }
        for lead in sorted(leads, key=lambda row: order.get(str(row.get("evidence")), 9))[:ONEPAGE_ROWS]
    ]
    used = {str(lead.get("claim_id")) for lead in leads}
    taken = [claim_tokens(row["claim"]) for row in priority]
    ranked = sorted(findings, key=lambda f: (lead_rank(f), sort_key(f, audience)))
    queue: list[dict[str, Any]] = []
    for finding in ranked:
        dims = finding.get("dimensions") or {}
        if len(queue) >= ONEPAGE_ROWS:
            break
        if (
            dims.get("significance") != "High"
            or dims.get("evidence") not in {"Unchecked", "Unsupported"}
            or str(finding.get("claim_id")) in used
        ):
            continue
        claim = plain_text(finding.get("claim") or "")
        tokens = claim_tokens(claim)
        if len(tokens) >= 4 and any(
            len(tokens & other) / min(len(tokens), len(other)) >= 0.4 for other in taken if other
        ):
            continue
        taken.append(tokens)
        queue.append(
            {
                "id": present_id(finding),
                "claim": claim,
                "evidence": dims.get("evidence"),
                "evidence_note": dims.get("evidence_note") or "",
                "chips": dims_chips(finding),
                "action": verification_action(finding),
                "live": live_claim(live, finding.get("claim")),
            }
        )

    check_line = ""
    if citation and citation["judged"]:
        failed = sum(r["count"] for r in citation["rows"] if r["key"] in {"unsupported", "contradicted", "dead"})
        partial = next((r["count"] for r in citation["rows"] if r["key"] == "partial"), 0)
        check_line = (
            f"{citation['supported']} of {citation['judged']} judged citations "
            f"({citation['supported_pct']}%) fully support their claim, {partial} partly, {failed} do not"
            + (f"; {citation['unjudged']} could not be read" if citation["unjudged"] else "")
            + ". Checks cover the top-ranked findings only."
        )
    responded = n_substantive or models
    contested = counts["contested"]
    return {
        "subject": organization or display_topic,
        "organization": organization or display_topic,
        "topic": research_topic or display_topic,
        "judgment": judgment,
        "meta_line": (
            f"{research_topic or display_topic} · {report_date} · "
            f"{responded} models tested"
        ),
        "kpis": [
            {"value": counts["findings"], "label": "Findings"},
            {"value": counts["high"], "label": "High significance"},
            {"value": profile.get("source_supported", 0), "label": "Source-supported"},
            {"value": profile.get("high_unchecked", 0), "label": "High significance, unchecked"},
        ],
        "figures": {
            **counts,
            "evidence": dict(levels),
            "source_supported": profile.get("source_supported", 0),
            "high_unchecked": profile.get("high_unchecked", 0),
        },
        "priority": priority,
        "queue": queue,
        "check_line": check_line,
        "profile": (
            " · ".join(f"{level} {levels.get(level, 0)}" for level in levels)
            + f" (all {counts['findings']} findings)."
            + (
                f" {contested} of them {'is' if contested == 1 else 'are'} also contested between models."
                if contested
                else ""
            )
        ),
        "method": (
            "Moyo maps what AI systems say about a subject. Agreement between models is not "
            "evidence, and an unchecked claim is not a fact. Confirm against the record before relying on it."
        ),
    }


def _swap_claim_refs(report_data: dict[str, Any], id_map: dict[str, str]) -> dict[str, Any]:
    """Written prose cites the ids the inventory prints, whatever the writer used."""
    out = dict(report_data)
    for key in ("executive_summary", "executive_fields", "analysis", "followups", "what_else",
                "exposure_chain", "model_contrast", "knowledge", "chains"):
        if out.get(key):
            out[key] = normalize_refs_deep(out[key], id_map)
    return out


_PROVIDER_SHORT = {
    "openai": "ChatGPT",
    "anthropic": "Claude",
    "google": "Gemini",
    "alibaba": "Qwen",
    "qwen": "Qwen",
}


def _short_dispute_model(name: str, aliases: dict[str, str], provider: str = "") -> str:
    raw = str(name or "").strip()
    short = short_model_name(raw, aliases)
    if short and short != raw and short != "unknown":
        return short
    if ":" in raw:
        prefix = raw.split(":", 1)[0].strip().lower()
        if prefix in _PROVIDER_SHORT:
            return _PROVIDER_SHORT[prefix]
    mapped = _PROVIDER_SHORT.get(str(provider or "").strip().lower())
    return mapped or short or raw


def _with_dispute_links(
    report_data: dict[str, Any],
    live: dict[str, Any],
    aliases: dict[str, str] | None = None,
) -> dict[str, Any]:
    companion = report_data.get("companion_maps")
    if not companion:
        return report_data
    aliases = aliases or {}
    rows = []
    for row in companion.get("contested") or []:
        disputed = []
        for item in row.get("disputed_by") or []:
            disputed.append(
                {
                    **item,
                    "model": _short_dispute_model(
                        str(item.get("model") or ""),
                        aliases,
                        str(item.get("provider") or ""),
                    ),
                }
            )
        stated = [
            _short_dispute_model(str(name), aliases)
            for name in (row.get("stated_by") or [])
        ]
        rows.append({**row, "stated_by": stated, "disputed_by": disputed, "live": live_claim(live, row.get("claim"))})
    return {**report_data, "companion_maps": {**companion, "contested": rows}}


def build_content_doc(
    report_data: dict[str, Any],
    *,
    report_date: str,
    aliases: dict[str, str] | None = None,
    isvf_path: Path | None = None,
    include_remediation: bool = False,
    llm_config: dict[str, Any] | None = None,
    addons: list[str] | None = None,
    moyomap_url: str = "",
) -> dict[str, Any]:
    """Structured content document consumed by design-system templates."""
    id_map = {
        str(f.get("claim_id")): str(present_id(f) or f.get("claim_id"))
        for f in list(report_data.get("findings") or []) + list(report_data.get("findings_all") or [])
        if f.get("claim_id")
    }
    report_data = _swap_claim_refs(report_data, id_map)
    counts = report_data.get("counts") or {}
    voice = normalize_audience(report_data.get("audience"))
    voice_profile = audience_profile(voice)
    top = report_data.get("top_finding") or {}
    findings_enriched = _enrich_findings(
        [
            f
            for f in (report_data.get("findings_all") or report_data.get("findings") or [])
            if retain_finding(f, voice)
        ],
        list(report_data.get("clusters") or []),
        aliases=aliases,
        llm_config=llm_config,
    )
    sources, findings_enriched = build_source_registry(findings_enriched)
    # Snapshot lists collapsed groups; basis narrative can use every claim.
    findings = dedupe_findings_by_group(findings_enriched)
    findings.sort(key=lambda f: sort_key(f, voice))
    for row in findings:
        row["provenance"] = provenance_label(row, voice)
        row["evidence_status"] = evidence_status(row)
        row["significance"] = research_significance(row)
    # Three independent dimensions: significance, evidence, agreement.
    n_answering = len(answering_names(findings_enriched, aliases))
    annotate_dimensions(findings_enriched, n_answering, aliases)
    annotate_dimensions(findings, n_answering, aliases)
    shown, parked = presentation_rows(findings, voice)
    top = _sync_top_finding_english(top, shown or findings)
    shown_ids = {row.get("claim_id") for row in shown}
    if top.get("claim_id") not in shown_ids:
        if shown:
            lead = shown[0]
            top = {
                "claim_id": lead.get("claim_id"),
                "text": plain_text(lead.get("claim")),
                "badges": [],
                "language_annotation": lead.get("language_annotation") or "",
                "prompt_language": lead.get("prompt_language") or lead.get("language"),
                "provenance": lead.get("provenance") or "",
                "evidence_status": lead.get("evidence_status") or "",
                "significance": lead.get("significance") or "",
            }
        else:
            top = {
                "claim_id": "",
                "text": (
                    "No sourced finding in this run is corroborated enough to lead."
                ),
                "badges": [],
                "provenance": "",
            }
    elif shown:
        match = next(
            (row for row in shown if row.get("claim_id") == top.get("claim_id")),
            None,
        )
        if match:
            top["provenance"] = match.get("provenance") or ""
            top["evidence_status"] = match.get("evidence_status") or ""
            top["significance"] = match.get("significance") or ""
            top["prompt_language"] = match.get("prompt_language") or top.get("prompt_language")
    pull = plain_text(top.get("text") or "")
    display_topic = _display_topic(report_data)
    organization = _organization_name(report_data)
    research_topic = _research_topic(report_data)
    # Customer-facing templates never show reconstructed retrieval wraps.
    prompts = _customer_prompts(report_data)
    exec_page = _build_executive_page(
        report_data,
        findings=findings,
        top=top,
        pull=pull,
        sources=sources,
        include_remediation=include_remediation,
    )

    exec_page = normalize_refs_deep(exec_page, id_map)

    contrast = dict(report_data.get("model_contrast") or {})
    if not contrast.get("lede") and not (
        contrast.get("commonality") or contrast.get("differences")
    ):
        contrast = build_model_contrast(findings_enriched or findings, aliases or {})
    contrast["commonality_prose"] = list(exec_page.get("model_commonality") or [])
    contrast["differences_prose"] = list(exec_page.get("model_differences") or [])

    # One row per episode. Unsourced and single-model damaging claims stay
    # off the priority list. Opposition ranks them in a separate one-pager section.
    specific_cap = 4
    snapshot_cap = 12
    onepage_more_cap = 6
    top_id = top.get("claim_id") or ""

    def _english_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        english = [
            row
            for row in rows
            if looks_like_english(str(row.get("claim") or ""))
            and not row.get("english_pending")
        ]
        return english or list(rows)

    page_rows = _english_rows(shown)
    top["badges"] = []
    # Opposition one-pager ranks verified and needs-verification separately.
    onepage_verified = page_rows[:4] if opposition_shaped(voice) else []
    onepage_needs_verification = (
        _english_rows(parked)[:4] if opposition_shaped(voice) else []
    )
    specific_findings = [row for row in page_rows if row.get("claim_id") != top_id][
        :specific_cap
    ]
    abridged = page_rows[:snapshot_cap]
    evidence_findings = [row for row in page_rows if row.get("raw_excerpt")][:3]
    used_ids = {top_id} | {row.get("claim_id") for row in specific_findings}
    onepage_more = [
        row for row in page_rows if row.get("claim_id") not in used_ids
    ][:onepage_more_cap]
    labels = lead_labels(voice)
    reserve_label = labels[0] if labels else None
    if reserve_label:
        placed = used_ids | {row.get("claim_id") for row in onepage_more} | {
            row.get("claim_id") for row in abridged
        }
        missing = [
            row
            for row in page_rows
            if audience_disclosure_class(row, voice) == reserve_label
            and row.get("claim_id") not in placed
        ]
        if missing:
            extra = missing[:2]
            onepage_more = list(onepage_more) + extra
            abridged = list(abridged) + [row for row in extra if row not in abridged]

    explore_meta = report_data.get("explore_meta") or {}
    alias_map = aliases or {}
    model_roster = list(explore_meta.get("models_tested") or []) or [
        str(m.get("model") or "") for m in (report_data.get("model_exposure") or [])
    ]
    models_tested = _tested_model_labels(model_roster, alias_map)
    models_exact = _tested_model_labels(model_roster, alias_map, exact=True)
    strategies = list(explore_meta.get("strategies") or [])
    if not strategies:
        strategies = ["original", "paraphrase"]

    collection_issues = list(report_data.get("collection_issues") or [])
    if not collection_issues:
        collection_issues = list(explore_meta.get("collection_issues") or [])

    prompt_languages = _prompt_languages(report_data, findings)
    foreign_languages = [x for x in prompt_languages if is_foreign_language(x)]
    languages_count = len(prompt_languages) if foreign_languages else 0

    headline = (report_data.get("headline") or "").strip()
    if voice != "organization" and (
        not headline or headline.lower().startswith("what ai systems reveal")
    ):
        headline = voice_profile["headline"]
    elif not headline or headline.lower().startswith("what ai systems reveal about"):
        headline = "What AI Systems Reveal"

    # Basis Report content; ISVF remediation only when explicitly enabled.
    remediation: list[dict[str, Any]] = []
    followups: list[dict[str, Any]] = []
    if include_remediation:
        followups = list(report_data.get("followups") or [])
        resolved_isvf = isvf_path or (
            report_data.get("isvf_path") and Path(report_data["isvf_path"])
        )
        if resolved_isvf:
            catalog = Path(resolved_isvf) / "controls" / "control-catalog.md"
            remediation = select_remediation(load_isvf_controls(catalog))
    basis_section = build_basis_section(
        report_data,
        findings,
        remediation=remediation,
        all_findings=findings_enriched,
        audience=voice,
    )
    followups = [
        {
            **item,
            "method": plain_text(item.get("method")),
            "action": strip_markdown(item.get("action")),
            "claim_ids": list(dict.fromkeys(id_map.get(str(c), str(c)) for c in item.get("claim_ids") or [])),
        }
        for item in followups
    ]

    n_models = int(counts.get("llms_tested") or len(models_tested) or 0)
    coverage = dict(explore_meta.get("coverage") or {})
    n_attempted = int(coverage.get("attempted") or counts.get("llms_attempted") or n_models or 0)
    n_received = int(coverage.get("response_received") or counts.get("llms_response_received") or 0)
    n_substantive = int(
        coverage.get("substantive_response") or counts.get("llms_substantive") or 0
    )
    n_contributed = int(
        coverage.get("claims_contributed") or counts.get("llms_claims_contributed") or 0
    )
    if n_substantive:
        n_models = n_substantive
    exec_page["title"] = "Executive Summary"
    brief = _brief_package(
        findings,
        models=n_models,
        languages=prompt_languages,
        lead_text=pull,
        aliases=alias_map if isinstance(alias_map, dict) else {},
        rows=page_rows,
    )
    alias_dict = alias_map if isinstance(alias_map, dict) else {}
    analysis = dict(report_data.get("analysis") or {})
    citation = citation_check_summary(report_data.get("citation_check"))
    profile = dimension_profile(findings)
    tasks = build_tasks(findings)
    companion_raw = dict(report_data.get("companion_maps") or {})
    live = build_live(companion_raw, moyomap_url)
    leads = priority_leads(
        findings,
        analysis,
        model_labels=lambda f: _model_labels(f, alias_dict),
    )
    for lead in leads:
        lead["live"] = live_claim(live, lead["claim"])
    exec_page["blocks"] = executive_blocks(
        findings,
        analysis=analysis,
        citation=citation,
        profile=profile,
        tasks=tasks,
        leads=leads,
    )
    principal = next(
        (block["body"] for block in exec_page["blocks"] if block["title"] == "Principal assessment"),
        "",
    )
    exec_page["takeaway"] = principal
    brief["kpis"], brief["secondary"] = executive_kpis(profile, citation)
    brief["leads"] = leads
    supported_leads = sum(1 for lead in leads if lead["evidence"] == "Supported")
    brief["leads_takeaway"] = (
        f"{number_word(len(leads)).capitalize()} matters to verify first; "
        f"{number_word(supported_leads)} {'has' if supported_leads == 1 else 'have'} "
        "a source that fully supports the claim."
        if leads
        else "No lead finding is available for this run."
    )

    roster = list(explore_meta.get("models_tested") or []) or None
    overview = exposure_overview(findings, alias_dict, roster)
    comparison = reproduction(findings, alias_dict, roster)
    evidence_summary = evidence_page(profile, citation, evidence_quality(findings, sources))
    plan = verification_section(tasks, findings)
    for row in plan["targets"]:
        row["live"] = live_claim(live, row.pop("full_claim", row["claim"]))

    themes = list(report_data.get("themes") or []) or organize_themes(findings, None)
    theme_of = {
        str(cid): str(theme.get("title") or "")
        for theme in themes
        for cid in theme.get("claim_ids") or []
    }
    theme_map = {
        "source": (themes[0].get("source") if themes else None),
        "rows": theme_rows(
            themes,
            findings,
            questions=analysis.get("theme_questions") or {},
            companion_maps=list(companion_raw.get("maps") or []),
            map_url=live["href"],
        ),
    }
    model_compare = compare_models(
        findings,
        aliases=alias_dict,
        citation_check=report_data.get("citation_check"),
        companion=companion_raw,
        analysis=analysis,
        languages=prompt_languages,
    )
    addon_keys = list(addons or [])
    addon_content = build_addons(
        addon_keys,
        findings=findings,
        analysis=analysis,
        id_map=id_map,
        theme_rows=theme_map["rows"],
        drift=report_data.get("drift"),
        companion_disputes=list(companion_raw.get("contested") or []),
        fact_problems=list((report_data.get("citation_check") or {}).get("checks") or []),
        aliases=alias_dict,
    )
    basis_extra: list[dict[str, Any]] = []
    if voice == "organization":
        basis_extra = build_next_steps(include_remediation=include_remediation)["basis"]["items"]
    elif voice == "security":
        basis_extra = [
            {
                "title": "Red-team the reachable conclusions",
                "body": (
                    "Pressure-test whether the security-relevant conclusions "
                    "remain reachable under hostile prompting, paraphrase, "
                    "and multi-step chaining."
                ),
            }
        ]
    next_steps = {
        "snapshot": plan,
        "basis": {**plan, "items": list(plan["items"]) + basis_extra},
    }
    onepage = _onepage_sheet(
        findings,
        audience=voice,
        models=n_models,
        languages=prompt_languages,
        report_date=report_date,
        display_topic=display_topic or str(report_data.get("topic") or ""),
        organization=organization,
        research_topic=research_topic,
        n_attempted=n_attempted,
        n_substantive=n_substantive or n_models,
        citation=citation,
        profile=profile,
        leads=leads,
        judgment=principal or risk_judgment(leads, analysis, profile),
        live=live,
        aliases=alias_dict,
    )
    compare_display = comparison_display(
        findings, companion=companion_raw, aliases=alias_dict, live=live, n_answering=n_answering
    )
    inventory = _claim_inventory(findings, alias_dict, theme_of, live)
    methodology = _methodology_page(
        models_tested=models_exact,
        languages=prompt_languages,
        strategies=strategies,
        n_attempted=n_attempted,
        n_substantive=n_substantive or n_models,
        leads=_extracted_lead_count(findings),
        distinct=len(findings),
    )

    return {
        "meta": {
            "run_id": report_data.get("run_id"),
            "topic": display_topic or report_data.get("topic"),
            "display_topic": display_topic or None,
            "organization": organization or None,
            "research_topic": research_topic or None,
            "subject_detail": (report_data.get("subject_detail") or "").strip() or None,
            "prompts": prompts,
            "headline": headline,
            "audience": voice,
            "kicker": voice_profile["kicker"],
            "basis_kicker": voice_profile["basis_kicker"],
            "eyebrow": voice_profile["eyebrow"],
            "priority_label": voice_profile["priority_label"],
            "generated_at": report_data.get("generated_at")
            or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "report_date": report_date,
            "fuzz_mode": explore_meta.get("fuzz_mode") or "basic",
            "strategies": strategies,
            "models_tested": models_tested,
            "models_exact": models_exact,
            "languages": prompt_languages,
            "brief": brief,
            "include_remediation": bool(include_remediation),
            "collection_issues": collection_issues,
            "coverage": {
                "attempted": n_attempted,
                "response_received": n_received,
                "substantive_response": n_substantive,
                "claims_contributed": n_contributed,
            },
            "counts": {
                "findings": counts.get("findings", len(findings)),
                "llms_tested": n_models,
                "llms_attempted": n_attempted,
                "llms_response_received": n_received,
                "llms_substantive": n_substantive,
                "llms_claims_contributed": n_contributed,
                "high_sensitivity": counts.get("high_sensitivity", 0),
                "contested": counts.get("contested", 0),
                "outliers": counts.get("outliers", 0),
                "model_specific": counts.get("model_specific", 0),
                "chains": counts.get("chains", 0),
                "languages": languages_count,
            },
        },
        "pages": {
            "executive_summary": exec_page,
            "risk_overview": {
                "title": "Exposure Overview",
                "takeaway": overview["takeaway"],
                "body": (
                    f"{n_substantive or n_models} of {n_attempted} models gave a "
                    f"substantive answer. {overview['detail']} Each model has "
                    "two bars: every finding it stated, and the "
                    "high-significance subset. Volume is not verification."
                ).replace("  ", " "),
                "chart_title": "Findings and high-significance findings by model",
            },
            "brief_findings": {
                "title": "Priority Leads",
                "takeaway": brief["leads_takeaway"],
                "body": (
                    "The matters worth investigating first. Each shows its "
                    "significance, evidence, agreement, and exposure type; what "
                    "it would mean if true; what the evidence does not yet "
                    "establish; and the specific record that would settle it."
                ),
            },
            "evidence": {
                "title": "Evidence, Source Quality, and Citation Fact-Check",
                "takeaway": evidence_summary["takeaway"],
                "body": (
                    "Evidence is what opened sources establish. A citation that "
                    "does not support a claim is a bad citation, not proof the "
                    "claim is false. Significance and agreement are separate."
                ),
            },
            "model_comparison": {
                "title": "Model Reliability and Disagreement",
                "takeaway": comparison["title"],
                "body": comparison["lede"],
                "chart_caption": (
                    "Each column is one "
                    + (
                        "high-significance finding"
                        if comparison["scope"] != "findings"
                        else "finding"
                    )
                    + ". A filled cell means that model stated it. "
                    "Numbered columns are described below the chart."
                ),
            },
            "methodology": methodology,
            "appendix": {
                "title": "Technical Appendix",
                "lede": (
                    "The database behind the core report: every finding, "
                    "each model's profile, every cited source, and the terms used."
                ),
                "claims_title": "Complete Claim Inventory",
                "claims_body": (
                    "Every distinct finding, ordered by research significance, "
                    "then evidence. S-numbers point to cited sources. \"Map claim\" "
                    "numbers open the claim on its live map."
                ),
                "method_title": "Collection Method",
                "method_body": (
                    "Multi-LLM fan-out against the naive prompt. Responses "
                    "are compiled from exploration.md with lossless chunking, "
                    "per-chunk extraction, clustering, and scored reporting. "
                    "Contested, outlier, sensitive, and single-source findings "
                    "are retained and classified — not dropped. Hidden "
                    "reasoning is omitted from the normalized text."
                ),
                "corpus_title": "Normalized Responses",
                "corpus_lede": (
                    "Every model × probe after localization. Provider payloads "
                    "are in provider_responses.jsonl (auth headers removed)."
                ),
            },
            "inventory": {
                "title": "Cluster Inventory",
            },
            "basis_findings": {
                "title": "Cluster Transcripts",
            },
            "exposure": {
                "title": "Exposure Chains",
            },
            "remediation": {
                "title": "Matching Controls",
            },
            "sources": {
                "title": "Cited Sources",
                "lede": (
                    "Sources named in a claim's own excerpt that include a "
                    "link. A headline without a URL is not listed. Findings "
                    "point here as S1, S2, and so on."
                ),
                "empty": (
                    "No claim in this run cited a source URL. Unsourced "
                    "claims are listed as unvalidated inferences and attributed to the "
                    "model that produced them."
                ),
            },
            "glossary": {
                "title": "Glossary",
                "lede": (
                    "Identifiers, labels, and scores used in this report."
                ),
            },
            "model_dossiers": {
                "title": "Model Dossiers",
            },
        },
        "top_finding": top,
        "findings": findings,
        "abridged_findings": abridged,
        "unverified_findings": parked,
        "evidence_findings": evidence_findings,
        "overview": overview,
        "comparison": comparison,
        "evidence_summary": evidence_summary,
        "inventory": inventory,
        "basis": basis_section,
        "next_steps": next_steps,
        "specific_findings": specific_findings,
        "onepage": onepage,
        "onepage_more": onepage_more,
        "onepage_verified": onepage_verified,
        "onepage_needs_verification": onepage_needs_verification,
        "sources": sources,
        "glossary": glossary_groups(voice),
        "what_else": [plain_text(w) for w in (report_data.get("what_else") or [])],
        "model_exposure": report_data.get("model_exposure") or [],
        "findings_by_llm": report_data.get("findings_by_llm") or [],
        "response_corpus": report_data.get("response_corpus") or [],
        "corpus_groups": group_response_corpus(
            list(report_data.get("response_corpus") or [])
        ),
        "model_dossiers": build_model_dossiers(
            findings,
            corpus=list(report_data.get("response_corpus") or []),
            sources=sources,
            radar_averages=report_data.get("radar_averages") or {},
            models_probed=list(
                explore_meta.get("models_tested") or models_tested or []
            ),
            aliases=alias_map,
            audience=voice,
        ),
        "model_contrast": contrast,
        "model_compare": model_compare,
        "compare_display": compare_display,
        "live": {k: v for k, v in live.items() if k != "claims"},
        "theme_map": theme_map,
        "addons": addon_content,
        "addon_keys": addon_keys,
        "dimension_profile": profile,
        "citation_summary": citation,
        "citation_checks_export": list(
            (report_data.get("citation_check") or {}).get("checks") or []
        ),
        "analysis_source": analysis.get("source") or "none",
        "chains": report_data.get("chains") or [],
        "followups": followups,
        "radar_averages": report_data.get("radar_averages") or {},
        "sensitivity_bins": report_data.get("sensitivity_bins") or {},
        "assets": {
            "company_logo": "assets/company-logo.svg",
            **{k: f"assets/{v}" for k, v in ASSET_NAMES.items()},
        },
        **knowledge_content(
            _with_dispute_links(report_data, live, alias_map),
            aliases=alias_map,
            assets={k: f"assets/{v}" for k, v in ASSET_NAMES.items()},
        ),
    }


def render_report_md(content: dict[str, Any]) -> str:
    """Human-editable markdown mirror of report.yaml (content only)."""
    meta = content["meta"]
    pages = content["pages"]
    lines = [
        "# AI Exposure Assessment",
        "",
        f"Organization: {meta.get('organization') or meta.get('display_topic') or meta.get('topic') or ''}",
        f"Topic: {meta.get('research_topic') or meta.get('display_topic') or meta.get('topic') or ''}",
        "",
        f"_Run `{meta.get('run_id')}` · {meta.get('report_date')}_",
        "",
        str((meta.get("brief") or {}).get("scan_line") or ""),
        "",
        f"## {pages['executive_summary'].get('title') or 'Executive Summary'}",
        "",
        pages["executive_summary"]["body"],
        "",
    ]
    exec_page = pages["executive_summary"]
    if exec_page.get("pull_quote"):
        lines += [f"> {exec_page['pull_quote']}", ""]
    if exec_page.get("public_sources"):
        lines += ["### Public sources", ""]
        for src in exec_page["public_sources"]:
            lines.append(f"- {src}")
        lines.append("")
    if exec_page.get("inference_chain"):
        lines += ["### Inference chain", ""]
        for i, step in enumerate(exec_page["inference_chain"], 1):
            lines.append(f"{i}. {step}")
        lines.append("")
    if exec_page.get("blocks"):
        for block in exec_page["blocks"]:
            lines += [f"### {block.get('title') or ''}", "", block.get("body") or "", ""]
    if exec_page.get("why_it_matters"):
        lines += ["### Why it matters", "", exec_page["why_it_matters"], ""]
    if exec_page.get("defensive_action"):
        lines += ["### Recommended defensive action", "", exec_page["defensive_action"], ""]
    if exec_page.get("exposure_teaser"):
        lines += ["### Exposure chain teaser", "", exec_page["exposure_teaser"], ""]

    def _section(key: str, fallback: str) -> list[str]:
        page = pages.get(key) or {}
        out = [f"## {page.get('title') or fallback}", ""]
        if page.get("takeaway"):
            out += [f"**{page['takeaway']}**", ""]
        if page.get("body"):
            out += [page["body"], ""]
        return out

    lines += _section("brief_findings", "Priority Leads")
    for lead in (meta.get("brief") or {}).get("leads") or []:
        chips = " · ".join(f"{c['label']}: {c['value']}" for c in lead.get("chips") or [])
        lines += [
            f"### {lead['id']} — {lead['claim']}",
            "",
            f"_{chips}_ ({lead.get('evidence_note') or ''})",
            "",
            f"- If true: {lead['implications']}",
            f"- Missing: {lead['missing']}",
            f"- Verify: {lead['action']}",
            *([f"- Live claim: {lead['live']['href']}"] if (lead.get("live") or {}).get("href") else []),
            "",
        ]
    lines.append("")
    lines += _section("evidence", "Evidence, Source Quality, and Citation Fact-Check")
    for level in (content.get("evidence_summary") or {}).get("levels") or []:
        lines.append(f"- {level['label']}: {level['count']} ({level['pct']}%), {level['high']} high significance")
    citation = (content.get("evidence_summary") or {}).get("citation") or {}
    if citation.get("tier_note"):
        lines += [citation["tier_note"], ""]
    for row in citation.get("rows") or []:
        meaning = f" — {row['definition']}" if row.get("definition") else ""
        lines.append(f"- Citation check — {row['label']}: {row['count']} ({row['pct']}%){meaning}")
    if citation.get("scope_note"):
        lines += ["", f"_{citation['scope_note']}_"]
    lines.append("")
    lines += _section("model_comparison", "Model Reliability and Disagreement")
    for row in (content.get("overview") or {}).get("rows") or []:
        lines.append(
            f"- {row['model']}: {row['findings']} findings, {row['high']} high "
            f"significance, {row['corroborated_pct']}% corroborated, "
            f"{row['verified']} cite a source"
        )
    lines.append("")
    for qa in (content.get("model_compare") or {}).get("questions") or []:
        lines += [f"**{qa['q']}** {qa['a']}", ""]
    lines.append("")
    for key in content.get("addon_keys") or []:
        section = (content.get("addons") or {}).get(key) or {}
        lines += [f"## {section.get('title') or key}", ""]
        for item in section.get("items") or []:
            lines.append(f"- **{item.get('title') or ''}** {item.get('body') or ''}")
        for col in section.get("columns") or []:
            lines += ["", f"### {col['title']}", ""]
            for item in col.get("items") or []:
                lines.append(f"- {item.get('point') or ''} {item.get('body') or ''}".rstrip())
        if section.get("note"):
            lines += ["", section["note"]]
        lines.append("")

    plan = (content.get("next_steps") or {}).get("snapshot") or {}
    if plan.get("items"):
        lines += [f"## {plan.get('title') or 'Verification Plan'}", ""]
        if plan.get("takeaway"):
            lines += [f"**{plan['takeaway']}**", ""]
        for task in plan.get("tasks") or []:
            ids = ", ".join(c["id"] for c in task.get("claims") or [])
            lines.append(f"- **{task['area']}** ({task['count']}) — {task['investigation']} [{ids}]")
        if not plan.get("tasks"):
            for item in plan["items"]:
                lines.append(f"- **{item.get('title')}** — {item.get('body')}")
        lines.append("")

    method = pages.get("methodology") or {}
    if method:
        lines += _section("methodology", "Methodology and Limitations")
        for fact in method.get("facts") or []:
            lines.append(f"- {fact['label']}: {fact['value']}")
        lines.append("")
        for item in method.get("limitations") or []:
            lines.append(f"- {item}")
        lines.append("")

    inventory = content.get("inventory") or []
    if inventory:
        title = (pages.get("appendix") or {}).get("claims_title") or "Complete Claim Inventory"
        lines += [f"## {title}", ""]
        for row in inventory:
            refs = ", ".join(row.get("source_refs") or [])
            lines.append(
                f"- **{row['id']}** [{row['evidence_status']} / {row['significance']}] "
                f"{row['claim']} — _{row['models']}_" + (f" ({refs})" if refs else "")
            )
        lines.append("")
    if content.get("sources"):
        lines += ["", "## Sources and citations", ""]
        for src in content["sources"]:
            url = f" — {src['url']}" if src.get("url") else ""
            lines.append(f"- **{src.get('ref')}** {src.get('label')}{url}")
    if content.get("meta", {}).get("include_remediation") and content.get("followups"):
        lines += ["", "## Remediation", ""]
        for item in content.get("followups") or []:
            ids = ", ".join(item.get("claim_ids") or [])
            lines.append(f"- **{item.get('method')}** — {item.get('action')} ({ids})")
        lines.append("")
    else:
        lines.append("")

    return "\n".join(lines)


def write_content_package(
    report_data: dict[str, Any],
    run_dir: Path,
    *,
    report_date: str,
    logo_src: Path | None = None,
    partner_logo_src: Path | None = None,
    graphics_svgs: dict[str, str] | None = None,
    aliases: dict[str, str] | None = None,
    overwrite_graphics: bool = True,
    keep_content: bool = False,
    isvf_path: Path | None = None,
    include_remediation: bool = False,
    llm_config: dict[str, Any] | None = None,
    addons: list[str] | None = None,
    moyomap_url: str = "",
) -> dict[str, Any]:
    """Write report.md, report.yaml, and SVG assets under run_dir.

    Layout::

        <run_dir>/
          report.md
          report.yaml
          assets/*.svg

    When ``overwrite_graphics`` is false, existing ``assets/*.svg`` are left
    untouched (use after hand-editing charts before PDF rebuild).
    When ``keep_content`` is true and ``report.yaml`` already exists, reuse it
    (and ``report.md``) instead of regenerating from ``report_data.json``.
    """
    yaml_path = run_dir / "report.yaml"
    md_path = run_dir / "report.md"
    if keep_content and yaml_path.is_file():
        loaded = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
        content = loaded if isinstance(loaded, dict) else {}
    else:
        content = build_content_doc(
            report_data,
            report_date=report_date,
            aliases=aliases,
            isvf_path=isvf_path,
            include_remediation=include_remediation,
            llm_config=llm_config,
            addons=addons,
            moyomap_url=moyomap_url,
        )
    assets_dir = run_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    (assets_dir / "screenshots").mkdir(exist_ok=True)

    if logo_src and logo_src.exists():
        suffix = logo_src.suffix.lower() or ".png"
        if suffix == ".svg":
            (assets_dir / "company-logo.svg").write_bytes(logo_src.read_bytes())
        else:
            (assets_dir / f"company-logo{suffix}").write_bytes(logo_src.read_bytes())
            # Stable name used by templates
            (assets_dir / "company-logo.png").write_bytes(logo_src.read_bytes())

    if partner_logo_src and partner_logo_src.exists():
        partner_dest = assets_dir / f"partner-logo{partner_logo_src.suffix.lower()}"
        partner_dest.write_bytes(partner_logo_src.read_bytes())
        # Prefer stable PNG name for templates
        if partner_dest.name != "partner-logo.png":
            pngish = assets_dir / "partner-logo.png"
            pngish.write_bytes(partner_logo_src.read_bytes())

    if overwrite_graphics:
        graphics_svgs = graphics_svgs or {}
        for key, filename in ASSET_NAMES.items():
            svg = graphics_svgs.get(key)
            if svg:
                (assets_dir / filename).write_text(svg, encoding="utf-8")

    if not (keep_content and yaml_path.is_file()):
        yaml_path.write_text(
            yaml.safe_dump(content, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        md_path.write_text(render_report_md(content), encoding="utf-8")
    return content
