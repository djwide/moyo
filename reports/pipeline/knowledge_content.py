"""Report content for the knowledge, map-exhibit, fact-check, and drift pages.

Merged into the content document by :func:`pipeline.content.build_content_doc`.
Exhibits are numbered in reading order so the written report can refer to
"Exhibit 3" and the PDF figure carries the same number.
"""

from __future__ import annotations

from typing import Any

from graphics.style import short_model_name

from .companion_maps import provider_label
from .counts import citation_rate
from .drift import drift_takeaway
from .factcheck import OUTCOME_LABELS, fact_check_detail, fact_check_takeaway
from .analysis import fallback_reconstruction
from .knowledge import MODE_LABELS, knowledge_takeaway

FIGURE_ORDER = (
    # (key, title, caption)
    ("knowledge_by_model", "How each model produced its findings",
     "Findings per model, split by how the model produced them: generated without web search "
     "(from training data), surfaced with web search, or a model-generated inference."),
    ("agreement_histogram", "How many models agree",
     "Each bar counts findings stated by that many models. Findings right of the dashed line "
     "were stated by more than half of the models that answered."),
    ("inference_chains", "Model-generated inferences, and what they rest on",
     "Conclusions the models drew themselves (right) and the premises behind each (left). Solid "
     "boxes are premises the model stated; dashed boxes are premises reconstructed by a separate "
     "analysis call and are not the model's words. These are reasoning, not established facts."),
    ("citation_accuracy", "Do the cited sources say what the models claim?",
     "Every bar is one model's cited sources. Each source was opened and read against the "
     "claim it was cited for. The figure at the end is fully "
     "supporting citations out of those judged; unread pages are left out."),
    ("drift", "What changed since the last scan",
     "Per model: findings no longer stated (left of the line), stated again, and new."),
)

# Disagreement page figures, numbered after the knowledge figures. Only shown
# when the report has companion maps.
DISAGREEMENT_FIGURES = (
    ("model_contest", "How often other providers dispute each model",
     "Rows are the model that stated a claim; columns are the reviewing model. Each cell is the "
     "share of reviewed claims the reviewer disputed, with the counts beneath. A reviewer never "
     "judges a claim stated by a model from its own provider."),
    ("bad_citations", "Which models cite badly",
     "Share of each model's cited sources that a model from another provider found wrong or "
     "dead, from the scan's fact-check and the companion map checks combined."),
)


def _models(names: list[str] | None, aliases: dict[str, str]) -> list[str]:
    return list(dict.fromkeys(short_model_name(str(n), aliases) for n in names or [] if str(n).strip()))


def build_exhibits(
    report_data: dict[str, Any],
    graphics: dict[str, str] | None = None,
    *,
    assets: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Numbered exhibits: map exhibits first, then the knowledge figures."""
    exhibits: list[dict[str, Any]] = []
    have = set(graphics or {}) | set((report_data.get("graphics") or {}).keys())
    for row in report_data.get("map_exhibits") or []:
        exhibits.append(
            {
                "key": row["key"],
                "title": row.get("title") or "Knowledge map",
                "caption": row.get("caption") or "",
                "asset": row.get("asset"),
                "group": "map",
            }
        )
    for key, title, caption in FIGURE_ORDER:
        if key not in have:
            continue
        exhibits.append(
            {
                "key": key,
                "title": title,
                "caption": caption,
                "asset": (assets or {}).get(key),
                "group": "knowledge" if key != "citation_accuracy" else "fact_check",
            }
        )
    if (report_data.get("companion_maps") or {}).get("maps"):
        for key, title, caption in DISAGREEMENT_FIGURES:
            if key not in have:
                continue
            exhibits.append(
                {
                    "key": key,
                    "title": title,
                    "caption": caption,
                    "asset": (assets or {}).get(key),
                    "group": "disagreement",
                }
            )
        for row in report_data.get("companion_map_exhibits") or []:
            exhibits.append(
                {
                    "key": row["key"],
                    "title": row.get("title") or "Companion map",
                    "caption": row.get("caption") or "",
                    "asset": row.get("asset"),
                    "href": row.get("href") or "",
                    "group": "companion_map",
                }
            )
    # Reserved for content / model-comparison graphics (future graphics API):
    # rows {key, title, caption, asset} render on the Cross-Model Comparison page.
    for row in report_data.get("model_compare_exhibits") or []:
        if row.get("key"):
            exhibits.append(
                {
                    "key": row["key"],
                    "title": row.get("title") or "Model comparison",
                    "caption": row.get("caption") or "",
                    "asset": row.get("asset"),
                    "group": "model_compare",
                }
            )
    for number, exhibit in enumerate(exhibits, start=1):
        exhibit["number"] = number
        exhibit["label"] = f"Exhibit {number}"
    return exhibits


def knowledge_content(
    report_data: dict[str, Any],
    *,
    aliases: dict[str, str] | None = None,
    assets: dict[str, str] | None = None,
) -> dict[str, Any]:
    aliases = aliases or {}
    profile = dict(report_data.get("knowledge") or {})
    fact = dict(report_data.get("citation_check") or {})
    drift = dict(report_data.get("drift") or {})
    out: dict[str, Any] = {
        "exhibits": build_exhibits(report_data, assets=assets),
        "knowledge": None,
        "fact_check": None,
        "drift": None,
        "disagreement": None,
    }
    exhibit_no = {e["key"]: e["label"] for e in out["exhibits"]}
    out["exhibit_numbers"] = exhibit_no

    if profile.get("total"):
        modes = profile.get("modes") or {}
        total = int(profile.get("total") or 0)
        out["knowledge"] = {
            "title": "What the AIs Know and Infer",
            "takeaway": knowledge_takeaway(profile),
            "probes_used": bool(profile.get("probes_used")),
            "tiles": [
                {
                    "key": mode,
                    "label": MODE_LABELS[mode],
                    "value": int(modes.get(mode) or 0),
                    "share": round(100 * int(modes.get(mode) or 0) / total) if total else 0,
                }
                for mode in ("recalled", "retrieved", "inferred")
            ],
            "consensus": profile.get("consensus") or {},
            "models_answering": profile.get("models_answering") or 0,
            "inferences": [
                {
                    **row,
                    "models": _models(row.get("models"), aliases),
                    # Reconstructed reasoning is a separate analysis call; never
                    # mixed into the premises the model stated.
                    "reconstructed": bool(row.get("reconstruction")),
                    "reconstruction": row.get("reconstruction") or fallback_reconstruction(row),
                }
                for row in profile.get("inferences") or []
            ],
            "unclassified": int(profile.get("unclassified") or 0),
            "method": (
                "Each model answered the question three ways: a normal answer (with hosted web "
                "search where the model supports it), a closed-book answer with search turned "
                "off, and a reasoning probe asking what can be inferred and from which facts. "
                "A finding counts as generated without web search if any model stated it with "
                "search turned off."
                if profile.get("probes_used")
                else "A finding counts as generated without web search when a model without web "
                "search stated it, and as surfaced with web search when it appeared only in answers "
                "that used web search. Closed-book and "
                "inference probes were not run for this scan."
            ),
        }

    if fact.get("checked"):
        problems = [
            row for row in fact.get("checks") or []
            if row.get("outcome") in {"contradicted", "unsupported", "fabricated", "broken"}
        ]
        order = {"contradicted": 0, "fabricated": 1, "unsupported": 2, "broken": 3}
        problems.sort(key=lambda row: order.get(str(row.get("outcome")), 9))
        confirmed = [
            row for row in fact.get("checks") or []
            if row.get("outcome") == "supported" and row.get("quote")
        ]
        out["fact_check"] = {
            "title": "Citation Fact-Check",
            "takeaway": fact_check_takeaway(fact),
            "lede": fact_check_detail(fact),
            "totals": [
                {"key": key, "label": OUTCOME_LABELS[key], "value": int((fact.get("totals") or {}).get(key) or 0)}
                for key in OUTCOME_LABELS
                if int((fact.get("totals") or {}).get(key) or 0)
            ],
            "accuracy_pct": (
                round(100 * float(fact["accuracy"])) if fact.get("accuracy") is not None else None
            ),
            "denominator_note": citation_denominator_note(fact),
            "by_model": [
                {
                    **row,
                    **{k: v for k, v in citation_rate(row).items() if k in {"judged", "unjudged", "label"}},
                    "display": short_model_name(str(row.get("model") or ""), aliases),
                    "accuracy_pct": round(100 * float(row["accuracy"])) if row.get("accuracy") is not None else None,
                }
                for row in fact.get("by_model") or []
            ],
            "problems": [
                {**row, "models": _models(row.get("models"), aliases), "checked_by": _checked_by(row)}
                for row in problems[:8]
            ],
            "confirmed": [
                {**row, "models": _models(row.get("models"), aliases)} for row in confirmed[:4]
            ],
            "budget": fact.get("budget"),
            "independent": any(row.get("independence") for row in fact.get("checks") or []),
            "no_independent_checker": int(fact.get("no_independent_checker") or 0),
            "tier_note": (
                "Citation confirmation tiers: Fully supports means the opened page states the claim. "
                "Partly supports means it states only part. Does not support and Contradicts mean "
                "the page fails the claim. Broken or nonexistent link means the page could not be "
                "opened. Paywalled or unreadable pages are reported and left unjudged."
            ),
            "method": (
                "We opened each cited page (HTTPS only), read the passages closest to the claim, "
                + (
                    "and asked a model from a different provider than every model that stated the "
                    "claim whether the page supports it, quoting the deciding sentence. "
                    if any(row.get("independence") for row in fact.get("checks") or [])
                    else "and asked a separate model whether the page supports it, quoting the "
                    "deciding sentence. "
                )
                + "A quote that is not on the page is discarded and the verdict lowered. "
                f"Up to {fact.get('budget') or 40} citations are checked per report, highest-ranked "
                "findings first. Paywalled pages are reported but not judged."
            ),
        }

    companion = dict(report_data.get("companion_maps") or {})
    if companion.get("maps"):
        out["disagreement"] = disagreement_content(companion, out["exhibits"])

    if drift:
        out["drift"] = {
            "title": "Change Since the Last Scan",
            "takeaway": drift_takeaway(drift),
            "new_examples": [
                {**row, "models": _models(row.get("models"), aliases)} for row in drift.get("new_examples") or []
            ],
            "dropped_examples": [
                {**row, "models": _models(row.get("models"), aliases)} for row in drift.get("dropped_examples") or []
            ],
        }
    return out


def citation_denominator_note(fact: dict[str, Any]) -> str:
    """Why the per-model rows do not add up to the headline."""
    rate = citation_rate(fact.get("totals") or {})
    by_model = fact.get("by_model") or []
    in_rows = sum(int(r.get("checked") or 0) for r in by_model)
    checked = int(fact.get("checked") or 0)
    note = (
        "Percentages are fully supporting citations out of those judged. Partial support does not "
        "count as support, and pages that could not be read are left out of the denominator."
    )
    if in_rows > checked:
        note += (
            f" A citation used by several models counts once for each, so the model rows add up to "
            f"{in_rows}, not the {checked} citations checked ({rate['judged']} judged)."
        )
    elif in_rows < checked:
        note += (
            f" {checked - in_rows} of the {checked} citations had no independent checker and are "
            "not credited to any model."
        )
    return note


def _checked_by(row: dict[str, Any]) -> str | None:
    """"Anthropic" for a cross-provider check; ``None`` when not recorded."""
    if row.get("independence") == "none":
        return "no independent checker"
    provider = str(row.get("checker_provider") or "").strip()
    return provider_label(provider) if provider else None


def disagreement_content(companion: dict[str, Any], exhibits: list[dict[str, Any]]) -> dict[str, Any]:
    """Content for the "Where the Models Disagree and Cite Badly" page."""
    contest = companion.get("contest") or {}
    pool = companion.get("checker_pool") or []
    maps = []
    by_key = {e["key"]: e for e in exhibits}
    for index, row in enumerate(companion.get("maps") or [], start=1):
        exhibit = by_key.get(f"map_companion_{index}")
        expansion = row.get("expansion") or {}
        maps.append(
            {
                "label": row.get("label"),
                "kind": row.get("kind"),
                "kind_label": "Model view" if row.get("kind") == "model" else "Theme deep dive",
                "href": row.get("href"),
                "status": row.get("status"),
                "claim_count": row.get("claim_count") or 0,
                "scan_claims": row.get("scan_claims") or 0,
                "expansion_claims": row.get("expansion_claims") or 0,
                "expansion_timed_out": bool(expansion.get("timedOut")),
                "reviews": row.get("reviews") or 0,
                "exhibit": exhibit,
            }
        )
    providers = sorted({p.get("provider_label") for p in pool if p.get("provider_label")})
    method = (
        "Each companion map is a slice of this scan, built without a new scan: one map per "
        "frontier model holding the claims that model stated, and deep-dive maps for the "
        "largest themes, which can add claims from a follow-up investigation. Every claim was then "
        "reviewed by a model from a provider that did not state it, and its cited "
        "pages were opened and checked the same way. A provider never reviews or checks its "
        "own model's claims; those checks are left out of every score."
    )
    if providers:
        method += f" Reviewers came from: {', '.join(providers)}."
    return {
        "title": "Model Reliability and Disagreement",
        "takeaway": companion.get("takeaway") or "",
        "contest_by_model": contest.get("by_stated_model") or [],
        "contested": companion.get("contested") or [],
        "bad_citations": companion.get("bad_citations") or [],
        "no_independent_checker": int(companion.get("no_independent_checker") or 0),
        "excluded_checks": int(companion.get("excluded_checks") or 0),
        "same_provider_excluded": int(contest.get("same_provider_excluded") or 0),
        "maps": maps,
        "errors": companion.get("errors") or [],
        "method": method,
    }
