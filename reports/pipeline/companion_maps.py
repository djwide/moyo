"""[3f] Companion MoyoMaps: where the models disagree and where they cite badly.

The worker slices this scan into a few real MoyoMaps (one per frontier model,
plus deep-dive theme maps), runs cross-provider second opinions and citation
checks on them, and writes ``companion_maps.json`` into the run dir. This
module turns that file into ``report_data["companion_maps"]``:

- per-map summary and a ``tree_layout``-shaped dict for the map exhibits;
- cross-model agreement between the per-model maps (``drift.match_findings``);
- a stated-by × reviewer contest matrix and the top contested claims, merged
  with the scan's own ``model_contrast`` disagreements;
- bad citations per model, from the scan fact-check and the map checks.

Independence rule: a check only counts toward a model's score when it was made
by a model from a different provider (``independence == "cross_provider"``).
Same-provider or unattributed checks are shown nowhere in the scores.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable, Mapping

from graphics.style import short_model_name

from .drift import match_findings
from .live_links import claim_links, public_map_href

FILENAME = "companion_maps.json"
ROOT = "root"
MAX_CONTESTED = 6
MIN_SAMPLE = 3  # reviews / judged citations before a model is named in the takeaway

PROVIDER_LABELS = {
    "openai": "OpenAI",
    "anthropic": "Anthropic",
    "google": "Google",
    "xai": "xAI",
    "deepseek": "DeepSeek",
    "mistral": "Mistral",
    "meta": "Meta",
    "perplexity": "Perplexity",
    "other": "another provider",
}
_PROVIDER_PATTERNS = (
    ("openai", re.compile(r"openai|chatgpt|\bgpt|\bo[134](?:-|\b)")),
    ("anthropic", re.compile(r"anthropic|claude")),
    ("google", re.compile(r"google|gemini|gemma|palm")),
    ("xai", re.compile(r"\bxai\b|x\.ai|grok")),
    ("deepseek", re.compile(r"deepseek")),
    ("mistral", re.compile(r"mistral|mixtral")),
    ("meta", re.compile(r"\bmeta\b|llama")),
    ("perplexity", re.compile(r"perplexity|sonar")),
)

# Map citation-check status / support → scan fact-check outcome buckets.
BUCKETS = ("supported", "partial", "wrong", "dead", "unknown")
_SCAN_BUCKET = {
    "supported": "supported",
    "partial": "partial",
    "unsupported": "wrong",
    "contradicted": "wrong",
    "broken": "dead",
    "fabricated": "dead",
    "blocked": "unknown",
    "unreadable": "unknown",
}
# For map exhibits: bucket → a scan outcome the map_tree icons understand.
_BUCKET_OUTCOME = {
    "supported": "supported",
    "partial": "partial",
    "wrong": "unsupported",
    "dead": "broken",
    "unknown": "unreadable",
}


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def provider_for(model: str | None) -> str:
    """Provider id for a model label or id (``other`` when unknown).

    Uses the worker's mapping (``moyo.llm.cross_provider``) so the report and the
    checker picker always agree; the local patterns are only a fallback.
    """
    try:
        from moyo.llm.cross_provider import provider_for_model
    except Exception:  # pragma: no cover - reports run without the moyo package
        provider_for_model = None
    if provider_for_model is not None:
        return provider_for_model(str(model or ""))
    text = str(model or "").strip().lower()
    if not text:
        return "other"
    for provider, pattern in _PROVIDER_PATTERNS:
        if pattern.search(text):
            return provider
    return "other"


def provider_label(provider: str | None) -> str:
    key = str(provider or "").strip().lower()
    return PROVIDER_LABELS.get(key, key.capitalize() if key else PROVIDER_LABELS["other"])


def _fingerprint(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(text or "").lower()))


def _short(models: Iterable[Any], aliases: Mapping[str, str]) -> list[str]:
    out: list[str] = []
    for model in models or []:
        name = short_model_name(str(model), dict(aliases)) if str(model).strip() else ""
        if name and name not in out:
            out.append(name)
    return out


def _str_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(v) for v in value if str(v).strip()]


def _map_check_bucket(check: Mapping[str, Any]) -> str:
    status = str(check.get("status") or "")
    support = str(check.get("support") or "")
    if status == "support_verified" or support == "supports":
        return "supported"
    if status == "citation_discrepancy" or support == "insufficient":
        return "wrong"
    if status == "source_inaccessible":
        return "dead"
    return "unknown"


def load_companion_maps(run_dir: Path) -> dict[str, Any] | None:
    """Parsed ``companion_maps.json``, or ``None`` when absent or unusable."""
    path = Path(run_dir) / FILENAME
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("maps"), list):
        return None
    return data


# --------------------------------------------------------------------------
# Per map
# --------------------------------------------------------------------------


def map_tree_layout(map_row: Mapping[str, Any], *, topic: str = "") -> dict[str, Any]:
    """A ``tree_layout``-shaped dict built from the map's claim ``parentId``s.

    Top-level claims that have children become themes (sections); childless
    top-level claims hang off the root and render as "Other findings".
    """
    claims = [c for c in map_row.get("claims") or [] if isinstance(c, Mapping) and c.get("id")]
    ids = {str(c["id"]) for c in claims}
    parent_of = {
        str(c["id"]): (str(c.get("parentId") or "") if str(c.get("parentId") or "") in ids else ROOT)
        for c in claims
    }
    has_children = {p for p in parent_of.values() if p != ROOT}
    nodes: list[dict[str, Any]] = []
    for claim in claims:
        cid = str(claim["id"])
        parent = parent_of[cid]
        if parent == ROOT and cid in has_children:
            title = str(claim.get("title") or claim.get("claim") or "Theme")
            nodes.append({"id": cid, "kind": "section", "title": title[:90], "parent": ROOT})
        else:
            nodes.append({"id": cid, "kind": "claim", "parent": parent})
    title = topic or str(map_row.get("theme") or map_row.get("label") or "")
    return {"version": 1, "topic": title, "root": ROOT, "nodes": nodes}


def map_tree_findings(
    map_row: Mapping[str, Any],
    scan_by_text: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Finding rows for :class:`graphics.map_tree.MapTree`.

    Knowledge mode is carried over from the matching scan finding (same text);
    map citation checks become fact-check outcomes for the exhibit icons.
    """
    scan_by_text = scan_by_text or {}
    checks_by_node: dict[str, list[dict[str, Any]]] = {}
    for check in map_row.get("citationChecks") or []:
        if not isinstance(check, Mapping):
            continue
        bucket = _map_check_bucket(check)
        checks_by_node.setdefault(str(check.get("nodeId") or ""), []).append(
            {"url": check.get("url"), "outcome": _BUCKET_OUTCOME[bucket]}
        )
    rows: list[dict[str, Any]] = []
    for claim in map_row.get("claims") or []:
        if not isinstance(claim, Mapping) or not claim.get("id"):
            continue
        cid = str(claim["id"])
        scan = scan_by_text.get(_fingerprint(str(claim.get("claim") or ""))) or {}
        rows.append(
            {
                "claim_id": cid,
                "claim": claim.get("claim") or "",
                "source_models": _str_list(claim.get("sourceModels")),
                "knowledge_mode": scan.get("knowledge_mode"),
                "citation_checks": checks_by_node.get(cid) or [],
            }
        )
    return rows


def _map_summary(map_row: Mapping[str, Any], aliases: Mapping[str, str]) -> dict[str, Any]:
    claims = [c for c in map_row.get("claims") or [] if isinstance(c, Mapping)]
    buckets = {key: 0 for key in BUCKETS}
    for check in map_row.get("citationChecks") or []:
        if isinstance(check, Mapping):
            buckets[_map_check_bucket(check)] += 1
    expansion = map_row.get("expansion") if isinstance(map_row.get("expansion"), Mapping) else None
    model = str(map_row.get("model") or "")
    return {
        "kind": str(map_row.get("kind") or ""),
        "label": str(map_row.get("label") or map_row.get("theme") or model or "Map"),
        "model": model or None,
        "model_display": short_model_name(model, dict(aliases)) if model else None,
        "provider": map_row.get("provider") or (provider_for(model) if model else None),
        "theme": map_row.get("theme") or None,
        "map_id": str(map_row.get("mapId") or ""),
        "href": public_map_href(map_row.get("href")),
        "status": str(map_row.get("status") or "ready"),
        "claim_count": len(claims),
        "scan_claims": sum(1 for c in claims if str(c.get("origin") or "scan") == "scan"),
        "expansion_claims": sum(1 for c in claims if str(c.get("origin") or "") == "expansion"),
        "expansion": dict(expansion) if expansion else None,
        "citation_counts": buckets,
        "reviews": sum(
            len([f for f in run.get("findings") or [] if isinstance(f, Mapping)])
            for run in map_row.get("secondOpinions") or []
            if isinstance(run, Mapping)
        ),
    }


# --------------------------------------------------------------------------
# Cross-model agreement (per-model maps)
# --------------------------------------------------------------------------


def model_agreement(maps: list[Mapping[str, Any]], aliases: Mapping[str, str]) -> dict[str, Any]:
    """Pairwise shared-claim counts between the per-model maps."""
    model_maps = [m for m in maps if str(m.get("kind") or "") == "model" and m.get("model")]
    labels = [short_model_name(str(m["model"]), dict(aliases)) for m in model_maps]
    rows = [
        [{"claim": c.get("claim") or ""} for c in m.get("claims") or [] if isinstance(c, Mapping)]
        for m in model_maps
    ]
    n = len(model_maps)
    shared = [[0] * n for _ in range(n)]
    share = [[None] * n for _ in range(n)]
    for i in range(n):
        shared[i][i] = len(rows[i])
        share[i][i] = 1.0 if rows[i] else None
        for j in range(i + 1, n):
            count = len(match_findings(rows[i], rows[j]))
            union = len(rows[i]) + len(rows[j]) - count
            shared[i][j] = shared[j][i] = count
            share[i][j] = share[j][i] = round(count / union, 3) if union else None
    pairs = sorted(
        (
            {"a": labels[i], "b": labels[j], "shared": shared[i][j], "share": share[i][j]}
            for i in range(n)
            for j in range(i + 1, n)
        ),
        key=lambda row: (row["share"] is None, row["share"] or 0),
    )
    return {"models": labels, "shared": shared, "share": share, "least_overlap": pairs[:1]}


# --------------------------------------------------------------------------
# Disagreement: second-opinion contests
# --------------------------------------------------------------------------


def _claim_index(maps: list[Mapping[str, Any]]) -> dict[tuple[int, str], Mapping[str, Any]]:
    index: dict[tuple[int, str], Mapping[str, Any]] = {}
    for m_index, map_row in enumerate(maps):
        for claim in map_row.get("claims") or []:
            if isinstance(claim, Mapping) and claim.get("id"):
                index[(m_index, str(claim["id"]))] = claim
    return index


def contest_matrix(maps: list[Mapping[str, Any]], aliases: Mapping[str, str]) -> dict[str, Any]:
    """Stated-by model × reviewer model: reviewed and contested claim counts.

    A claim reviewed by the same reviewer on two maps counts once. Reviews by
    a model from the same provider as a stating model are excluded from that
    model's row and counted in ``same_provider_excluded``.
    """
    claims = _claim_index(maps)
    seen: set[tuple[str, str, str]] = set()
    cells: dict[tuple[str, str], dict[str, int]] = {}
    stated_order: list[str] = []
    reviewer_order: list[str] = []
    reviewer_provider: dict[str, str] = {}
    excluded = 0
    for m_index, map_row in enumerate(maps):
        for run in map_row.get("secondOpinions") or []:
            if not isinstance(run, Mapping):
                continue
            reviewer_raw = str(run.get("reviewerModel") or "")
            if not reviewer_raw:
                continue
            reviewer = short_model_name(reviewer_raw, dict(aliases))
            r_provider = str(run.get("reviewerProvider") or provider_for(reviewer_raw))
            reviewer_provider.setdefault(reviewer, r_provider)
            for finding in run.get("findings") or []:
                if not isinstance(finding, Mapping):
                    continue
                verdict = str(finding.get("verdict") or "")
                if verdict not in {"agree", "contest"}:
                    continue  # unsure is not a review outcome
                claim = claims.get((m_index, str(finding.get("nodeId") or "")))
                if not claim:
                    continue
                print_key = _fingerprint(str(claim.get("claim") or ""))
                for stated_raw in _str_list(claim.get("sourceModels")):
                    stated = short_model_name(stated_raw, dict(aliases))
                    key = (print_key, stated, reviewer)
                    if key in seen:
                        continue
                    seen.add(key)
                    if provider_for(stated_raw) == r_provider and r_provider != "other":
                        excluded += 1
                        continue
                    if stated not in stated_order:
                        stated_order.append(stated)
                    if reviewer not in reviewer_order:
                        reviewer_order.append(reviewer)
                    cell = cells.setdefault((stated, reviewer), {"reviewed": 0, "contested": 0})
                    cell["reviewed"] += 1
                    cell["contested"] += verdict == "contest"
    matrix = []
    for stated in stated_order:
        row = []
        for reviewer in reviewer_order:
            cell = cells.get((stated, reviewer))
            row.append(
                {
                    "reviewed": cell["reviewed"],
                    "contested": cell["contested"],
                    "rate": round(cell["contested"] / cell["reviewed"], 3),
                }
                if cell
                else None
            )
        matrix.append(row)
    totals = []
    for i, stated in enumerate(stated_order):
        reviewed = sum(c["reviewed"] for c in matrix[i] if c)
        contested = sum(c["contested"] for c in matrix[i] if c)
        totals.append(
            {
                "model": stated,
                "reviewed": reviewed,
                "contested": contested,
                "rate": round(contested / reviewed, 3) if reviewed else None,
            }
        )
    return {
        "stated": stated_order,
        "reviewers": [
            {"model": r, "provider": reviewer_provider.get(r), "provider_label": provider_label(reviewer_provider.get(r))}
            for r in reviewer_order
        ],
        "cells": matrix,
        "by_stated_model": totals,
        "same_provider_excluded": excluded,
    }


def contested_claims(
    maps: list[Mapping[str, Any]],
    model_contrast: Mapping[str, Any] | None,
    aliases: Mapping[str, str],
    *,
    limit: int = MAX_CONTESTED,
) -> list[dict[str, Any]]:
    """Second-opinion contests, merged per claim, plus scan disagreements."""
    claims = _claim_index(maps)
    merged: dict[str, dict[str, Any]] = {}
    order = {"high": 0, "medium": 1, "low": 2}
    for m_index, map_row in enumerate(maps):
        for run in map_row.get("secondOpinions") or []:
            if not isinstance(run, Mapping):
                continue
            reviewer_raw = str(run.get("reviewerModel") or "")
            r_provider = str(run.get("reviewerProvider") or provider_for(reviewer_raw))
            for finding in run.get("findings") or []:
                if not isinstance(finding, Mapping) or finding.get("verdict") != "contest":
                    continue
                claim = claims.get((m_index, str(finding.get("nodeId") or "")))
                if not claim:
                    continue
                stated_raw = _str_list(claim.get("sourceModels"))
                if r_provider != "other" and r_provider in {provider_for(m) for m in stated_raw}:
                    continue  # never let a provider dispute its own claim
                key = _fingerprint(str(claim.get("claim") or ""))
                row = merged.setdefault(
                    key,
                    {
                        "claim": str(claim.get("claim") or ""),
                        "stated_by": _short(stated_raw, aliases),
                        "disputed_by": [],
                        "maps": [],
                        "scan_disagreement": None,
                        "best_confidence": 9,
                    },
                )
                reviewer = short_model_name(reviewer_raw, dict(aliases)) if reviewer_raw else "Reviewer"
                if reviewer not in {d["model"] for d in row["disputed_by"]}:
                    row["disputed_by"].append(
                        {
                            "model": reviewer,
                            "provider": r_provider,
                            "provider_label": provider_label(r_provider),
                            "confidence": str(finding.get("confidence") or ""),
                            "reason": str(finding.get("reason") or "").strip(),
                            "correction": str(finding.get("correction") or "").strip() or None,
                            "citations": _str_list(finding.get("citations"))[:3],
                        }
                    )
                label = str(map_row.get("label") or "")
                if label and label not in row["maps"]:
                    row["maps"].append(label)
                row["best_confidence"] = min(row["best_confidence"], order.get(str(finding.get("confidence")), 3))
    rows = list(merged.values())
    # Scan disagreements (CONTESTED / OUTLIER) attach to a matching contest,
    # or stand alone when no reviewer disputed them.
    scan_rows = [
        dict(item)
        for item in (model_contrast or {}).get("differences") or []
        if str(item.get("status") or "").upper() in {"CONTESTED", "OUTLIER"}
    ]
    if scan_rows:
        matched = match_findings(scan_rows, rows) if rows else {}
        for s_index, scan in enumerate(scan_rows):
            note = f"Flagged {str(scan.get('status') or '').lower()} in the scan itself."
            if s_index in matched:
                rows[matched[s_index]]["scan_disagreement"] = note
            else:
                rows.append(
                    {
                        "claim": str(scan.get("claim") or ""),
                        "stated_by": _short(scan.get("models") or [], aliases),
                        "disputed_by": [],
                        "maps": [],
                        "scan_disagreement": note,
                        "best_confidence": 5,
                    }
                )
    rows.sort(key=lambda r: (-len(r["disputed_by"]), r["best_confidence"], r["claim"]))
    for row in rows:
        row.pop("best_confidence", None)
    return rows[:limit]


# --------------------------------------------------------------------------
# Bad citations
# --------------------------------------------------------------------------


def bad_citations_by_model(
    report_data: Mapping[str, Any],
    maps: list[Mapping[str, Any]],
    aliases: Mapping[str, str],
) -> tuple[list[dict[str, Any]], int]:
    """Per model citation outcomes from independent (cross-provider) checks.

    Returns ``(rows, excluded)``: ``excluded`` counts checks left out because
    they were not cross-provider (same provider, none available, or legacy).
    """
    table: dict[str, dict[str, Any]] = {}
    seen: set[tuple[str, str]] = set()
    excluded = 0

    def add(models: list[str], bucket: str, checker_provider: str | None) -> None:
        for name in _short(models, aliases) or ["Unknown model"]:
            row = table.setdefault(name, {"model": name, **{k: 0 for k in BUCKETS}, "checkers": set()})
            row[bucket] += 1
            if checker_provider:
                row["checkers"].add(provider_label(checker_provider))

    fact = report_data.get("citation_check") or {}
    for row in fact.get("checks") or fact.get("rows") or []:
        if not isinstance(row, Mapping):
            continue
        if row.get("independence") != "cross_provider":
            excluded += 1
            continue
        key = (str(row.get("url") or ""), _fingerprint(str(row.get("claim") or "")))
        if key in seen:
            continue
        seen.add(key)
        add(_str_list(row.get("models")), _SCAN_BUCKET.get(str(row.get("outcome") or ""), "unknown"),
            row.get("checker_provider"))

    claims = _claim_index(maps)
    for m_index, map_row in enumerate(maps):
        for check in map_row.get("citationChecks") or []:
            if not isinstance(check, Mapping):
                continue
            if str(check.get("source") or "map") == "scan":
                continue  # seeded from the scan fact-check, already counted above
            if check.get("independence") != "cross_provider":
                excluded += 1
                continue
            claim = claims.get((m_index, str(check.get("nodeId") or ""))) or {}
            key = (str(check.get("url") or ""), _fingerprint(str(claim.get("claim") or check.get("nodeId") or "")))
            if key in seen:
                continue
            seen.add(key)
            models = _str_list(check.get("generatedByModels")) or _str_list(claim.get("sourceModels"))
            add(models, _map_check_bucket(check), check.get("checkerProvider"))

    rows = []
    for row in table.values():
        judged = row["supported"] + row["partial"] + row["wrong"] + row["dead"]
        bad = row["wrong"] + row["dead"]
        rows.append(
            {
                **{k: v for k, v in row.items() if k != "checkers"},
                "checkers": sorted(row["checkers"]),
                "checked": judged + row["unknown"],
                "judged": judged,
                "bad": bad,
                "bad_rate": round(bad / judged, 3) if judged else None,
            }
        )
    rows.sort(key=lambda r: (r["bad_rate"] is None, -(r["bad_rate"] or 0), -r["judged"], r["model"]))
    return rows, excluded


def no_independent_checker(report_data: Mapping[str, Any], maps: list[Mapping[str, Any]]) -> int:
    """Distinct claims no model from an outside provider could check."""
    claims = _claim_index(maps)
    keys: set[str] = set()
    fact = report_data.get("citation_check") or {}
    rows = [r for r in fact.get("checks") or fact.get("rows") or [] if isinstance(r, Mapping)]
    scan_none = {str(r.get("claim_id") or r.get("claim")) for r in rows if r.get("independence") == "none"}
    if scan_none:
        keys.update(_fingerprint(str(r.get("claim") or "")) for r in rows if r.get("independence") == "none")
    elif isinstance(fact.get("no_independent_checker"), int):
        keys.update(f"scan:{i}" for i in range(int(fact["no_independent_checker"])))
    for m_index, map_row in enumerate(maps):
        for node_id in _str_list(map_row.get("noIndependentChecker")):
            claim = claims.get((m_index, node_id))
            keys.add(_fingerprint(str(claim.get("claim") or "")) if claim else f"{m_index}:{node_id}")
    keys.discard("")
    return len(keys)


# --------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------


def disagreement_takeaway(analysis: Mapping[str, Any]) -> str:
    """One sentence: the main disagreement and the least reliable citer."""
    parts: list[str] = []
    matrix = analysis.get("contest") or {}
    reviewed = [r for r in matrix.get("by_stated_model") or [] if r.get("reviewed")]
    # Name a model only on a fair sample; fall back to whatever was reviewed.
    rated = [r for r in reviewed if r["reviewed"] >= MIN_SAMPLE] or reviewed
    if rated:
        worst = max(rated, key=lambda r: (r["rate"] or 0, r["reviewed"]))
        if worst["contested"]:
            parts.append(
                f"Reviewers from other providers disputed {worst['contested']} of the "
                f"{worst['reviewed']} {worst['model']} claims they checked"
            )
        else:
            parts.append("Reviewers from other providers disputed none of the claims they checked")
    judged = [r for r in analysis.get("bad_citations") or [] if r.get("judged")]
    cites = [r for r in judged if r["judged"] >= MIN_SAMPLE] or judged
    if cites and cites[0].get("bad"):
        top = cites[0]
        parts.append(
            f"{top['model']} cited worst: {top['bad']} of {top['judged']} independently "
            "checked sources failed"
        )
    if not parts:
        return "The companion maps found no disputed claims and no failed citations."
    text = "; ".join(parts) + "."
    return text[0].upper() + text[1:]


def build_companion_analysis(
    raw: Mapping[str, Any],
    report_data: Mapping[str, Any],
    *,
    aliases: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    aliases = dict(aliases or {})
    maps = [m for m in raw.get("maps") or [] if isinstance(m, Mapping)]
    scan_by_text: dict[str, Mapping[str, Any]] = {}
    for finding in report_data.get("findings_all") or report_data.get("findings") or []:
        if isinstance(finding, Mapping) and finding.get("claim"):
            scan_by_text.setdefault(_fingerprint(str(finding["claim"])), finding)
    topic = str(report_data.get("display_topic") or report_data.get("topic") or raw.get("topic") or "")
    summaries = []
    for map_row in maps:
        summary = _map_summary(map_row, aliases)
        summary["layout"] = map_tree_layout(map_row, topic=summary["label"])
        summary["findings"] = map_tree_findings(map_row, scan_by_text)
        summaries.append(summary)
    bad_rows, excluded = bad_citations_by_model(report_data, maps, aliases)
    full = raw.get("investigation") if isinstance(raw.get("investigation"), Mapping) else {}
    comparison = raw.get("comparison") if isinstance(raw.get("comparison"), Mapping) else None
    history = raw.get("baselineHistory") if isinstance(raw.get("baselineHistory"), Mapping) else None
    analysis: dict[str, Any] = {
        "investigation": (
            {"map_id": str(full.get("mapId") or ""), "href": public_map_href(full.get("href"))}
            if full.get("href")
            else None
        ),
        # The whole-scan map first, so a claim opens in full context.
        "claim_links": claim_links([full, *maps]),
        "comparison": dict(comparison) if comparison else None,
        "baseline_history": dict(history) if history else None,
        "topic": topic,
        "maps": summaries,
        "agreement": model_agreement(maps, aliases),
        "contest": contest_matrix(maps, aliases),
        "contested": contested_claims(maps, report_data.get("model_contrast"), aliases),
        "bad_citations": bad_rows,
        "excluded_checks": excluded,
        "no_independent_checker": no_independent_checker(report_data, maps),
        "checker_pool": [
            {
                "model": str(p.get("model") or ""),
                "provider": str(p.get("provider") or provider_for(p.get("model"))),
                "provider_label": provider_label(str(p.get("provider") or provider_for(p.get("model")))),
            }
            for p in raw.get("checkerPool") or []
            if isinstance(p, Mapping)
        ],
        "errors": _str_list(raw.get("errors")),
    }
    analysis["takeaway"] = disagreement_takeaway(analysis)
    return analysis


def apply_companion_maps(
    report_data: dict[str, Any],
    run_dir: Path,
    *,
    aliases: Mapping[str, str] | None = None,
) -> dict[str, Any] | None:
    """Load ``companion_maps.json`` into ``report_data["companion_maps"]``.

    A no-op that also clears any stale analysis when the file is absent.
    """
    raw = load_companion_maps(run_dir)
    if not raw or not (raw.get("maps") or raw.get("investigation")):
        report_data.pop("companion_maps", None)
        return None
    analysis = build_companion_analysis(raw, report_data, aliases=aliases)
    report_data["companion_maps"] = analysis
    return analysis


def companion_digest(report_data: Mapping[str, Any]) -> dict[str, Any]:
    """Compact disagreement / bad-citation facts for the synthesize prompt."""
    analysis = report_data.get("companion_maps") or {}
    if not analysis:
        return {}
    return {
        "disagreements": [
            {
                "claim": row["claim"][:240],
                "stated_by": row["stated_by"],
                "disputed_by": [
                    {"model": d["model"], "provider": d["provider_label"], "reason": d["reason"][:240]}
                    for d in row["disputed_by"]
                ],
                "scan_disagreement": bool(row.get("scan_disagreement")),
            }
            for row in analysis.get("contested") or []
        ],
        "contest_rates": [
            {k: row[k] for k in ("model", "reviewed", "contested", "rate")}
            for row in (analysis.get("contest") or {}).get("by_stated_model") or []
        ],
        "bad_citations": [
            {k: row[k] for k in ("model", "judged", "bad", "bad_rate", "checkers")}
            for row in analysis.get("bad_citations") or []
            if row.get("judged")
        ],
        "no_independent_checker": analysis.get("no_independent_checker") or 0,
    }
