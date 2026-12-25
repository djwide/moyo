"""Analyst-level synthesis on top of the scored findings (synthesize stage).

Two LLM calls, each optional and each with a deterministic fallback so dry
runs and keyless builds still render every section:

1. **Report analysis** (``prompts/report_analysis.md``): what the findings mean
   for the client, per-lead implications / missing evidence / verification
   action, open questions per theme, and the content of the add-on sections
   (key judgments, information gaps, exposure beyond public information, risk
   and opportunity, framing differences between models).
2. **Inference reconstruction** (``prompts/reconstruct_inferences.md``): for
   each model inference, proposed premises, evidence gaps, and
   counterarguments. Reconstructed premises are always stored apart from the
   premises the model stated (``premises``) and labeled as reconstructed.

Results land on ``report_data["analysis"]`` and
``report_data["knowledge"]["inferences"][*]["reconstruction"]``.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from .dimensions import annotate_dimensions, answering_models, citation_check_summary, dimension_profile
from .provenance import research_significance
from .verification import area_label, classify_area, missing_evidence, verification_action

PROMPTS = Path(__file__).resolve().parent.parent / "prompts"
ANALYSIS_PROMPT = PROMPTS / "report_analysis.md"
INFERENCE_PROMPT = PROMPTS / "reconstruct_inferences.md"

# Area → what it means if a claim in that area is true (fallback copy).
IMPLICATIONS = {
    "litigation": "If true, it creates legal exposure: damages, settlements, or injunctions that can reach finances, operations, and counterparties.",
    "regulatory": "If true, a government action limits what the subject can sell, to whom, or where, with direct revenue and contract consequences.",
    "infrastructure": "If true, it is a long-dated payment obligation that constrains cash and is hard to exit if demand or financing changes.",
    "liabilities": "If true, it changes the subject's balance-sheet risk and its capacity to absorb losses or raise money on current terms.",
    "forecasts": "If the forecast holds, it shapes expectations about future cash needs; if it is unsourced, it may be repeated as fact without basis.",
    "revenue": "If true, it changes the picture of commercial traction and margins that partners, investors, and competitors rely on.",
    "funding": "If true, it changes who holds influence over the subject and what investors expect from it.",
    "security": "If true, it is an operational or safety exposure with reputational and possibly regulatory consequences.",
    "governance": "If true, it bears on who is accountable for decisions and on the credibility of leadership statements.",
    "personal": "If true, it is personal information an AI will repeat to anyone who asks.",
    "misconduct": "If true, it points to deliberate wrongdoing, with legal, regulatory, and reputational consequences for the people and the organization involved.",
    "commercial": "If true, it reveals who the subject depends on and on what terms, which matters to counterparties and competitors.",
    "product": "If true, it bears on whether the product does what is claimed, with consequences for customers, regulators, and investors.",
    "general": "If true, it adds to what any AI user can learn about the subject without special access.",
}


# --------------------------------------------------------------------------
# LLM plumbing (same client spec as the executive summary)
# --------------------------------------------------------------------------


def make_client(llm_config: dict[str, Any] | None, *, max_tokens: int = 6000) -> Any | None:
    try:
        from moyo.llm.testing import is_test_mode

        if is_test_mode():
            return None
    except Exception:
        pass
    try:
        from moyo.llm.client import LLMClient, LLMSpec, llm_spec_has_auth
        from moyo.llm.vertex import is_vertex_openai_url
    except ImportError:
        return None
    llm = dict(llm_config or {})
    base_url = llm.get("base_url") or "https://api.moonshot.ai/v1"
    api_key = llm.get("api_key")
    if "api_key" not in llm and not is_vertex_openai_url(base_url):
        api_key = "$MOONSHOT_API_KEY"
    try:
        spec = LLMSpec.from_dict(
            {
                "provider": llm.get("provider", "custom"),
                "model": llm.get("model", "kimi-k2.6"),
                "base_url": base_url,
                "api_key": api_key,
                "temperature": float(llm.get("temperature", 0.2)),
                "max_tokens": max(int(llm.get("max_tokens", 2000)), max_tokens),
                "timeout": max(int(llm.get("timeout", 120)), 180),
            }
        )
        if not llm_spec_has_auth(spec):
            return None
        client = LLMClient(spec)
        return client if client.is_available() else None
    except Exception:
        return None


def _load_json(text: str) -> Any:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    for open_c, close_c in (("{", "}"), ("[", "]")):
        start, end = text.find(open_c), text.rfind(close_c)
        if start >= 0 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue
    return None


def _clean(text: Any, limit: int = 600) -> str:
    out = re.sub(r"\*{1,}", "", " ".join(str(text or "").split()))
    return out[:limit].strip()


def _clean_list(raw: Any, limit: int = 6, chars: int = 300) -> list[str]:
    if not isinstance(raw, list):
        return []
    return [c for c in (_clean(x, chars) for x in raw) if c][:limit]


# --------------------------------------------------------------------------
# Digest sent to the model
# --------------------------------------------------------------------------


def _fid(finding: dict[str, Any]) -> str:
    return str(finding.get("claim_id") or "")


def _slim(finding: dict[str, Any]) -> dict[str, Any]:
    dims = finding.get("dimensions") or {}
    return {
        "claim_id": _fid(finding),
        "claim": str(finding.get("claim") or "")[:400],
        "category": finding.get("category"),
        "area": area_label(classify_area(finding)),
        "significance": dims.get("significance"),
        "evidence": dims.get("evidence"),
        "evidence_note": dims.get("evidence_note"),
        "exposure_type": dims.get("exposure_type") or finding.get("exposure_type"),
        "retrieval_method": dims.get("retrieval_method") or finding.get("retrieval_method"),
        "assertion_kind": dims.get("assertion_kind") or finding.get("assertion_kind"),
        "claim_verdict": dims.get("claim_verdict"),
        "agreement": dims.get("agreement_label"),
        "contested": bool(dims.get("contested")),
        "knowledge_mode": finding.get("knowledge_mode"),
        "models": finding.get("source_models") or [finding.get("source_model")],
    }


def ranked_findings(report_data: dict[str, Any]) -> list[dict[str, Any]]:
    rows = list(report_data.get("findings") or report_data.get("findings_all") or [])
    order = {"High": 0, "Medium": 1, "Low": 2}
    ev = {"Supported": 0, "Partial": 1, "Unchecked": 2, "Unsupported": 3}
    return sorted(
        rows,
        key=lambda f: (
            order.get(research_significance(f), 3),
            ev.get((f.get("dimensions") or {}).get("evidence"), 4),
            -int((f.get("dimensions") or {}).get("agreement") or 1),
        ),
    )


def analysis_digest(report_data: dict[str, Any], *, addons: list[str]) -> dict[str, Any]:
    findings = ranked_findings(report_data)
    high = [f for f in findings if research_significance(f) == "High"]
    themes = [
        {"title": t.get("title"), "claims": len(t.get("claim_ids") or [])}
        for t in report_data.get("themes") or []
    ]
    return {
        "topic": report_data.get("display_topic") or report_data.get("topic"),
        "audience": report_data.get("audience"),
        "profile": dimension_profile(findings),
        "citation_check": citation_check_summary(report_data.get("citation_check")),
        "figure_conflicts": report_data.get("figure_conflicts") or [],
        "lead_candidates": [_slim(f) for f in high[:8]],
        "other_high": [_slim(f) for f in high[8:30]],
        "themes": themes,
        "drift": {
            k: (report_data.get("drift") or {}).get(k)
            for k in ("new", "retained", "dropped", "baseline_run_id")
        }
        if report_data.get("drift")
        else None,
        "requested_sections": addons,
    }


# --------------------------------------------------------------------------
# Calls
# --------------------------------------------------------------------------


def parse_analysis(raw: Any, known_ids: set[str]) -> dict[str, Any]:
    data = raw if isinstance(raw, dict) else {}
    leads = {}
    for row in data.get("priority_leads") or []:
        if not isinstance(row, dict):
            continue
        cid = str(row.get("claim_id") or "")
        if cid not in known_ids:
            continue
        leads[cid] = {
            "implications": _clean(row.get("implications"), 420),
            "missing": _clean(row.get("missing"), 320),
            "action": _clean(row.get("action"), 320),
        }

    def _items(key: str, fields: tuple[str, ...]) -> list[dict[str, Any]]:
        out = []
        for row in data.get(key) or []:
            if not isinstance(row, dict):
                continue
            item = {f: _clean(row.get(f), 420) for f in fields}
            ids = [str(x) for x in row.get("claim_ids") or [] if str(x) in known_ids]
            if ids:
                item["claim_ids"] = ids[:6]
            if any(item.get(f) for f in fields):
                out.append(item)
        return out[:6]

    questions = {}
    raw_q = data.get("theme_questions")
    if isinstance(raw_q, dict):
        for title, qs in raw_q.items():
            items = _clean_list(qs, 2, 200)
            if items:
                questions[_clean(title, 80)] = items
    beyond = data.get("exposure_beyond_public") if isinstance(data.get("exposure_beyond_public"), dict) else {}
    return {
        "source": "llm",
        "principal": _clean(data.get("principal") or data.get("discovery"), 700),
        "critical": _clean(data.get("critical"), 900),
        "discoveries": _clean(data.get("discoveries"), 700),
        "quality": _clean(data.get("quality"), 700),
        "actions": _clean(data.get("actions") or data.get("next"), 700),
        "discovery": _clean(data.get("discovery") or data.get("principal"), 700),
        "meaning": _clean(data.get("meaning"), 700),
        "next": _clean(data.get("next") or data.get("actions"), 500),
        "risk_judgment": _clean(data.get("risk_judgment"), 500),
        "leads": leads,
        "theme_questions": questions,
        "judgments": _items("judgments", ("judgment", "basis", "confidence")),
        "gaps": _items("gaps", ("gap", "why")),
        "beyond_public": {
            "documented": _items_from(beyond.get("documented"), known_ids),
            "sensitive": _items_from(beyond.get("sensitive_inferences"), known_ids),
        },
        "risks": _items("risks", ("risk", "implication")),
        "opportunities": _items("opportunities", ("opportunity", "implication")),
        "framing": _items("framing", ("model", "note")),
    }


def _items_from(raw: Any, known: set[str]) -> list[dict[str, Any]]:
    out = []
    for row in raw or []:
        if isinstance(row, dict):
            text = _clean(row.get("point") or row.get("text"), 320)
            ids = [str(x) for x in row.get("claim_ids") or [] if str(x) in known]
        else:
            text, ids = _clean(row, 320), []
        if text:
            out.append({"point": text, "claim_ids": ids[:4]})
    return out[:5]


def run_analysis(report_data: dict[str, Any], client: Any, *, addons: list[str]) -> dict[str, Any] | None:
    if client is None or not ANALYSIS_PROMPT.is_file():
        return None
    digest = analysis_digest(report_data, addons=addons)
    prompt = ANALYSIS_PROMPT.read_text(encoding="utf-8").replace(
        "{{ report_data_json }}", json.dumps(digest, ensure_ascii=False, indent=1)
    )
    try:
        raw = _load_json(client.complete(prompt) or "")
    except Exception as exc:
        print(f"  warn: report analysis failed: {exc}", file=sys.stderr)
        return None
    if not isinstance(raw, dict):
        return None
    known = {_fid(f) for f in report_data.get("findings") or []} | {
        _fid(f) for f in report_data.get("findings_all") or []
    }
    return parse_analysis(raw, known)


def parse_reconstruction(raw: Any, known_ids: set[str]) -> dict[str, dict[str, list[str]]]:
    rows = raw.get("inferences") if isinstance(raw, dict) else raw
    out: dict[str, dict[str, list[str]]] = {}
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        cid = str(row.get("claim_id") or "")
        if cid not in known_ids:
            continue
        rec = {
            "proposed_premises": _clean_list(row.get("proposed_premises"), 3, 220),
            "evidence_gaps": _clean_list(row.get("evidence_gaps"), 3, 220),
            "counterarguments": _clean_list(row.get("counterarguments"), 2, 220),
        }
        if any(rec.values()):
            out[cid] = rec
    return out


def run_reconstruction(report_data: dict[str, Any], client: Any) -> dict[str, dict[str, list[str]]]:
    inferences = list((report_data.get("knowledge") or {}).get("inferences") or [])
    if client is None or not inferences or not INFERENCE_PROMPT.is_file():
        return {}
    by_id = {_fid(f): f for f in report_data.get("findings_all") or report_data.get("findings") or []}
    payload = [
        {
            "claim_id": row.get("claim_id"),
            "inference": row.get("claim"),
            "stated_premises": row.get("premises") or [],
            "models": row.get("models") or [],
            "excerpt": str((by_id.get(str(row.get("claim_id"))) or {}).get("raw_excerpt") or "")[:900],
        }
        for row in inferences
    ]
    prompt = INFERENCE_PROMPT.read_text(encoding="utf-8").replace(
        "{{ inferences_json }}", json.dumps(payload, ensure_ascii=False, indent=1)
    )
    try:
        raw = _load_json(client.complete(prompt) or "")
    except Exception as exc:
        print(f"  warn: inference reconstruction failed: {exc}", file=sys.stderr)
        return {}
    return parse_reconstruction(raw, {str(r.get("claim_id")) for r in inferences})


def apply_report_analysis(
    report_data: dict[str, Any],
    *,
    llm_config: dict[str, Any] | None = None,
    addons: list[str] | None = None,
    dry_run: bool = False,
    client_factory: Callable[[dict[str, Any] | None], Any] | None = None,
    refresh: bool = False,
) -> dict[str, Any]:
    """Annotate dimensions, then run (or reuse) both analysis calls."""
    findings_all = list(report_data.get("findings_all") or [])
    ranked = list(report_data.get("findings") or [])
    n = answering_models(findings_all or ranked)
    annotate_dimensions(findings_all, n)
    annotate_dimensions(ranked, n)

    prior = report_data.get("analysis") or {}
    if prior.get("source") == "llm" and not refresh:
        return prior
    client = None if dry_run else (client_factory or make_client)(llm_config)
    analysis = run_analysis(report_data, client, addons=list(addons or [])) or {"source": "fallback"}
    recon = run_reconstruction(report_data, client)
    for row in (report_data.get("knowledge") or {}).get("inferences") or []:
        rec = recon.get(str(row.get("claim_id")))
        if rec:
            row["reconstruction"] = rec
    report_data["analysis"] = analysis
    return analysis


# --------------------------------------------------------------------------
# Fallbacks used at render time
# --------------------------------------------------------------------------


def lead_analysis(finding: dict[str, Any], analysis: dict[str, Any] | None) -> dict[str, str]:
    """Implications / missing evidence / action for one priority lead."""
    llm = ((analysis or {}).get("leads") or {}).get(_fid(finding)) or {}
    key = classify_area(finding)
    return {
        "area": area_label(key),
        "implications": llm.get("implications") or IMPLICATIONS.get(key, IMPLICATIONS["general"]),
        "missing": llm.get("missing") or missing_evidence(finding),
        "action": llm.get("action") or verification_action(finding),
    }


def fallback_reconstruction(row: dict[str, Any]) -> dict[str, list[str]]:
    """No LLM: say plainly what is missing instead of inventing premises."""
    gaps = []
    if not row.get("premises"):
        gaps.append("The model did not state the facts this conclusion rests on.")
    gaps.append("No source was cited for the conclusion itself.")
    return {"proposed_premises": [], "evidence_gaps": gaps, "counterarguments": []}


def fallback_gaps(findings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Areas where high-significance claims have no checked support."""
    by_area: dict[str, list[dict[str, Any]]] = {}
    for f in findings:
        dims = f.get("dimensions") or {}
        if dims.get("significance") != "High" or dims.get("evidence") == "Supported":
            continue
        by_area.setdefault(classify_area(f), []).append(f)
    out = []
    for key, members in sorted(by_area.items(), key=lambda kv: -len(kv[1]))[:5]:
        unsourced = sum(1 for m in members if not (m.get("dimensions") or {}).get("source_cited"))
        out.append(
            {
                "gap": f"{area_label(key)}: {len(members)} high-significance claim"
                f"{'s' if len(members) != 1 else ''} without a supporting source",
                "why": (
                    f"{unsourced} cite no source at all. The models did not establish these "
                    "with a checked record."
                    if unsourced
                    else "Each cites a source, but none has been shown to state the claim."
                ),
                "claim_ids": [_fid(m) for m in members[:4]],
            }
        )
    return out


def fallback_risks(findings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    counts = Counter(classify_area(f) for f in findings if (f.get("dimensions") or {}).get("significance") == "High")
    out = []
    for key, n in counts.most_common(5):
        if key == "general":
            continue
        out.append(
            {
                "risk": f"{area_label(key)} ({n} high-significance finding{'s' if n != 1 else ''})",
                "implication": IMPLICATIONS.get(key, IMPLICATIONS["general"]),
                "claim_ids": [
                    _fid(f) for f in findings
                    if classify_area(f) == key and (f.get("dimensions") or {}).get("significance") == "High"
                ][:4],
            }
        )
    return out
