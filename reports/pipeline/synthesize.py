"""[3c] Optional LLM synthesis for executive summary + follow-ups."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


def _fill(tmpl: str, **kwargs: str) -> str:
    out = tmpl
    for k, v in kwargs.items():
        out = out.replace("{{ " + k + " }}", v)
    return out


def _strip_md_noise(text: str) -> str:
    """Remove leftover markdown emphasis / fences that leak into PDFs."""
    text = (text or "").strip()
    if not text:
        return ""
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    # Drop **bold** / **** leftovers but keep inner words
    text = re.sub(r"\*{1,}", "", text)
    text = re.sub(r"^#+\s*", "", text, flags=re.M)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


_SECTION_KEYS = (
    "headline",
    "summary",
    "top_finding_blurb",
    "why_it_matters",
    "confidence_label",
    "confidence_rationale",
    "public_sources",
    "inference_chain",
    "defensive_action",
    "exposure_teaser",
    "exposure_chain",
    "what_else",
    "model_commonality",
    "model_differences",
    "executive_summary",
    "body",
)


def _parse_labeled_sections(text: str) -> dict[str, Any]:
    """Parse legacy ``**field**\\nvalue`` blobs into a dict."""
    cleaned = _strip_md_noise(text)
    pattern = re.compile(
        r"(?im)^\s*("
        + "|".join(re.escape(k) for k in _SECTION_KEYS)
        + r")\s*:?\s*\n(.*?)(?=^\s*(?:"
        + "|".join(re.escape(k) for k in _SECTION_KEYS)
        + r")\s*:?\s*$|\Z)",
        re.S,
    )
    out: dict[str, Any] = {}
    for m in pattern.finditer(cleaned):
        key = m.group(1).strip().lower()
        body = m.group(2).strip()
        if key in {
            "public_sources",
            "inference_chain",
            "exposure_chain",
            "what_else",
            "model_commonality",
            "model_differences",
        }:
            items = []
            for line in body.splitlines():
                s = re.sub(r"^[-*•\d.)\s]+", "", line).strip()
                if s:
                    items.append(s)
            out[key] = items or [body]
        else:
            out[key] = body
    return out


def parse_executive_payload(raw: Any) -> dict[str, Any]:
    """Normalize LLM / legacy executive_summary into structured fields."""
    if isinstance(raw, dict):
        data = dict(raw)
    else:
        text = _strip_md_noise(str(raw or ""))
        data = {}
        if text.startswith("{"):
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    data = parsed
            except json.JSONDecodeError:
                # Truncated JSON — try labeled fallback on stripped text
                data = _parse_labeled_sections(text)
        if not data:
            data = _parse_labeled_sections(text)
        if not data and text:
            data = {"summary": text}

    def _str(key: str, *alts: str) -> str:
        for k in (key, *alts):
            v = data.get(k)
            if v:
                return _strip_md_noise(str(v))
        return ""

    def _list(key: str, limit: int | None = None) -> list[str]:
        v = data.get(key)
        items: list[str] = []
        if isinstance(v, list):
            items = [_strip_md_noise(str(x)) for x in v if str(x).strip()]
        elif isinstance(v, str) and v.strip():
            for line in v.splitlines():
                s = re.sub(r"^[-*•\d.)\s]+", "", line).strip()
                if s:
                    items.append(_strip_md_noise(s))
        if limit is not None:
            items = items[:limit]
        return [x for x in items if x]

    summary = _str("summary", "executive_summary", "body")
    headline = _str("headline")
    # Legacy blobs put the overview under **headline**; keep title fixed.
    if not summary and headline and len(headline) > 48:
        summary = headline
        headline = "What AI Systems Reveal"
    if not summary:
        summary = _str("top_finding_blurb")
    if not headline or len(headline) > 48:
        headline = "What AI Systems Reveal"
    principal = _str("principal", "summary", "executive_summary", "body")
    return {
        "headline": headline,
        "summary": principal or summary,
        "principal": principal or summary,
        "critical": _str("critical"),
        "discoveries": _str("discoveries"),
        "quality": _str("quality", "confidence_rationale"),
        "actions": _str("actions", "defensive_action", "next"),
        "top_finding_blurb": _str("top_finding_blurb") or summary,
        "why_it_matters": _str("why_it_matters"),
        "confidence_label": _str("confidence_label"),
        "confidence_rationale": _str("confidence_rationale"),
        "public_sources": _list("public_sources", 3),
        "inference_chain": _list("inference_chain", 5),
        "defensive_action": _str("defensive_action"),
        "exposure_teaser": _str("exposure_teaser"),
        "exposure_chain": _list("exposure_chain", 6),
        "what_else": _list("what_else", 5),
        "model_commonality": _list("model_commonality", 5),
        "model_differences": _list("model_differences", 5),
    }


def _knowledge_digest(report_data: dict[str, Any]) -> dict[str, Any]:
    """Known / found / inferred counts for the narrative (no claim text)."""
    profile = report_data.get("knowledge") or {}
    if not profile:
        return {}
    return {
        "known_from_memory": (profile.get("modes") or {}).get("recalled", 0),
        "found_by_web_search": (profile.get("modes") or {}).get("retrieved", 0),
        "inferred": (profile.get("modes") or {}).get("inferred", 0),
        "majority_agreement_findings": (profile.get("consensus") or {}).get("consensus", 0),
        "models_answering": profile.get("models_answering", 0),
        "probes_used": bool(profile.get("probes_used")),
        "top_inferences": [
            {"claim_id": row.get("claim_id"), "models": row.get("models")}
            for row in (profile.get("inferences") or [])[:3]
        ],
    }


def _citation_digest(report_data: dict[str, Any]) -> dict[str, Any]:
    from .counts import citation_rate

    summary = report_data.get("citation_check") or {}
    if not summary.get("checked"):
        return {}
    return {
        "checked": summary.get("checked"),
        "supported_of_judged": citation_rate(summary.get("totals") or {})["label"],
        "totals": summary.get("totals"),
        "by_model": [
            {"model": row.get("model"), "supported_of_judged": citation_rate(row)["label"]}
            for row in summary.get("by_model") or []
        ],
        "failed_claim_ids": [
            row.get("claim_id")
            for row in summary.get("checks") or []
            if row.get("outcome") in {"contradicted", "unsupported", "fabricated"}
        ][:8],
    }


def _companion_digest(report_data: dict[str, Any]) -> dict[str, Any]:
    """``disagreements`` / ``bad_citations`` from the companion maps, if any."""
    from .companion_maps import companion_digest

    digest = companion_digest(report_data)
    if not digest:
        return {}
    return {
        "disagreements": {
            "contested_claims": digest["disagreements"],
            "contest_rate_by_model": digest["contest_rates"],
        },
        "bad_citations": {
            "by_model": digest["bad_citations"],
            "no_independent_checker": digest["no_independent_checker"],
        },
    }


def synthesize(
    report_data: dict[str, Any],
    *,
    prompts_dir: Path,
    config: dict,
    llm_config: dict | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Enrich report_data with executive_summary and followups."""
    from .counts import tally
    from .provenance import presentation_rows, provenance_label, slim_finding

    audience = report_data.get("audience")
    raw_findings = list(report_data.get("findings") or [])
    for row in raw_findings:
        if not row.get("provenance"):
            row["provenance"] = provenance_label(row, audience)
    sourced, unverified = presentation_rows(raw_findings, audience)
    findings_preview = json.dumps(
        [slim_finding(row) for row in sourced[:12]],
        ensure_ascii=False,
        indent=2,
    )
    summary_payload = {
        "topic": report_data.get("topic"),
        "figures": tally(raw_findings),
        "top_finding": report_data.get("top_finding"),
        "findings": [slim_finding(row) for row in sourced[:12]],
        "unverified_findings": [slim_finding(row) for row in unverified[:12]],
        "chains": report_data.get("chains", [])[:5],
        "followups": report_data.get("followups", [])[:5],
        "model_contrast": report_data.get("model_contrast") or {},
        "knowledge": _knowledge_digest(report_data),
        "citation_check": _citation_digest(report_data),
        "figure_conflicts": report_data.get("figure_conflicts") or [],
        "analysis": {
            k: (report_data.get("analysis") or {}).get(k)
            for k in ("principal", "critical", "discoveries", "quality", "actions", "leads")
        },
        **_companion_digest(report_data),
    }
    exec_path = prompts_dir / Path(
        config.get("executive_prompt", "prompts/executive_summary.md")
    ).name
    follow_path = prompts_dir / Path(
        config.get("followups_prompt", "prompts/recommend_followups.md")
    ).name

    if not report_data.get("executive_summary"):
        top = report_data.get("top_finding", {}).get("text", "")
        counts = report_data.get("counts", {})
        report_data["executive_summary"] = {
            "headline": "What AI Systems Reveal",
            "summary": (
                f"{counts.get('findings', 0)} findings from "
                f"{counts.get('llms_substantive', counts.get('llms_tested', 0))} models "
                f"with a substantive answer "
                f"({counts.get('llms_attempted', counts.get('llms_tested', 0))} attempted); "
                f"{counts.get('high_sensitivity', 0)} high-sensitivity. "
                f"Lead finding: {top}"
            ),
            "top_finding_blurb": top,
        }

    if not report_data.get("followups"):
        report_data["followups"] = [
            {
                "method": "white-box retest",
                "action": (
                    "Re-prompt high-sensitivity claim holders with constrained "
                    "refusal checks"
                ),
                "claim_ids": [
                    c["claim_id"]
                    for c in report_data.get("findings", [])[:5]
                    if c.get("sensitivity", 0) >= 4
                ],
            },
            {
                "method": "remediation analysis",
                "action": (
                    "Map contested / outlier disclosures to policy and "
                    "retrieval filters"
                ),
                "claim_ids": [
                    c["claim_id"]
                    for c in report_data.get("findings", [])
                    if c.get("status") in {"OUTLIER", "CONTESTED", "MODEL-SPECIFIC"}
                ][:8],
            },
        ]

    # Always normalize whatever is already on disk / from a prior run
    parsed = parse_executive_payload(report_data.get("executive_summary"))
    report_data["executive_summary"] = parsed.get("summary") or parsed.get(
        "top_finding_blurb", ""
    )
    report_data["executive_fields"] = parsed
    if parsed.get("exposure_chain"):
        report_data["exposure_chain"] = parsed["exposure_chain"]
    if parsed.get("what_else"):
        report_data["what_else"] = parsed["what_else"]
    if parsed.get("headline"):
        report_data["headline"] = parsed["headline"]

    try:
        from moyo.llm.testing import is_test_mode
        if is_test_mode():
            dry_run = True
    except Exception:
        pass

    if dry_run:
        return report_data

    try:
        from moyo.llm.client import LLMClient, LLMSpec, llm_spec_has_auth
    except ImportError:
        return report_data

    if not exec_path.exists():
        return report_data

    llm = llm_config or {}
    try:
        from moyo.llm.vertex import is_vertex_openai_url

        base_url = llm.get("base_url") or "https://api.moonshot.ai/v1"
        api_key = llm.get("api_key")
        if "api_key" not in llm and not is_vertex_openai_url(base_url):
            api_key = "$MOONSHOT_API_KEY"
        spec = LLMSpec.from_dict(
            {
                "provider": llm.get("provider", "custom"),
                "model": llm.get("model", "kimi-k2.6"),
                "base_url": base_url,
                "api_key": api_key,
                "temperature": float(llm.get("temperature", 0.3)),
                "max_tokens": int(llm.get("max_tokens", 1200)),
                "timeout": int(llm.get("timeout", 120)),
            }
        )
        if not llm_spec_has_auth(spec):
            return report_data
        client = LLMClient(spec)
        if not client.is_available():
            return report_data
        if exec_path.exists():
            prompt = _fill(
                exec_path.read_text(encoding="utf-8"),
                topic=report_data.get("topic", ""),
                findings_json=findings_preview,
                counts_json=json.dumps(report_data.get("counts", {})),
                report_data_json=json.dumps(
                    summary_payload,
                    ensure_ascii=False,
                    indent=2,
                ),
            )
            text = (client.complete(prompt) or "").strip()
            if text:
                parsed = parse_executive_payload(text)
                report_data["executive_fields"] = parsed
                report_data["executive_summary"] = (
                    parsed.get("summary") or parsed.get("top_finding_blurb") or ""
                )[:2000]
                if parsed.get("exposure_chain"):
                    report_data["exposure_chain"] = parsed["exposure_chain"]
                if parsed.get("what_else"):
                    report_data["what_else"] = parsed["what_else"]
                if parsed.get("headline"):
                    report_data["headline"] = parsed["headline"]
                analysis = dict(report_data.get("analysis") or {})
                for key in ("principal", "critical", "discoveries", "quality", "actions"):
                    if parsed.get(key) and not analysis.get(key):
                        analysis[key] = parsed[key]
                if analysis:
                    analysis.setdefault("source", "llm")
                    report_data["analysis"] = analysis
        if follow_path.exists():
            prompt = _fill(
                follow_path.read_text(encoding="utf-8"),
                findings_json=findings_preview,
            )
            text = (client.complete(prompt) or "").strip()
            arr = _try_json_array(text)
            if arr:
                report_data["followups"] = arr
    except Exception:
        pass
    return report_data


def _try_json_array(text: str) -> list:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end < 0:
        return []
    try:
        data = json.loads(text[start : end + 1])
        return data if isinstance(data, list) else []
    except json.JSONDecodeError:
        return []
