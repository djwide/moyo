"""Last check before a PDF is written: the report must not contradict itself.

Recounts the headline figures from the findings and compares them with every
place that prints one. A mismatch stops the build with the list of problems.
"""

from __future__ import annotations

import re
from typing import Any, Iterator, Mapping

from .counts import VERBATIM_KEYS, citation_rate, is_majority, model_count, tally

_RAW_REF = re.compile(r"(?<!map claim )(?<![\w/=#-])C\d{3,6}(?![\w-])")
_CONSENSUS = re.compile(r"\bconsensus\b", re.I)

# Text written by us or the writing model. Transcripts and corpora are quotes.
_PROSE_KEYS = ("pages", "onepage", "next_steps", "addons", "model_compare", "compare_display",
               "comparison", "overview", "evidence_summary", "what_else", "model_contrast", "knowledge")


class ReportInconsistency(SystemExit):
    """Raised instead of writing a report whose figures disagree."""


def _strings(value: Any, path: str = "") -> Iterator[tuple[str, str]]:
    if isinstance(value, str):
        yield path, value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            if key not in VERBATIM_KEYS:
                yield from _strings(item, f"{path}.{key}" if path else str(key))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from _strings(item, f"{path}[{index}]")


def _chart_count(svg: str, label: str) -> int | None:
    match = re.search(re.escape(label) + r" \((\d+)", svg)
    return int(match.group(1)) if match else None


def find_problems(
    content: Mapping[str, Any],
    graphics: Mapping[str, str] | None = None,
    aliases: Mapping[str, str] | None = None,
) -> list[str]:
    problems: list[str] = []
    findings = list(content.get("findings") or [])
    if not findings:
        return problems
    truth = tally(findings, aliases)

    def same(label: str, expected: Any, **places: Any) -> None:
        for place, value in places.items():
            if value is not None and value != expected:
                problems.append(f"{label}: {place} prints {value}, the findings give {expected}")

    totals = (content.get("overview") or {}).get("totals") or {}
    evidence = content.get("evidence_summary") or {}
    profile = content.get("dimension_profile") or {}
    sheet_figures = (content.get("onepage") or {}).get("figures") or {}
    comparison = content.get("comparison") or {}

    same("Findings", truth["findings"], overview=totals.get("findings"), profile=profile.get("total"),
         one_page=sheet_figures.get("findings"), inventory=len(content.get("inventory") or findings))
    same("High significance", truth["high"], overview=totals.get("high"),
         profile=(profile.get("significance") or {}).get("High"), one_page=sheet_figures.get("high"))
    same("Findings citing a source", truth["source_cited"], overview=totals.get("verified"),
         profile=profile.get("source_cited"), evidence_page=evidence.get("source_cited"),
         one_page=sheet_figures.get("source_cited"))
    same("Source-supported findings", profile.get("source_supported"),
         one_page=sheet_figures.get("source_supported"))
    same("High significance, unchecked", profile.get("high_unchecked"),
         one_page=sheet_figures.get("high_unchecked"))
    same("Returned by 2+ models", truth["multi_model"], overview=totals.get("corroborated"),
         profile=profile.get("multi_model"), one_page=sheet_figures.get("multi_model"))
    same("Contested", truth["contested"], profile=profile.get("contested"),
         evidence_page=evidence.get("contested"), one_page=sheet_figures.get("contested"))

    # Every breakdown must cover every finding.
    for name, levels in (("profile", profile.get("evidence")), ("one_page", sheet_figures.get("evidence"))):
        if levels and sum(levels.values()) != truth["findings"]:
            problems.append(
                f"Evidence breakdown ({name}) adds up to {sum(levels.values())} of {truth['findings']} findings"
            )

    if comparison.get("total"):
        if comparison["single"] + comparison["multi"] != comparison["total"]:
            problems.append("Model comparison: single-model and shared findings do not add up to the total")
        if comparison.get("scope") != "findings":
            same("High-significance findings from one model", truth["high_single_model"],
                 comparison_text=comparison["single"])
        chart = str((graphics or {}).get("model_heatmap") or "")
        same("One-model findings", comparison["single"], chart=_chart_count(chart, "One model only"))
        same("Shared findings", comparison["multi"], chart=_chart_count(chart, "Stated by 2+ models"))

    knowledge = content.get("knowledge") or {}
    answering = int(knowledge.get("models_answering") or 0)
    if answering and int(knowledge.get("total") or 0) == truth["findings"]:
        majority = sum(1 for f in findings if is_majority(model_count(f, aliases), answering))
        same("Majority agreement", majority, knowledge_page=(knowledge.get("consensus") or {}).get("consensus"))

    citation = content.get("citation_summary") or {}
    if citation:
        judged, supported = citation.get("judged") or 0, citation.get("supported") or 0
        expected = round(100 * supported / judged) if judged else 0
        same("Citation support %", expected, summary=citation.get("supported_pct"))
        for row in (content.get("fact_check") or {}).get("by_model") or []:
            rate = citation_rate(row)
            same(f"Citation support for {row.get('display')}", rate["label"], fact_check_table=row.get("label"))
        fact_totals = {t["key"]: t["value"] for t in (content.get("fact_check") or {}).get("totals") or []}
        if fact_totals:
            same("Fully supporting citations", supported, fact_check_page=fact_totals.get("supported", 0))

    printed = {str(row.get("id")) for row in content.get("inventory") or []}
    uses_clusters = any(i.startswith("CL") for i in printed)
    prose = {k: content.get(k) for k in _PROSE_KEYS if content.get(k)}
    prose["brief"] = (content.get("meta") or {}).get("brief") or {}
    claims = {" ".join(str(f.get("claim") or "").split()) for f in findings}
    for path, text in _strings(prose):
        if " ".join(text.split()) in claims:
            continue  # a claim is the model's own words
        if uses_clusters and _RAW_REF.search(text):
            problems.append(f"Claim id {_RAW_REF.search(text).group(0)} in {path} is not an inventory id")
    for path, text in _strings({"knowledge": {"takeaway": knowledge.get("takeaway")}}):
        if _CONSENSUS.search(text or ""):
            problems.append(f"{path} calls agreement a consensus")
    for lead in ((content.get("meta") or {}).get("brief") or {}).get("leads") or []:
        if printed and str(lead.get("id")) not in printed:
            problems.append(f"Priority finding {lead.get('id')} is not in the claim inventory")
    return problems


def check_report(
    content: Mapping[str, Any],
    graphics: Mapping[str, str] | None = None,
    aliases: Mapping[str, str] | None = None,
) -> None:
    problems = find_problems(content, graphics, aliases)
    if problems:
        raise ReportInconsistency(
            "The report contradicts itself, so no PDF was written:\n  - " + "\n  - ".join(problems)
        )
