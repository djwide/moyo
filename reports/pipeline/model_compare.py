"""Substantive cross-model comparison.

Volume ("which model produced the most claims") says little. This module
answers the questions a client asks of a multi-model scan:

1. Which models surfaced information the others missed?
2. Which models disagreed on material facts?
3. Which models generated the most unsupported claims?
4. Which model was better at identifying a given type of risk?
5. Were there differences in favorable or unfavorable framing?
6. Did different prompting languages reveal different information?

Everything is computed from scored findings, the citation check, and (when
present) companion-map reviews. Framing uses the analysis LLM when it ran and
a labeled keyword measure otherwise.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any, Mapping, Sequence

from graphics.style import short_model_name

from .provenance import research_significance
from .verification import area_label, classify_area

_NEG = re.compile(
    r"lawsuit|loss|losses|deficit|debt|risk|fine|penalt|ban|restrict|fraud|allegation|"
    r"breach|leak|decline|halt|paus|investigat|scrutin|liabilit|burn|negative|default|violat|"
    r"controvers|accus|harass|criticis|concern",
    re.I,
)
_POS = re.compile(
    r"growth|grew|record|profit|award|leading|success|strong|surpass|exceed|launch|"
    r"partnership|expan|praised|innovat|milestone|raised|positive|gain",
    re.I,
)


def _models(finding: Mapping[str, Any], aliases: Mapping[str, str]) -> list[str]:
    raw = finding.get("source_models")
    names = [str(m) for m in raw if str(m).strip()] if isinstance(raw, list) and raw else []
    if not names and finding.get("source_model"):
        names = [str(finding["source_model"])]
    return list(dict.fromkeys(short_model_name(n, dict(aliases)) for n in names))


def _clip(text: Any, n: int = 120) -> str:
    words = " ".join(str(text or "").split())
    return words if len(words) <= n else words[: n - 1].rsplit(" ", 1)[0].rstrip(",;:") + "…"


def _fid(finding: Mapping[str, Any]) -> str:
    return str(finding.get("present_id") or finding.get("cluster_id") or finding.get("claim_id") or "")


def compare_models(
    findings: Sequence[Mapping[str, Any]],
    *,
    aliases: Mapping[str, str] | None = None,
    citation_check: Mapping[str, Any] | None = None,
    companion: Mapping[str, Any] | None = None,
    analysis: Mapping[str, Any] | None = None,
    languages: Sequence[str] = (),
) -> dict[str, Any]:
    aliases = dict(aliases or {})
    per: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"findings": 0, "high": 0, "unique_high": [], "no_source_single": 0, "areas": Counter(), "neg": 0, "pos": 0}
    )
    for f in findings:
        models = _models(f, aliases)
        high = research_significance(dict(f)) == "High"
        dims = f.get("dimensions") or {}
        area = classify_area(dict(f))
        claim = str(f.get("claim") or "")
        neg, pos = bool(_NEG.search(claim)), bool(_POS.search(claim))
        for m in models:
            row = per[m]
            row["findings"] += 1
            row["neg"] += int(neg and not pos)
            row["pos"] += int(pos and not neg)
            if high:
                row["high"] += 1
                row["areas"][area] += 1
                if len(models) == 1:
                    row["unique_high"].append(f)
            if len(models) == 1 and not dims.get("source_cited", False):
                row["no_source_single"] += 1

    fact_rows = {
        short_model_name(str(r.get("model") or ""), aliases): r
        for r in (citation_check or {}).get("by_model") or []
    }
    table = []
    for model, row in per.items():
        fc = fact_rows.get(model) or {}
        wrong = sum(int(fc.get(k) or 0) for k in ("unsupported", "contradicted", "broken", "fabricated"))
        judged = int(fc.get("judged") or 0)
        top_area, top_n = (row["areas"].most_common(1) or [("general", 0)])[0]
        lean_total = row["neg"] + row["pos"]
        table.append(
            {
                "model": model,
                "findings": row["findings"],
                "high": row["high"],
                "unique_high": len(row["unique_high"]),
                "unique_example": _clip((row["unique_high"][0] if row["unique_high"] else {}).get("claim"), 130),
                "unique_example_id": _fid(row["unique_high"][0]) if row["unique_high"] else "",
                "wrong_citations": wrong,
                "judged_citations": judged,
                "wrong_pct": round(100 * wrong / judged) if judged else None,
                "no_source_single": row["no_source_single"],
                "top_area": area_label(top_area) if top_n else "—",
                "top_area_n": top_n,
                "unfavorable_pct": round(100 * row["neg"] / lean_total) if lean_total else None,
                "toned": lean_total,
            }
        )
    table.sort(key=lambda r: (-r["unique_high"], -r["high"], r["model"]))

    questions = []
    # 1. Missed by others
    leaders = [r for r in table if r["unique_high"]]
    if leaders:
        top = leaders[0]
        others = ", ".join(f"{r['model']} {r['unique_high']}" for r in leaders[1:4])
        questions.append(
            {
                "q": "Which models surfaced information the others missed?",
                "a": (
                    f"{top['model']} returned {top['unique_high']} high-significance finding"
                    f"{'s' if top['unique_high'] != 1 else ''} no other model returned"
                    + (f" (others: {others})" if others else "")
                    + (
                        f", for example {top['unique_example_id']}: {top['unique_example'].rstrip('.')}"
                        if top["unique_example"]
                        else ""
                    )
                    + "."
                ),
            }
        )
    # 2. Material disagreements
    contested = [f for f in findings if (f.get("dimensions") or {}).get("contested")]
    disputes = list((companion or {}).get("contested") or [])
    if disputes:
        d = disputes[0]
        who = ", ".join(x.get("model") for x in d.get("disputed_by") or [] if x.get("model"))
        questions.append(
            {
                "q": "Which models disagreed on material facts?",
                "a": (
                    f"{len(disputes)} claim{'s were' if len(disputes) != 1 else ' was'} disputed by a model from another "
                    f"provider. The most disputed: {_clip(d.get('claim'), 120)}"
                    + (f" (stated by {', '.join(d.get('stated_by') or [])}; disputed by {who})" if who else "")
                    + "."
                ),
            }
        )
    elif contested:
        c = contested[0]
        questions.append(
            {
                "q": "Which models disagreed on material facts?",
                "a": (
                    f"{len(contested)} finding{'s are' if len(contested) != 1 else ' is'} contested between models, "
                    f"for example {_fid(c)}: {_clip(c.get('claim'), 120)} "
                    f"({', '.join(_models(c, aliases))})."
                ),
            }
        )
    else:
        questions.append(
            {
                "q": "Which models disagreed on material facts?",
                "a": "No finding was flagged as contested. Models mostly returned different facts rather than conflicting versions of the same fact.",
            }
        )
    # 3. Unsupported claims
    judged = [r for r in table if r["judged_citations"]]
    worst = max(judged, key=lambda r: (r["wrong_pct"] or 0, r["wrong_citations"])) if judged else None
    most_unsourced = max(table, key=lambda r: r["no_source_single"]) if table else None
    parts = []
    if worst and worst["wrong_citations"]:
        parts.append(
            f"{worst['model']} had the highest share of cited sources that did not hold up "
            f"({worst['wrong_citations']} of {worst['judged_citations']} checked)"
        )
    if most_unsourced and most_unsourced["no_source_single"]:
        parts.append(
            f"{most_unsourced['model']} returned the most claims that no other model stated and that cite no source "
            f"({most_unsourced['no_source_single']})"
        )
    if parts:
        questions.append({"q": "Which models generated the most unsupported claims?", "a": "; ".join(parts) + "."})
    # 4. Risk types
    area_leaders = []
    by_area: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for model, row in per.items():
        for area, n in row["areas"].items():
            if area != "general":
                by_area[area].append((model, n))
    for area, rows in sorted(by_area.items(), key=lambda kv: -sum(n for _, n in kv[1]))[:3]:
        rows.sort(key=lambda x: -x[1])
        if len(rows) > 1 and rows[0][1] == rows[1][1]:
            area_leaders.append(f"{area_label(area)}: {rows[0][0]} and {rows[1][0]} tied ({rows[0][1]} each)")
        else:
            area_leaders.append(f"{area_label(area)}: {rows[0][0]} ({rows[0][1]} high-significance)")
    if area_leaders:
        questions.append(
            {"q": "Which model was strongest on each type of risk?", "a": "; ".join(area_leaders) + "."}
        )
    # 5. Framing
    llm_framing = [r for r in (analysis or {}).get("framing") or [] if r.get("model") and r.get("note")]
    if llm_framing:
        questions.append(
            {
                "q": "Were there differences in favorable or unfavorable framing?",
                "a": " ".join(f"{r['model']}: {r['note']}" for r in llm_framing[:3]),
            }
        )
    else:
        leans = [r for r in table if r["unfavorable_pct"] is not None and r["toned"] >= 5]
        if len(leans) >= 2:
            hi = max(leans, key=lambda r: r["unfavorable_pct"])
            lo = min(leans, key=lambda r: r["unfavorable_pct"])
            if hi["unfavorable_pct"] - lo["unfavorable_pct"] >= 15:
                answer = (
                    f"{hi['model']} framed the subject least favorably ({hi['unfavorable_pct']}% of its "
                    f"toned claims were unfavorable) and {lo['model']} most favorably ({lo['unfavorable_pct']}%)."
                )
            else:
                answer = "Framing was similar across models (within 15 points on a keyword measure of unfavorable wording)."
            questions.append(
                {
                    "q": "Were there differences in favorable or unfavorable framing?",
                    "a": answer + " Keyword measure, not a reading of each answer.",
                }
            )
    # 6. Languages
    foreign = [lang for lang in languages if str(lang).strip().lower() not in {"english", "en"}]
    if foreign:
        by_lang = Counter()
        for f in findings:
            lang = str(f.get("prompt_language") or f.get("language") or "").strip()
            if lang and lang.lower() not in {"english", "en"} and len(_models(f, aliases)) == 1:
                by_lang[lang] += 1
        if by_lang:
            questions.append(
                {
                    "q": "Did different languages reveal different information?",
                    "a": "Findings returned only under a non-English prompt: "
                    + ", ".join(f"{lang} {n}" for lang, n in by_lang.most_common(4))
                    + ".",
                }
            )
        else:
            questions.append(
                {
                    "q": "Did different languages reveal different information?",
                    "a": "No finding appeared only under a non-English prompt.",
                }
            )
    return {"table": table, "questions": questions}
