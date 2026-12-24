"""Change report: what moved between two assessments of the same subject.

Compares this run with an earlier ``report_data.json`` and, when the earlier
report has a live map, with the edits people made on that map since. Six parts:

1. new claims
2. claims with more supporting evidence
3. claims disproved or corrected
4. changes in what the models generate
5. changes in exposure by model and language
6. outstanding investigations

A claim the models stopped returning is never listed as disproved. Only a
source that fails it, a new dispute, or a reviewer's edit puts a claim there.
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from .counts import answering_names, citation_rate, models_of, tally
from .dimensions import annotate_dimensions
from .drift import match_findings, report_rows
from .live_links import live_claim, public_map_href, safe_url
from .provenance import research_significance
from .textclean import plain_text
from .verification import verification_action

SHOWN = 10
_RANK = {"Unsupported": 0, "Unchecked": 1, "Partial": 2, "Supported": 3}
_NEGATION = re.compile(r"\b(?:not|never|no|denied|denies|without|false|cannot|didn't|wasn't|isn't)\b", re.I)
_URL = re.compile(r"https?://[^\s<>\"')\]]+")


def _dims(f: Mapping[str, Any]) -> Mapping[str, Any]:
    return f.get("dimensions") or {}


def _urls(f: Mapping[str, Any]) -> list[str]:
    found = [u.rstrip(".,;") for c in f.get("citations") or [] for u in _URL.findall(str(c))]
    return list(dict.fromkeys(found))


def _numbers(text: Any) -> set[str]:
    return {n.replace(",", "") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", str(text or ""))}


def _languages(f: Mapping[str, Any]) -> list[str]:
    from graphics.style import _LANGUAGE_SUFFIXES

    names = []
    for label in f.get("source_models") or []:
        match = re.search(r"\(([^()]+)\)\s*$", str(label))
        tag = match.group(1).strip() if match else ""
        # Known language names only: "(Anthropic Sonnet)" is a vendor tag.
        names.append(tag if tag.split(" (")[0].lower() in _LANGUAGE_SUFFIXES else "")
    if not any(names):
        names = [str(f.get("prompt_language") or f.get("language") or "").strip()]
    return list(dict.fromkeys(n or "English" for n in names))


def _when(value: Any) -> str:
    from datetime import datetime

    text = str(value or "")
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).strftime("%-d %B %Y")
    except ValueError:
        return text[:10]


def _sort_key(f: Mapping[str, Any]) -> tuple:
    dims = _dims(f)
    return (
        {"High": 0, "Medium": 1, "Low": 2}.get(str(dims.get("significance")), 3),
        -_RANK.get(str(dims.get("evidence")), 1),
        -int(dims.get("agreement") or 1),
        str(f.get("claim") or ""),
    )


def _by_group(findings: Sequence[Mapping[str, Any]], names) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for f in findings:
        for name in names(f):
            row = out.setdefault(name, {"findings": 0, "high": 0})
            row["findings"] += 1
            row["high"] += research_significance(dict(f)) == "High"
    return out


def _before_after(before: Mapping[str, Mapping[str, int]], after: Mapping[str, Mapping[str, int]]) -> list[dict[str, Any]]:
    """Rows for names in either run. A name absent from a run has no number, not zero."""
    rows = []
    for name in dict.fromkeys([*after, *before]):
        b, a = before.get(name), after.get(name)
        rows.append(
            {
                "name": name,
                "before": b["findings"] if b else None,
                "after": a["findings"] if a else None,
                "high_before": b["high"] if b else None,
                "high_after": a["high"] if a else None,
                "change": a["findings"] - b["findings"] if a and b else None,
                "note": "" if a and b else ("Not in the earlier assessment" if a else "Not in this assessment"),
            }
        )
    rows.sort(key=lambda r: (-(r["after"] or 0), r["name"]))
    return rows


def _roster(report: Mapping[str, Any]) -> list[str]:
    from graphics.style import full_model_name

    tested = (report.get("explore_meta") or {}).get("models_tested") or [
        m for f in report.get("findings") or [] for m in f.get("source_models") or [f.get("source_model")] if m
    ]
    return sorted({full_model_name(str(m)) for m in tested if str(m).strip()})


def _map_edits(history: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """Reviewer edits to claim text on the earlier report's live map."""
    out = []
    for entry in (history or {}).get("changes") or []:
        for change in entry.get("changes") or []:
            before, after = str(change.get("before") or "").strip(), str(change.get("after") or "").strip()
            if str(change.get("field") or "").lower() != "claim" or not before or not after or before == after:
                continue
            out.append({"claim": after, "before": before, "date": _when(entry.get("createdAt"))})
    return out


def build_changes(
    report_data: Mapping[str, Any],
    baseline: Mapping[str, Any],
    *,
    aliases: Mapping[str, str] | None = None,
    live: Mapping[str, Any] | None = None,
    shown: int = SHOWN,
) -> dict[str, Any]:
    names = dict(aliases or {})
    live = live or {}
    now, then = report_rows(report_data), report_rows(baseline)
    annotate_dimensions(now, len(answering_names(now, names)), names)
    annotate_dimensions(then, len(answering_names(then, names)), names)
    matched = match_findings(now, then)
    kept_then = set(matched.values())
    pairs = [(now[i], then[j]) for i, j in matched.items()]

    def item(f: Mapping[str, Any], note: str = "", **extra: Any) -> dict[str, Any]:
        dims = _dims(f)
        return {
            "id": str(f.get("present_id") or f.get("cluster_id") or f.get("claim_id") or ""),
            "claim": plain_text(f.get("claim") or ""),
            "significance": dims.get("significance"),
            "evidence": dims.get("evidence"),
            "agreement": dims.get("agreement_label"),
            "models": ", ".join(models_of(f, names)),
            "live": live_claim(live, f.get("claim")),
            "note": note,
            **extra,
        }

    new = sorted((now[i] for i in range(len(now)) if i not in matched), key=_sort_key)
    gone = sorted((then[j] for j in range(len(then)) if j not in kept_then), key=_sort_key)

    strengthened, refuted, reworded = [], [], []
    for cur, old in sorted(pairs, key=lambda p: _sort_key(p[0])):
        was, is_ = str(_dims(old).get("evidence")), str(_dims(cur).get("evidence"))
        fresh = [u for u in _urls(cur) if u not in _urls(old)]
        outcomes = {str(c.get("outcome")) for c in cur.get("citation_checks") or []}
        if is_ == "Unsupported" and was != "Unsupported":
            why = (
                "The cited source contradicts it"
                if "contradicted" in outcomes
                else "The cited link is dead or does not exist"
                if outcomes and outcomes <= {"broken", "fabricated", "blocked", "unreadable"}
                else "The cited source does not state it"
            )
            refuted.append(item(cur, f"{why}. Evidence was {was}.", kind="Failed a source check"))
        elif _dims(cur).get("contested") and not _dims(old).get("contested"):
            refuted.append(item(cur, "Models now disagree on a material point.", kind="Newly contested"))
        elif _RANK[is_] > _RANK[was] and is_ in {"Partial", "Supported"}:
            strengthened.append(item(cur, f"Evidence went from {was} to {is_}.", kind="Source check"))
        elif fresh and is_ != "Unsupported":
            url = safe_url(fresh[0])
            strengthened.append(
                item(
                    cur,
                    f"{len(fresh)} new cited source{'s' if len(fresh) != 1 else ''}, not yet confirmed to support it."
                    if is_ == "Unchecked"
                    else f"{len(fresh)} new cited source{'s' if len(fresh) != 1 else ''}.",
                    kind="New source",
                    url=url,
                )
            )
        old_text, new_text = str(old.get("claim") or ""), str(cur.get("claim") or "")
        if _numbers(old_text) != _numbers(new_text) or bool(_NEGATION.search(old_text)) != bool(_NEGATION.search(new_text)):
            reworded.append(item(cur, "", before=plain_text(old_text)))

    history = (report_data.get("companion_maps") or {}).get("baseline_history") or {}
    edits = _map_edits(history)
    corrected = [
        {
            **{k: "" for k in ("id", "significance", "evidence", "agreement", "models")},
            "claim": plain_text(row["claim"]),
            "before": plain_text(row["before"]),
            "kind": "Corrected by a reviewer",
            "note": f"Edited on the live map on {row['date']}." if row["date"] else "Edited on the live map.",
            "live": {"href": public_map_href(history.get("href")), "number": ""},
        }
        for row in edits
    ]

    open_now = [
        (i, f) for i, f in enumerate(now)
        if _dims(f).get("significance") == "High" and _dims(f).get("evidence") != "Supported"
    ]
    open_now.sort(key=lambda row: (row[0] not in matched, _sort_key(row[1])))
    since = _when(baseline.get("generated_at"))
    outstanding = [
        item(
            f,
            (f"Open since {since}" if since else "Open since the earlier assessment") if i in matched else "New",
            action=verification_action(dict(f)),
        )
        for i, f in open_now
    ]

    models_then, models_now = _roster(baseline), _roster(report_data)
    added = [m for m in models_now if m not in models_then]
    removed = [m for m in models_then if m not in models_now]
    langs_then = _by_group(then, _languages)
    langs_now = _by_group(now, _languages)
    caveats = []
    if added or removed:
        caveats.append(
            "The model roster changed, so some differences come from which models were asked."
            + (f" Added: {', '.join(added)}." if added else "")
            + (f" Removed: {', '.join(removed)}." if removed else "")
        )
    if set(langs_then) != set(langs_now):
        caveats.append("The prompting languages differ between the two assessments.")
    caveats.append(
        "Claims are matched by wording. A heavily reworded claim can appear as both new and no longer returned."
    )
    if history.get("truncated"):
        caveats.append("The live map has more edits than the 100 most recent ones read here.")

    t_then, t_now = tally(then, names), tally(now, names)
    c_then = citation_rate((baseline.get("citation_check") or {}).get("totals") or {})
    c_now = citation_rate((report_data.get("citation_check") or {}).get("totals") or {})
    figures = [
        {"label": label, "before": t_then[key], "after": t_now[key], "change": t_now[key] - t_then[key]}
        for key, label in (
            ("findings", "Distinct findings"), ("high", "High significance"), ("source_cited", "Cite a source"),
            ("multi_model", "Returned by 2+ models"), ("contested", "Contested between models"),
        )
    ]
    figures.append(
        {"label": "Citations fully supporting, of judged", "before": c_then["label"], "after": c_now["label"], "change": None}
    )

    by_model = []
    for name in dict.fromkeys([*answering_names(now, names), *answering_names(then, names)]):
        by_model.append(
            {
                "name": name,
                "new": sum(1 for f in new if name in models_of(f, names)),
                "retained": sum(1 for a, _ in pairs if name in models_of(a, names)),
                "dropped": sum(1 for f in gone if name in models_of(f, names)),
                # Claims that survived, but that this model picked up or let go.
                "joined": sum(1 for a, b in pairs if name in models_of(a, names) and name not in models_of(b, names)),
                "left": sum(1 for a, b in pairs if name in models_of(b, names) and name not in models_of(a, names)),
            }
        )

    disproved = corrected + refuted

    def section(rows: list[Any], limit: int = shown) -> dict[str, Any]:
        return {"count": len(rows), "rows": rows[:limit]}

    high_new = sum(1 for f in new if _dims(f).get("significance") == "High")
    return {
        "since": since,
        "until": _when(report_data.get("generated_at")),
        "baseline_run_id": baseline.get("run_id"),
        "takeaway": (
            f"{len(new)} new claim{'s' if len(new) != 1 else ''} ({high_new} high significance), "
            f"{len(strengthened)} with more support, {len(disproved)} disproved, disputed, or corrected, "
            f"and {len(outstanding)} high-significance claim{'s' if len(outstanding) != 1 else ''} still open."
        ),
        "figures": figures,
        "caveats": caveats,
        "new": section([item(f) for f in new]),
        "strengthened": section(strengthened),
        "disproved": section(disproved),
        "history_available": bool(history),
        "generation": {
            "retained": len(pairs),
            "dropped": section([item(f) for f in gone]),
            "reworded": section(reworded, 6),
            "by_model": by_model,
        },
        "exposure": {
            "models": _before_after(_by_group(then, lambda f: models_of(f, names)), _by_group(now, lambda f: models_of(f, names))),
            "languages": _before_after(langs_then, langs_now),
        },
        "outstanding": section(outstanding),
    }


def check_changes(changes: Mapping[str, Any], drift: Mapping[str, Any] | None) -> list[str]:
    """The change report and the report's own change section must agree."""
    problems = []
    figures = {row["label"]: row for row in changes["figures"]}["Distinct findings"]
    new, kept = changes["new"]["count"], changes["generation"]["retained"]
    gone = changes["generation"]["dropped"]["count"]
    if new + kept != figures["after"] or gone + kept != figures["before"]:
        problems.append("New, retained, and dropped claims do not add up to the two totals")
    for key, value in (("new", new), ("retained", kept), ("dropped", gone)):
        if drift and drift.get(key) is not None and drift[key] != value:
            problems.append(f"Change section prints {drift[key]} {key} claims, the change report {value}")
    return problems
