"""[3e] Drift: how this scan differs from an earlier scan of the same topic.

Findings are matched by normalized text, then by word overlap (Jaccard). A
finding is ``new`` (not in the baseline), ``retained``, or ``dropped`` (in the
baseline, gone now). Per-model drift uses each finding's source models.
"""

from __future__ import annotations

import re
from typing import Any

_WORD_RE = re.compile(r"[a-z0-9]{3,}")
_STOP = {
    "the", "and", "for", "with", "that", "this", "from", "was", "were", "are",
    "has", "have", "had", "its", "their", "which", "into", "about", "also",
}


def _words(text: str) -> frozenset[str]:
    return frozenset(w for w in _WORD_RE.findall((text or "").lower()) if w not in _STOP)


def _claim_text(finding: dict[str, Any]) -> str:
    return str(finding.get("claim") or finding.get("summary") or "")


def _models(finding: dict[str, Any]) -> list[str]:
    models = finding.get("source_models")
    if isinstance(models, list) and models:
        return [str(m) for m in models if str(m).strip()]
    model = str(finding.get("source_model") or "").strip()
    return [model] if model else []


def report_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    """Distinct findings of a run, selected the way the report's inventory is."""
    from .audience import normalize_audience, retain_finding
    from .cluster import dedupe_findings_by_group, present_id

    voice = normalize_audience(report.get("audience"))
    rows = [
        dict(row)
        for row in report.get("findings_all") or report.get("findings") or []
        if isinstance(row, dict) and _claim_text(row).strip() and retain_finding(row, voice)
    ]
    rows = dedupe_findings_by_group(rows)
    for row in rows:
        row["present_id"] = present_id(row)
    return rows


def match_findings(
    current: list[dict[str, Any]],
    baseline: list[dict[str, Any]],
    *,
    threshold: float = 0.55,
) -> dict[int, int]:
    """Greedy one-to-one match: current index → baseline index."""
    cur_words = [_words(_claim_text(f)) for f in current]
    base_words = [_words(_claim_text(f)) for f in baseline]
    pairs: list[tuple[float, int, int]] = []
    for i, cw in enumerate(cur_words):
        if not cw:
            continue
        for j, bw in enumerate(base_words):
            if not bw:
                continue
            inter = len(cw & bw)
            if not inter:
                continue
            score = inter / len(cw | bw)
            if score >= threshold:
                pairs.append((score, i, j))
    pairs.sort(reverse=True)
    used_i: set[int] = set()
    used_j: set[int] = set()
    matched: dict[int, int] = {}
    for _score, i, j in pairs:
        if i in used_i or j in used_j:
            continue
        matched[i] = j
        used_i.add(i)
        used_j.add(j)
    return matched


def build_drift(
    report_data: dict[str, Any],
    baseline: dict[str, Any],
    *,
    max_examples: int = 5,
) -> dict[str, Any]:
    from .cluster import present_id

    current = report_rows(report_data)
    prior = report_rows(baseline)
    matched = match_findings(current, prior)
    matched_prior = set(matched.values())

    per_model: dict[str, dict[str, int]] = {}

    def bump(models: list[str], key: str) -> None:
        for model in models or ["unknown"]:
            row = per_model.setdefault(model, {"new": 0, "retained": 0, "dropped": 0})
            row[key] += 1

    new_rows, retained_rows, dropped_rows = [], [], []
    for i, finding in enumerate(current):
        if i in matched:
            retained_rows.append(finding)
            bump(_models(finding), "retained")
        else:
            new_rows.append(finding)
            bump(_models(finding), "new")
        finding["drift"] = "retained" if i in matched else "new"
    # ``report_rows`` returns copies: tag the report's own findings too.
    state = {row["present_id"]: row["drift"] for row in current}
    for group in (report_data.get("findings") or [], report_data.get("findings_all") or []):
        for finding in group:
            if isinstance(finding, dict) and present_id(finding) in state:
                finding["drift"] = state[present_id(finding)]
    for j, finding in enumerate(prior):
        if j not in matched_prior:
            dropped_rows.append(finding)
            bump(_models(finding), "dropped")

    def examples(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "claim_id": row.get("claim_id"),
                "claim": row.get("claim") or row.get("summary"),
                "models": _models(row),
            }
            for row in rows[:max_examples]
        ]

    drift = {
        "baseline_run_id": baseline.get("run_id"),
        "baseline_generated_at": baseline.get("generated_at"),
        "new": len(new_rows),
        "retained": len(retained_rows),
        "dropped": len(dropped_rows),
        "by_model": [
            {"model": model, **counts}
            for model, counts in sorted(
                per_model.items(),
                key=lambda item: (-sum(item[1].values()), item[0]),
            )
        ],
        "new_examples": examples(new_rows),
        "dropped_examples": examples(dropped_rows),
    }
    report_data["drift"] = drift
    return drift


def drift_takeaway(drift: dict[str, Any]) -> str:
    when = str(drift.get("baseline_generated_at") or "")[:10]
    since = f" since the scan of {when}" if when else " since the previous scan"
    return (
        f"{drift.get('new', 0)} findings are new{since}, "
        f"{drift.get('retained', 0)} were stated again, and "
        f"{drift.get('dropped', 0)} no longer appear."
    )
