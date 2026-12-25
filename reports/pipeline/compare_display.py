"""The site's comparison display, for the Cross-Model Comparison page.

Same structure as a saved comparison on MoyoMap: a one-sentence result, counts,
then agreement, disagreement, and emphasis cards that show each side. Data
comes from the saved comparison of the model maps when the worker made one.
Otherwise the same cards are built from the scan's own findings, and the page
says so.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from .counts import is_contested, is_majority, models_of, tally
from .live_links import live_claim, public_map_href

GROUPS = (
    ("agreement", "Agreement"),
    ("disagreement", "Disagreement"),
    ("emphasis", "Emphasis"),
)
LIMITS = {"agreement": 3, "disagreement": 4, "emphasis": 3}


def _clip(text: Any, n: int) -> str:
    words = " ".join(str(text or "").split())
    return words


def _short_claim_models(text: Any, aliases: Mapping[str, str] | None = None) -> str:
    from graphics.style import short_model_name

    out = " ".join(str(text or "").split())
    aliases = dict(aliases or {})
    replacements = sorted(aliases.items(), key=lambda item: -len(item[0]))
    for raw, short in replacements:
        if raw and short and raw in out:
            out = out.replace(raw, short)
    for raw, short in (
        ("Qwen (Alibaba qwen4-max)", "Qwen"),
        ("Claude (Anthropic Opus 5.5)", "Claude"),
        ("ChatGPT (OpenAI gpt-6.2-astra)", "ChatGPT"),
        ("openai:gpt-6.2-astra", "ChatGPT"),
        ("anthropic:claude-opus-5.5", "Claude"),
        ("custom:qwen4-max", "Qwen"),
    ):
        out = out.replace(raw, short)
    return out


def _complete_sentences(text: Any) -> str:
    """Drop a trailing truncated clause so printed comparison lines stay whole."""
    words = " ".join(str(text or "").split())
    if not words.endswith(("…", "...")):
        return words
    trimmed = words.rstrip(".…")
    cut = max(trimmed.rfind(". "), trimmed.rfind("? "), trimmed.rfind("! "))
    if cut >= 40:
        return trimmed[: cut + 1]
    return trimmed.rstrip(" ,;:") + "."


def _texts(rows: Any, limit: int) -> list[str]:
    out = [_clip(r.get("claim") or r.get("title") if isinstance(r, Mapping) else r, 240) for r in rows or []]
    return [t for t in out if t][:limit]


def _from_saved(compare: Mapping[str, Any], maps: Sequence[Mapping[str, Any]], aliases: Mapping[str, str]) -> dict[str, Any]:
    from graphics.style import short_model_name

    by_id = {str(m.get("map_id") or ""): m for m in maps}
    letters: dict[str, str] = {}
    legend = []
    for index, row in enumerate(compare.get("maps") or []):
        map_id = str(row.get("id") or row.get("mapId") or row.get("projectId") or "")
        letter = chr(65 + index) if index < 26 else str(index + 1)
        letters[map_id] = letter
        known = by_id.get(map_id) or {}
        legend.append(
            {
                "letter": letter,
                "label": known.get("model_display") or known.get("label") or row.get("title") or f"Map {letter}",
                "href": public_map_href(known.get("href")),
            }
        )
    names = {row["letter"]: row["label"] for row in legend}

    def side(raw: Mapping[str, Any]) -> dict[str, Any]:
        map_id = str(raw.get("mapId") or "")
        letter = letters.get(map_id, "")
        base = public_map_href((by_id.get(map_id) or {}).get("href"))
        number = str(raw.get("claimNumber") or "")
        models = [short_model_name(str(m), dict(aliases)) for m in raw.get("sourceModels") or []]
        return {
            "letter": letter,
            "label": names.get(letter) or ", ".join(dict.fromkeys(models)) or str(raw.get("title") or ""),
            "claim": _short_claim_models(_clip(raw.get("claim"), 220), aliases),
            "number": number,
            "href": f"{base}?claim={number}" if base and number else base,
        }

    groups = []
    for key, title in GROUPS:
        points = [p for p in compare.get(key) or [] if isinstance(p, Mapping)]
        groups.append(
            {
                "key": key,
                "title": title,
                "count": len(points),
                "points": [
                    {
                        "claim": _short_claim_models(_clip(p.get("claim"), 260), aliases),
                        "sides": [side(s) for s in p.get("sides") or [] if isinstance(s, Mapping)][:4],
                    }
                    for p in points[: LIMITS[key]]
                ],
            }
        )
    return {
        "source": "saved",
        "heading": str(compare.get("heading") or compare.get("title") or "Model comparison"),
        "bottom_line": _complete_sentences(compare.get("bottomLine") or ""),
        "href": public_map_href(compare.get("href")),
        "stale": bool(compare.get("stale")),
        "legend": legend,
        "groups": groups,
        "evidence_conflicts": [_short_claim_models(t, aliases) for t in _texts(compare.get("evidenceConflict"), 3)],
        "open_questions": [_short_claim_models(t, aliases) for t in _texts(compare.get("openQuestions"), 3)],
        "shared_citations": len(compare.get("sharedCitations") or []),
        "note": "Letters mark the model map each statement comes from. Each link opens the claim on its live map.",
    }


def _from_scan(
    findings: Sequence[Mapping[str, Any]],
    disputes: Sequence[Mapping[str, Any]],
    aliases: Mapping[str, str],
    live: Mapping[str, Any],
    n_answering: int,
) -> dict[str, Any]:
    def fid(f: Mapping[str, Any]) -> str:
        return str(f.get("present_id") or f.get("cluster_id") or f.get("claim_id") or "")

    def point(f: Mapping[str, Any], names: Sequence[str]) -> dict[str, Any]:
        link = live_claim(live, f.get("claim"))
        return {
            "claim": _short_claim_models(_clip(f.get("claim"), 260), aliases),
            "sides": [
                {
                    "letter": "", "label": ", ".join(names), "claim": "",
                    "number": link["number"], "href": link["href"], "ref": fid(f),
                }
            ],
        }

    high_first = sorted(findings, key=lambda f: -int(f.get("sensitivity") or 0))
    agree = [f for f in high_first if is_majority(len(models_of(f, aliases)), n_answering) and not is_contested(f)]
    alone = [
        f for f in high_first
        if (f.get("dimensions") or {}).get("significance") == "High"
        and len(models_of(f, aliases)) == 1 and not is_contested(f)
    ]
    contested = [f for f in high_first if is_contested(f)]
    dispute_points = [
        {
            "claim": _short_claim_models(_clip(d.get("claim"), 260), aliases),
            "sides": [
                {"letter": "", "label": ", ".join(d.get("stated_by") or []), "claim": "States this",
                 **live_claim(live, d.get("claim"))},
                *(
                    {
                        "letter": "", "label": x.get("model"), "number": "", "href": "",
                        "claim": _clip(x.get("reason") or "Disputes this", 200),
                    }
                    for x in (d.get("disputed_by") or [])[:2]
                ),
            ],
        }
        for d in disputes
        if d.get("disputed_by")
    ]
    against = dispute_points + [point(f, models_of(f, aliases)) for f in contested]
    # One example per model, so the largest model does not fill the column.
    spread: list[Mapping[str, Any]] = []
    seen: set[str] = set()
    for f in alone:
        name = models_of(f, aliases)[0]
        if name not in seen:
            seen.add(name)
            spread.append(f)
    counts = {"agreement": len(agree), "disagreement": len(against), "emphasis": len(alone)}
    rows = {
        "agreement": [point(f, models_of(f, aliases)) for f in agree[: LIMITS["agreement"]]],
        "disagreement": against[: LIMITS["disagreement"]],
        "emphasis": [point(f, models_of(f, aliases)) for f in spread[: LIMITS["emphasis"]]],
    }
    return {
        "source": "scan",
        "heading": "How the models compare",
        "bottom_line": (
            f"More than half of the models state the same thing in {counts['agreement']} of "
            f"{tally(findings, aliases)['findings']} findings; {counts['emphasis']} high-significance "
            f"finding{'s come' if counts['emphasis'] != 1 else ' comes'} from one model only."
        ),
        "href": "",
        "stale": False,
        "legend": [],
        "groups": [
            {"key": key, "title": title, "count": counts[key], "points": rows[key]} for key, title in GROUPS
        ],
        "evidence_conflicts": [],
        "open_questions": [],
        "shared_citations": 0,
        "note": (
            "Built from this scan's findings. Agreement: stated by more than half of the models. "
            "Disagreement: contested or disputed. Emphasis: high-significance findings only one model stated."
        ),
    }


def comparison_display(
    findings: Sequence[Mapping[str, Any]],
    *,
    companion: Mapping[str, Any] | None = None,
    aliases: Mapping[str, str] | None = None,
    live: Mapping[str, Any] | None = None,
    n_answering: int = 0,
) -> dict[str, Any]:
    companion = companion or {}
    saved = companion.get("comparison") or {}
    if any(saved.get(key) for key, _ in GROUPS):
        return _from_saved(saved, list(companion.get("maps") or []), dict(aliases or {}))
    return _from_scan(
        findings, list(companion.get("contested") or []), dict(aliases or {}), live or {}, n_answering
    )
