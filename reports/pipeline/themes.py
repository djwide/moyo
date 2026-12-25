"""Themes and subthemes for the Knowledge Map section.

A MoyoMap layout often has one section holding every claim (the question
itself), which makes the map exhibit say nothing. When the layout has fewer
than two usable themes, or one theme holds most findings, the findings are
regrouped:

1. With an LLM client: ``prompts/organize_themes.md`` returns 4–9 themes with
   subthemes over claim ids.
2. Without one (dry runs, no key): investigation areas from
   :mod:`pipeline.verification` become themes, finding categories subthemes.

Each theme row in the report carries counts on the three dimensions, open
questions, and a link to the matching MoyoMap branch or companion map.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from .verification import area_label, classify_area

PROMPT = Path(__file__).resolve().parent.parent / "prompts" / "organize_themes.md"
MIN_THEMES = 2
DOMINANT_SHARE = 0.6
DOMINANT_MIN = 30
MAX_THEMES = 9


def _cid(finding: Mapping[str, Any]) -> str:
    return str(finding.get("claim_id") or finding.get("moyomap_node_id") or "").strip()


def layout_themes(layout: Mapping[str, Any] | None, findings: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Themes as the MoyoMap layout has them (sections under the root)."""
    if not layout:
        return []
    from graphics.map_tree import MapTree

    tree = MapTree(layout, list(findings))
    out = []
    for theme_id, title, claims in tree.themes():
        if theme_id == "__loose__":
            continue
        subs = []
        for child in tree.children.get(theme_id, []):
            if child in tree.sections:
                ids = tree.subtree_claims(child)
                if ids:
                    subs.append({"title": tree.sections[child], "claim_ids": ids})
        out.append({"id": theme_id, "title": title, "claim_ids": list(claims), "subthemes": subs, "source": "map"})
    return out


def needs_regrouping(themes: list[dict[str, Any]], total: int) -> bool:
    if len(themes) < MIN_THEMES:
        return True
    biggest = max(len(t["claim_ids"]) for t in themes)
    return total >= DOMINANT_MIN and biggest / max(1, total) > DOMINANT_SHARE


def rule_themes(findings: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Investigation areas as themes; finding categories as subthemes."""
    by_area: dict[str, list[Mapping[str, Any]]] = {}
    for finding in findings:
        if not _cid(finding):
            continue
        by_area.setdefault(classify_area(dict(finding)), []).append(finding)
    themes = []
    for key, members in by_area.items():
        cats: dict[str, list[str]] = {}
        for m in members:
            cat = str(m.get("category") or "").replace("_", " ").strip().capitalize() or "Other"
            cats.setdefault(cat, []).append(_cid(m))
        ranked_cats = sorted(cats.items(), key=lambda kv: -len(kv[1]))
        limit = None if key == "general" else 5
        subs = [
            {"title": title, "claim_ids": ids}
            for title, ids in ranked_cats
            if len(ids) >= 2
        ][:limit]
        themes.append(
            {
                "id": f"theme:{key}",
                "title": area_label(key),
                "claim_ids": [_cid(m) for m in members],
                "subthemes": subs,
                "source": "rules",
            }
        )
    # A large catch-all bucket says nothing: split it by finding category.
    total = sum(len(t["claim_ids"]) for t in themes)
    general = next((t for t in themes if t["id"] == "theme:general"), None)
    if general and total and len(general["claim_ids"]) / total > 0.3:
        themes.remove(general)
        for sub in general["subthemes"]:
            themes.append(
                {
                    "id": f"theme:general:{sub['title'].lower()}",
                    "title": sub["title"],
                    "claim_ids": list(sub["claim_ids"]),
                    "subthemes": [],
                    "source": "rules",
                }
            )
        placed = {cid for sub in general["subthemes"] for cid in sub["claim_ids"]}
        rest = [cid for cid in general["claim_ids"] if cid not in placed]
        if rest:
            themes.append({"id": "theme:general", "title": "Other matters", "claim_ids": rest, "subthemes": [], "source": "rules"})
    themes.sort(key=lambda t: (t["id"] == "theme:general", -len(t["claim_ids"])))
    return themes


def _load_json(text: str) -> dict[str, Any] | None:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < 0:
        return None
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def parse_llm_themes(text: str, known: set[str]) -> list[dict[str, Any]] | None:
    data = _load_json(text)
    if not data or not isinstance(data.get("themes"), list):
        return None
    used: set[str] = set()
    themes = []
    for index, row in enumerate(data["themes"][:MAX_THEMES], start=1):
        if not isinstance(row, dict):
            continue
        title = " ".join(str(row.get("title") or "").split())[:80]
        if not title:
            continue
        subs = []
        ids_all: list[str] = []
        for sub in row.get("subthemes") or []:
            if not isinstance(sub, dict):
                continue
            ids = [i for i in (str(x) for x in sub.get("claim_ids") or []) if i in known and i not in used]
            used.update(ids)
            if ids:
                subs.append({"title": " ".join(str(sub.get("title") or "").split())[:80] or title, "claim_ids": ids})
                ids_all.extend(ids)
        extra = [i for i in (str(x) for x in row.get("claim_ids") or []) if i in known and i not in used]
        used.update(extra)
        ids_all.extend(extra)
        if ids_all:
            themes.append({"id": f"theme:{index}", "title": title, "claim_ids": ids_all, "subthemes": subs, "source": "llm"})
    return themes or None


def llm_themes(findings: Sequence[Mapping[str, Any]], client: Any) -> list[dict[str, Any]] | None:
    if client is None or not PROMPT.is_file():
        return None
    claims = [
        {"id": _cid(f), "claim": str(f.get("summary") or f.get("claim") or "")[:220]}
        for f in findings
        if _cid(f)
    ]
    if not claims:
        return None
    prompt = PROMPT.read_text(encoding="utf-8").replace(
        "{{ claims_json }}", json.dumps(claims, ensure_ascii=False)
    )
    try:
        text = client.complete(prompt) or ""
    except Exception:
        return None
    themes = parse_llm_themes(text, {c["id"] for c in claims})
    if not themes:
        return None
    # Claims the model left out go to the rule themes, so nothing is dropped.
    placed = {cid for t in themes for cid in t["claim_ids"]}
    rest = [f for f in findings if _cid(f) and _cid(f) not in placed]
    if rest:
        leftovers = [cid for t in rule_themes(rest) for cid in t["claim_ids"]]
        themes.append({"id": "theme:other", "title": "Other findings", "claim_ids": leftovers, "subthemes": [], "source": "llm"})
    return themes


def organize_themes(
    findings: Sequence[Mapping[str, Any]],
    layout: Mapping[str, Any] | None,
    *,
    client: Any = None,
) -> list[dict[str, Any]]:
    """Map themes when usable; otherwise LLM themes; otherwise rule themes."""
    rows = [f for f in findings if _cid(f)]
    themes = layout_themes(layout, rows)
    if themes and not needs_regrouping(themes, len(rows)):
        return themes
    return llm_themes(rows, client) or rule_themes(rows)


def themes_layout(themes: Sequence[Mapping[str, Any]], topic: str = "") -> dict[str, Any]:
    """tree_layout-shaped dict so the map exhibits draw the regrouped themes."""
    nodes: list[dict[str, Any]] = []
    for theme in themes:
        nodes.append({"id": theme["id"], "kind": "section", "title": theme["title"], "parent": "root"})
        for cid in theme["claim_ids"]:
            nodes.append({"id": cid, "kind": "claim", "parent": theme["id"]})
    return {"version": 1, "topic": topic, "root": "root", "nodes": nodes}


def _norm_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(w) > 3}


def _theme_link(title: str, companion_maps: Sequence[Mapping[str, Any]], map_url: str) -> tuple[str, str]:
    words = _norm_words(title)
    best, best_score = None, 0
    for row in companion_maps:
        if str(row.get("kind") or "") == "model" or not row.get("href"):
            continue
        score = len(words & _norm_words(str(row.get("theme") or row.get("label") or "")))
        if score > best_score:
            best, best_score = row, score
    if best:
        return str(best["href"]), "Companion map"
    if map_url:
        return map_url, "MoyoMap"
    return "", ""


def theme_rows(
    themes: Sequence[Mapping[str, Any]],
    findings: Sequence[Mapping[str, Any]],
    *,
    questions: Mapping[str, Sequence[str]] | None = None,
    companion_maps: Sequence[Mapping[str, Any]] = (),
    map_url: str = "",
    limit: int = 9,
) -> list[dict[str, Any]]:
    """One table row per theme: counts on the three dimensions, questions, link."""
    by_id = {_cid(f): f for f in findings if _cid(f)}
    questions = {str(k).strip().lower(): list(v) for k, v in (questions or {}).items()}
    rows = []
    for theme in list(themes)[:limit]:
        members = [by_id[c] for c in theme.get("claim_ids") or [] if c in by_id]
        if not members:
            continue
        dims = [m.get("dimensions") or {} for m in members]
        evidence = Counter(d.get("evidence") or "Unchecked" for d in dims)
        high = [m for m, d in zip(members, dims) if d.get("significance") == "High"]
        asked = questions.get(str(theme.get("title") or "").strip().lower()) or []
        if not asked:
            open_high = [
                m for m in high
                if (m.get("dimensions") or {}).get("evidence") != "Supported"
            ][:2]
            asked = [
                ("Disputed: " if (m.get("dimensions") or {}).get("contested") else "Unconfirmed: ")
                + " ".join(str(m.get("claim") or "").split())
                for m in open_high
            ]
        href, link_kind = _theme_link(str(theme.get("title") or ""), companion_maps, map_url)
        rows.append(
            {
                "title": theme.get("title"),
                "subthemes": [s.get("title") for s in theme.get("subthemes") or []][:4],
                "findings": len(members),
                "high": len(high),
                "evidence": {k: evidence.get(k, 0) for k in ("Supported", "Partial", "Unsupported", "Unchecked")},
                "multi_model": sum(1 for d in dims if int(d.get("agreement") or 1) >= 2),
                "questions": [str(q) for q in asked][:2],
                "href": href,
                "link_kind": link_kind,
            }
        )
    return rows


def _clip(text: str, n: int) -> str:
    words = " ".join(text.split())
    if len(words) <= n:
        return words
    return words[: n - 1].rsplit(" ", 1)[0].rstrip(",;:") + "…"
