"""MoyoMap exhibits for the PDF: the claim map drawn as a static tree.

Two exhibit kinds:

- **Overview**: topic → themes (sections). Each theme shows how many findings
  it holds and a known / found / inferred composition bar.
- **Theme detail**: one theme → its top findings (and up to two sub-claims
  each). Each finding carries a knowledge-mode stripe, a model-count badge,
  and a fact-check icon when its citation was checked.

The tree comes from ``tree_layout.json`` (same file MoyoMap ingests). When it
is missing, :func:`tree_from_findings` rebuilds it from MoyoMap parent ids or
finding categories, so every report gets map exhibits.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence

from .knowledge_charts import MODE_COLORS, MODE_LEGEND, MODES, STATUS_GROUPS, _icon, _wrap
from .style import CREAM, FONT, FONT_MONO, INK, MUTED, RULE, WHITE, escape_xml, svg_root

ROOT = "root"
WIDTH = 640
OVERVIEW_MAX_THEMES = 12
OUTCOME_ICON = {
    member: (icon, color)
    for _key, _label, color, icon, members in STATUS_GROUPS
    for member in members
}
# Best outcome wins when a finding has several checked citations.
OUTCOME_ORDER = ("supported", "partial", "unsupported", "contradicted", "broken", "fabricated", "blocked", "unreadable")


def _t(x: float, y: float, value: Any, *, size: float = 11, anchor: str = "start",
       weight: str = "400", fill: str = INK, mono: bool = False) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-family="{FONT_MONO if mono else FONT}" '
        f'font-size="{size}" font-weight="{weight}" fill="{fill}">{escape_xml(str(value))}</text>'
    )


# --------------------------------------------------------------------------
# Tree model
# --------------------------------------------------------------------------


def tree_from_findings(
    findings: Sequence[Mapping[str, Any]],
    *,
    topic: str = "",
    section_titles: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """A tree_layout-shaped dict when no ``tree_layout.json`` exists."""
    section_titles = dict(section_titles or {})
    claim_ids = {str(f.get("claim_id") or f.get("moyomap_node_id") or "") for f in findings}
    nodes: list[dict[str, Any]] = []
    sections: dict[str, str] = {}
    has_map_parents = any(str(f.get("moyomap_parent_id") or "").strip() for f in findings)
    for finding in findings:
        claim_id = str(finding.get("claim_id") or finding.get("moyomap_node_id") or "").strip()
        if not claim_id:
            continue
        if has_map_parents:
            parent = str(finding.get("moyomap_parent_id") or "").strip() or ROOT
            if parent != ROOT and parent not in claim_ids and parent not in sections:
                title = section_titles.get(parent) or ""
                if title:
                    sections[parent] = title
                else:
                    parent = ROOT
        else:
            category = str(finding.get("category") or "").strip()
            if category and category != "unclassified":
                parent = f"section:{category}"
                sections.setdefault(parent, category.replace("_", " ").capitalize())
            else:
                parent = ROOT
        nodes.append({"id": claim_id, "kind": "claim", "parent": parent})
    section_nodes = [
        {"id": sid, "kind": "section", "title": title, "parent": ROOT}
        for sid, title in sections.items()
    ]
    return {"version": 1, "topic": topic, "root": ROOT, "nodes": section_nodes + nodes}


class MapTree:
    def __init__(self, layout: Mapping[str, Any], findings: Sequence[Mapping[str, Any]]):
        self.topic = str(layout.get("topic") or "")
        self.by_id: dict[str, dict[str, Any]] = {}
        for finding in findings:
            for key in (finding.get("claim_id"), finding.get("moyomap_node_id")):
                if key and str(key) not in self.by_id:
                    self.by_id[str(key)] = dict(finding)
        self.rank = {}
        for index, finding in enumerate(findings):
            key = str(finding.get("claim_id") or finding.get("moyomap_node_id") or "")
            self.rank.setdefault(key, index)
        self.children: dict[str, list[str]] = defaultdict(list)
        self.sections: dict[str, str] = {}
        for node in layout.get("nodes") or []:
            node_id = str(node.get("id") or "").strip()
            if not node_id:
                continue
            parent = str(node.get("parent") or ROOT).strip() or ROOT
            if node.get("kind") == "section":
                self.sections[node_id] = str(node.get("title") or "Theme")
                self.children[ROOT].append(node_id)
                continue
            if node_id not in self.by_id:
                continue  # claim text lives on report_data; skip unknown ids
            self.children[parent].append(node_id)
        # Claims whose parent is unknown hang off the root.
        known = set(self.by_id) | set(self.sections) | {ROOT}
        for parent in list(self.children):
            if parent not in known:
                self.children[ROOT].extend(self.children.pop(parent))
        for parent, kids in self.children.items():
            kids.sort(key=lambda k: (k not in self.sections, self.rank.get(k, 10**6)))

    def subtree_claims(self, node_id: str) -> list[str]:
        out: list[str] = []
        stack = list(self.children.get(node_id, []))
        while stack:
            current = stack.pop()
            if current in self.by_id:
                out.append(current)
            stack.extend(self.children.get(current, []))
        return out

    def themes(self) -> list[tuple[str, str, list[str]]]:
        """(id, title, claim ids) for each section, biggest first.

        Claims attached directly to the root are grouped as "Other findings".
        """
        rows = []
        loose: list[str] = []
        for child in self.children.get(ROOT, []):
            if child in self.sections:
                claims = self.subtree_claims(child)
                if claims:
                    rows.append((child, self.sections[child], claims))
            elif child in self.by_id:
                loose.append(child)
                loose.extend(self.subtree_claims(child))
        rows.sort(key=lambda row: (-len(row[2]), min(self.rank.get(c, 10**6) for c in row[2])))
        if loose:
            rows.append(("__loose__", "Other findings" if rows else (self.topic or "Findings"), loose))
        return rows

    def mode_counts(self, claim_ids: Sequence[str]) -> dict[str, int]:
        counts = {mode: 0 for mode in MODES}
        for cid in claim_ids:
            mode = str(self.by_id[cid].get("knowledge_mode") or "")
            if mode in counts:
                counts[mode] += 1
        return counts


def _best_outcome(finding: Mapping[str, Any]) -> str | None:
    outcomes = [str(c.get("outcome") or "") for c in finding.get("citation_checks") or []]
    for outcome in OUTCOME_ORDER:
        if outcome in outcomes:
            return outcome
    return None


def _models(finding: Mapping[str, Any]) -> int:
    models = finding.get("source_models")
    if isinstance(models, list) and models:
        return len(models)
    return 1 if finding.get("source_model") else 0


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------


def _composition_bar(x: float, y: float, w: float, h: float, counts: Mapping[str, int]) -> str:
    total = sum(counts.values())
    if not total:
        return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{CREAM}"/>'
    parts = []
    cx = x
    present = [(m, counts[m]) for m in MODES if counts.get(m)]
    for i, (mode, value) in enumerate(present):
        seg = w * value / total
        draw = seg - (0 if i == len(present) - 1 else 2)
        parts.append(f'<rect x="{cx:.1f}" y="{y:.1f}" width="{max(draw, 1):.1f}" height="{h:.1f}" fill="{MODE_COLORS[mode]}"/>')
        cx += seg
    return "".join(parts)


def _mode_legend(y: float, *, with_status: bool) -> tuple[str, float]:
    parts = []
    x = 8.0
    for mode in MODES:
        label = MODE_LEGEND[mode]
        parts.append(f'<rect x="{x:.1f}" y="{y - 9:.1f}" width="11" height="11" rx="2" fill="{MODE_COLORS[mode]}"/>')
        parts.append(_t(x + 16, y, label, size=10))
        x += 16 + len(label) * 5.7 + 16
    height = 18.0
    if with_status:
        x, y2 = 8.0, y + 18
        parts.append(_t(x, y2, "Citation check:", size=10, fill=MUTED))
        x += 84
        for _key, label, color, icon, _m in STATUS_GROUPS:
            w = 16 + len(label) * 5.7 + 14
            if x + w > WIDTH - 4:
                x, y2 = 92.0, y2 + 16
            parts.append(_icon(icon, x + 6, y2 - 4, color))
            parts.append(_t(x + 15, y2, label, size=10))
            x += w
        height = (y2 - y) + 18
    return "".join(parts), height


def map_overview_svg(tree: MapTree, *, max_themes: int = OVERVIEW_MAX_THEMES) -> str:
    """Topic → themes, each with finding count and knowledge composition."""
    themes = tree.themes()[:max_themes]
    if not themes:
        return svg_root(WIDTH, 60, _t(16, 34, "The map has no findings yet.", fill=MUTED))
    legend, legend_h = _mode_legend(14, with_status=False)
    row_h, gap = 34, 8
    top = 14 + legend_h + 8
    height = top + len(themes) * (row_h + gap) + 6
    root_w = 150
    root_lines = _wrap(tree.topic or "Topic", 20, 4)
    root_h = len(root_lines) * 15 + 18
    root_y = top + (height - top - 6) / 2 - root_h / 2
    parts = [legend]
    parts.append(f'<rect x="0" y="{root_y:.1f}" width="{root_w}" height="{root_h:.1f}" rx="6" fill="{INK}"/>')
    for i, line in enumerate(root_lines):
        parts.append(_t(12, root_y + 20 + i * 15, line, size=12, weight="600", fill=WHITE))
    theme_x = root_w + 56
    theme_w = WIDTH - theme_x - 4
    peak = max(len(claims) for _id, _title, claims in themes) or 1
    for i, (_sid, title, claims) in enumerate(themes):
        y = top + i * (row_h + gap)
        mid = y + row_h / 2
        parts.append(
            f'<path d="M{root_w:.1f},{root_y + root_h / 2:.1f} C{root_w + 28:.1f},{root_y + root_h / 2:.1f} '
            f'{theme_x - 28:.1f},{mid:.1f} {theme_x:.1f},{mid:.1f}" stroke="{RULE}" stroke-width="1.4" fill="none"/>'
        )
        parts.append(f'<rect x="{theme_x:.1f}" y="{y:.1f}" width="{theme_w:.1f}" height="{row_h}" rx="5" '
                     f'fill="{CREAM}" stroke="{RULE}" stroke-width="1"/>')
        label = _wrap(title, 44, 1)[0]
        parts.append(_t(theme_x + 10, y + 14, label, size=11.5, weight="600"))
        bar_w = (theme_w - 70) * len(claims) / peak
        parts.append(_composition_bar(theme_x + 10, y + 21, max(bar_w, 4), 7, tree.mode_counts(claims)))
        parts.append(_t(theme_x + theme_w - 10, y + 14, f"{len(claims)} finding{'s' if len(claims) != 1 else ''}",
                        size=10, anchor="end", fill=MUTED, mono=True))
    hidden = len(tree.themes()) - len(themes)
    if hidden > 0:
        parts.append(_t(theme_x, height + 6, f"+ {hidden} smaller theme{'s' if hidden != 1 else ''} not shown",
                        size=10, fill=MUTED))
        height += 16
    return svg_root(WIDTH, height, "".join(parts))


def map_theme_svg(
    tree: MapTree,
    theme_id: str,
    title: str,
    claim_ids: Sequence[str],
    *,
    max_claims: int = 8,
    max_children: int = 2,
    more_note: str = "(see the Complete Claim Inventory)",
) -> str:
    """One theme and its top findings, with sub-claims indented."""
    with_status = any(tree.by_id[c].get("citation_checks") for c in claim_ids)
    legend, legend_h = _mode_legend(14, with_status=with_status)
    # Direct members first (those whose parent is the theme), then nested.
    if theme_id in tree.sections:
        direct = [c for c in tree.children.get(theme_id, []) if c in tree.by_id]
    else:
        direct = list(claim_ids)
    direct = sorted(direct, key=lambda c: tree.rank.get(c, 10**6))
    shown = direct[:max_claims]
    hidden = len(claim_ids) - len(shown) - sum(
        min(max_children, len([k for k in tree.children.get(c, []) if k in tree.by_id])) for c in shown
    )
    theme_w = 132
    claim_x = theme_w + 40
    claim_w = WIDTH - claim_x - 4
    rows: list[tuple[str, int]] = []
    for cid in shown:
        rows.append((cid, 0))
        kids = [k for k in tree.children.get(cid, []) if k in tree.by_id][:max_children]
        rows.extend((k, 1) for k in kids)
    top = 14 + legend_h + 8
    parts = [legend]
    y = float(top)
    anchors: list[tuple[float, int]] = []
    body: list[str] = []
    for cid, level in rows:
        finding = tree.by_id[cid]
        x = claim_x + level * 26
        w = claim_w - level * 26
        text = str(finding.get("claim") or finding.get("summary") or "")
        lines = _wrap(text, int((w - 70) / 6.1), 2 if level else 3)
        h = len(lines) * 14 + 12
        mode = str(finding.get("knowledge_mode") or "")
        stripe = MODE_COLORS.get(mode, RULE)
        body.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="4" fill="{WHITE}" '
                     f'stroke="{RULE}" stroke-width="1"/>')
        body.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="5" height="{h:.1f}" fill="{stripe}"/>')
        for li, line in enumerate(lines):
            body.append(_t(x + 13, y + 17 + li * 14, line, size=10.5 if level else 11, weight="400"))
        n_models = _models(finding)
        body.append(_t(x + w - 30, y + 17, f"×{n_models}", size=10, anchor="end", fill=MUTED, mono=True))
        outcome = _best_outcome(finding)
        if outcome and outcome in OUTCOME_ICON:
            icon, color = OUTCOME_ICON[outcome]
            body.append(_icon(icon, x + w - 14, y + 13, color))
        if level:
            parent_y = anchors[-1][0] if anchors else y
            body.append(f'<path d="M{claim_x + 12:.1f},{parent_y:.1f} V{y + h / 2:.1f} H{x:.1f}" '
                         f'stroke="{RULE}" stroke-width="1.2" fill="none"/>')
        else:
            anchors.append((y + h, 0))
        y += h + 6
    end_y = y
    if hidden > 0:
        body.append(_t(claim_x, y + 12, f"+ {hidden} more finding{'s' if hidden != 1 else ''} in this theme "
                       + more_note, size=10, fill=MUTED))
        end_y = y + 20
    # Theme box centered on the column of claims, with connectors.
    tlines = _wrap(title, 18, 5)
    th = len(tlines) * 14 + 30
    ty = top + max(0.0, (y - top) / 2 - th / 2)
    parts.append(f'<rect x="0" y="{ty:.1f}" width="{theme_w}" height="{th:.1f}" rx="6" fill="{CREAM}" '
                 f'stroke="{INK}" stroke-width="1.2"/>')
    for i, line in enumerate(tlines):
        parts.append(_t(10, ty + 18 + i * 14, line, size=11.5, weight="600"))
    parts.append(_composition_bar(10, ty + th - 14, theme_w - 20, 6, tree.mode_counts(claim_ids)))
    cy = ty + th / 2
    ry = float(top)
    for cid, level in rows:
        finding = tree.by_id[cid]
        text = str(finding.get("claim") or finding.get("summary") or "")
        w = claim_w - level * 26
        lines = _wrap(text, int((w - 70) / 6.1), 2 if level else 3)
        h = len(lines) * 14 + 12
        if level == 0:
            parts.append(f'<path d="M{theme_w},{cy:.1f} C{theme_w + 20},{cy:.1f} {claim_x - 20},{ry + h / 2:.1f} '
                         f'{claim_x},{ry + h / 2:.1f}" stroke="{RULE}" stroke-width="1.2" fill="none"/>')
        ry += h + 6
    parts.extend(body)
    return svg_root(WIDTH, max(end_y, ty + th) + 6, "".join(parts))


def map_exhibits(
    layout: Mapping[str, Any] | None,
    findings: Sequence[Mapping[str, Any]],
    *,
    topic: str = "",
    max_theme_exhibits: int = 4,
) -> list[dict[str, Any]]:
    """Exhibit records ``{key, title, caption, svg}`` for the report."""
    rows = [f for f in findings if isinstance(f, Mapping)]
    if not rows:
        return []
    layout = dict(layout or {}) or tree_from_findings(rows, topic=topic)
    if not layout.get("topic"):
        layout["topic"] = topic
    tree = MapTree(layout, rows)
    themes = tree.themes()
    if not themes:
        return []
    n = len(themes)
    scope = (
        f"the {OVERVIEW_MAX_THEMES} largest of the {n} themes"
        if n > OVERVIEW_MAX_THEMES
        else f"the {n} theme{'s' if n != 1 else ''}"
    )
    exhibits = [
        {
            "key": "map_overview",
            "title": "Knowledge map: themes",
            "caption": (
                f"The topic and {scope} the findings organize into. Bar length is the number "
                "of findings; colors split them into findings generated without web search, "
                "surfaced with web search, and model-generated inferences."
            ),
            "svg": map_overview_svg(tree),
        }
    ]
    for index, (theme_id, title, claims) in enumerate(themes[:max_theme_exhibits], start=1):
        exhibits.append(
            {
                "key": f"map_theme_{index}",
                "title": f"Knowledge map: {title}",
                "caption": (
                    "Top findings in this theme, in report order. ×N is how many models stated the "
                    "finding; the left stripe is how they knew it; the icon is the citation check."
                ),
                "svg": map_theme_svg(tree, theme_id, title, claims),
            }
        )
    return exhibits
