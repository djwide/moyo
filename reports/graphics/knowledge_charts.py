"""Static report figures: what models know / found / inferred, agreement,
inference chains, citation fact-check, and drift.

Static PDF figures: no hover layer. Identity is never color-alone: every
series is named in a legend and counts are printed on or beside the marks.
Knowledge-mode hues were validated with the dataviz palette checker
(light surface, all pairs): ``#008F7E`` / ``#5B5FC7`` / ``#C9822B``.
Fact-check status colors are the reserved status steps and always ship with
an icon and a label.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from pipeline.counts import citation_rate, majority_min

from .style import (
    CREAM,
    FONT,
    FONT_MONO,
    INK,
    MUTED,
    RULE,
    TEAL,
    TEAL_DEEP,
    WHITE,
    escape_xml,
    short_model_name,
    svg_root,
)

LABEL_SIZE = 12
SMALL_SIZE = 10.5
GAP = 2  # surface gap between adjacent fills

MODE_COLORS = {
    "recalled": "#008F7E",
    "retrieved": "#5B5FC7",
    "inferred": "#C9822B",
}
MODE_LEGEND = {
    "recalled": "Generated without web search",
    "retrieved": "Surfaced with web search",
    "inferred": "Model-generated inference",
}
MODES = ("recalled", "retrieved", "inferred")

# Reserved status steps (good / warning / serious / critical) + neutral.
STATUS_GROUPS = (
    ("supported", "Supports claim", "#0aac23", "check", ("supported",)),
    ("partial", "Partly supports", "#fbb315", "half", ("partial",)),
    ("wrong", "Does not support / contradicts", "#dc3c3d", "cross", ("unsupported", "contradicted")),
    ("dead", "Broken or nonexistent", "#f18a59", "bang", ("broken", "fabricated")),
    ("unknown", "Paywalled / unreadable", "#C4BFB2", "dash", ("blocked", "unreadable")),
)


def _text(x: float, y: float, value: Any, *, size: float = LABEL_SIZE, anchor: str = "start",
          weight: str = "400", fill: str = INK, mono: bool = False) -> str:
    family = FONT_MONO if mono else FONT
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-family="{family}" '
        f'font-size="{size}" font-weight="{weight}" fill="{fill}">{escape_xml(str(value))}</text>'
    )


def _bar(x: float, y: float, w: float, h: float, fill: str, *, round_end: bool = False) -> str:
    if w <= 0:
        return ""
    if round_end and w > 6:
        r = min(4.0, h / 2)
        # Rounded only at the data end (right); square at the baseline.
        return (
            f'<path d="M{x:.1f},{y:.1f} H{x + w - r:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} '
            f'V{y + h - r:.1f} Q{x + w:.1f},{y + h:.1f} {x + w - r:.1f},{y + h:.1f} H{x:.1f} Z" fill="{fill}"/>'
        )
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{fill}"/>'


def _icon(kind: str, cx: float, cy: float, color: str) -> str:
    """Small status glyph drawn as paths (fonts may lack ✓ / ✗)."""
    ring = f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6" fill="{color}"/>'
    stroke = f'stroke="{WHITE}" stroke-width="1.8" fill="none" stroke-linecap="round"'
    if kind == "check":
        mark = f'<path d="M{cx - 3:.1f},{cy:.1f} L{cx - 0.8:.1f},{cy + 2.4:.1f} L{cx + 3.2:.1f},{cy - 2.6:.1f}" {stroke}/>'
    elif kind == "cross":
        mark = (f'<path d="M{cx - 2.6:.1f},{cy - 2.6:.1f} L{cx + 2.6:.1f},{cy + 2.6:.1f} '
                f'M{cx + 2.6:.1f},{cy - 2.6:.1f} L{cx - 2.6:.1f},{cy + 2.6:.1f}" {stroke}/>')
    elif kind == "half":
        mark = f'<path d="M{cx:.1f},{cy - 6:.1f} A6,6 0 0 1 {cx:.1f},{cy + 6:.1f} Z" fill="{WHITE}"/>'
    elif kind == "bang":
        mark = (f'<path d="M{cx:.1f},{cy - 3.2:.1f} L{cx:.1f},{cy + 0.8:.1f}" {stroke}/>'
                f'<circle cx="{cx:.1f}" cy="{cy + 3:.1f}" r="0.9" fill="{WHITE}"/>')
    else:
        mark = f'<path d="M{cx - 2.8:.1f},{cy:.1f} L{cx + 2.8:.1f},{cy:.1f}" {stroke}/>'
    return ring + mark


def _legend(items: Sequence[tuple[str, str]], *, x: float, y: float, width: float) -> tuple[str, float]:
    """Swatch legend that wraps. Returns (svg, height used)."""
    parts: list[str] = []
    cx, cy = x, y
    for label, color in items:
        w = 18 + len(label) * 6.1 + 16
        if cx + w > x + width and cx > x:
            cx = x
            cy += 18
        parts.append(f'<rect x="{cx:.1f}" y="{cy - 9:.1f}" width="11" height="11" rx="2" fill="{color}"/>')
        parts.append(_text(cx + 16, cy, label, size=SMALL_SIZE))
        cx += w
    return "".join(parts), (cy - y) + 18


def _empty(width: int, message: str) -> str:
    return svg_root(width, 60, _text(16, 34, message, fill=MUTED))


# --------------------------------------------------------------------------
# What models know / found / inferred
# --------------------------------------------------------------------------


def knowledge_by_model_svg(
    profile: Mapping[str, Any] | None,
    *,
    aliases: dict[str, str] | None = None,
    width: int = 640,
) -> str:
    """Stacked bars: per model, findings it recalled, found, or inferred."""
    rows = [r for r in (profile or {}).get("by_model") or [] if int(r.get("total") or 0) > 0]
    if not rows:
        return _empty(width, "No model produced a finding.")
    present = [m for m in MODES if any(int(r.get(m) or 0) for r in rows)] or list(MODES)
    legend, legend_h = _legend(
        [(MODE_LEGEND[m], MODE_COLORS[m]) for m in present], x=120, y=16, width=width - 130
    )
    label_w, value_w, bar_h, gap = 120, 40, 18, 10
    top = 16 + legend_h + 6
    height = top + len(rows) * (bar_h + gap) + 8
    usable = width - label_w - value_w - 8
    peak = max(int(r.get("total") or 0) for r in rows) or 1
    parts = [legend]
    for i, row in enumerate(rows):
        y = top + i * (bar_h + gap)
        name = short_model_name(str(row.get("model") or ""), aliases)
        parts.append(_text(label_w - 10, y + bar_h - 5, name, anchor="end", weight="600"))
        x = float(label_w)
        segs = [(m, int(row.get(m) or 0)) for m in present if int(row.get(m) or 0)]
        for k, (mode, value) in enumerate(segs):
            w = usable * value / peak
            last = k == len(segs) - 1
            draw_w = w - (0 if last else GAP)
            parts.append(_bar(x, y, max(draw_w, 1.5), bar_h, MODE_COLORS[mode], round_end=last))
            if draw_w >= 22:
                parts.append(_text(x + draw_w / 2, y + bar_h - 5, value, size=SMALL_SIZE,
                                   anchor="middle", fill=WHITE, mono=True))
            x += w
        parts.append(_text(x + 6, y + bar_h - 5, int(row.get("total") or 0), size=SMALL_SIZE, mono=True))
    parts.append(
        f'<line x1="{label_w}" y1="{top - 4}" x2="{label_w}" y2="{height - 6}" stroke="{RULE}" stroke-width="1"/>'
    )
    return svg_root(width, height, "".join(parts))


def agreement_histogram_svg(profile: Mapping[str, Any] | None, *, width: int = 640) -> str:
    """How many findings were stated by 1, 2, … N models."""
    hist = list((profile or {}).get("agreement_histogram") or [])
    n_models = int((profile or {}).get("models_answering") or 0)
    if not hist:
        return _empty(width, "No findings to compare across models.")
    counts = {int(h["models"]): int(h["claims"]) for h in hist}
    top_k = max(max(counts), n_models, 1)
    xs = list(range(1, top_k + 1))
    left, right, top, bottom = 48, 16, 20, 46
    height = 220
    plot_h = height - top - bottom
    plot_w = width - left - right
    peak = max(counts.values()) or 1
    slot = plot_w / len(xs)
    bar_w = min(48.0, slot * 0.6)
    consensus_min = majority_min(n_models) if n_models >= 2 else None
    parts = []
    for tick in (0, peak):
        y = top + plot_h - plot_h * tick / peak
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width - right}" y2="{y:.1f}" stroke="{RULE}" stroke-width="1"/>')
        parts.append(_text(left - 8, y + 4, tick, size=SMALL_SIZE, anchor="end", fill=MUTED, mono=True))
    for i, k in enumerate(xs):
        value = counts.get(k, 0)
        cx = left + slot * i + slot / 2
        h = plot_h * value / peak
        color = TEAL_DEEP if consensus_min and k >= consensus_min else (TEAL if k >= 2 else "#9FB7B2")
        if value:
            r = min(4.0, bar_w / 2, h)
            y0 = top + plot_h - h
            parts.append(
                f'<path d="M{cx - bar_w / 2:.1f},{top + plot_h:.1f} V{y0 + r:.1f} '
                f'Q{cx - bar_w / 2:.1f},{y0:.1f} {cx - bar_w / 2 + r:.1f},{y0:.1f} H{cx + bar_w / 2 - r:.1f} '
                f'Q{cx + bar_w / 2:.1f},{y0:.1f} {cx + bar_w / 2:.1f},{y0 + r:.1f} V{top + plot_h:.1f} Z" fill="{color}"/>'
            )
            parts.append(_text(cx, y0 - 5, value, size=SMALL_SIZE, anchor="middle", mono=True))
        parts.append(_text(cx, top + plot_h + 16, k, size=SMALL_SIZE, anchor="middle", mono=True))
    parts.append(_text(left + plot_w / 2, height - 8,
                       "Number of models that stated the finding", size=SMALL_SIZE, anchor="middle", fill=MUTED))
    if consensus_min:
        x0 = left + slot * (consensus_min - 1)
        parts.append(f'<line x1="{x0:.1f}" y1="{top - 6}" x2="{x0:.1f}" y2="{top + plot_h}" '
                     f'stroke="{INK}" stroke-width="1" stroke-dasharray="3 3"/>')
        parts.append(_text(x0 + 6, top + 4, "more than half of the models →", size=SMALL_SIZE, fill=INK))
    return svg_root(width, height, "".join(parts))


def _wrap(text: str, chars: int, max_lines: int) -> list[str]:
    words = " ".join(str(text or "").split()).split(" ")
    lines: list[str] = []
    line = ""
    for word in words:
        trial = f"{line} {word}".strip()
        if len(trial) <= chars:
            line = trial
            continue
        if line:
            lines.append(line)
        line = word
        if len(lines) == max_lines:
            break
    if line and len(lines) < max_lines:
        lines.append(line)
    if len(lines) == max_lines and len(" ".join(lines)) < len(" ".join(words)):
        lines[-1] = lines[-1][: max(0, chars - 1)].rstrip() + "…"
    return lines or [""]


def inference_chains_svg(
    inferences: Sequence[Mapping[str, Any]] | None,
    *,
    aliases: dict[str, str] | None = None,
    width: int = 640,
    max_rows: int = 4,
) -> str:
    """Premises → inference, one row per inferred finding."""
    rows = [r for r in (inferences or []) if str(r.get("claim") or "").strip()][:max_rows]
    if not rows:
        return _empty(width, "The models drew no inferences beyond what they stated as fact.")
    left_w = width * 0.46
    arrow_w = 34
    right_x = left_w + arrow_w
    right_w = width - right_x - 4
    parts: list[str] = []
    y = 8.0
    for row in rows:
        # Stated premises (solid) come first; reconstructed ones (dashed) are a
        # separate analysis call's proposal and are labeled as such.
        stated = [(str(p), False) for p in (row.get("premises") or [])][:3]
        rebuilt = [
            (f"Reconstructed: {p}", True)
            for p in ((row.get("reconstruction") or {}).get("proposed_premises") or [])
        ][: max(0, 3 - len(stated))]
        boxes = stated + rebuilt or [("No premises stated by the model", True)]
        premises = [text for text, _ in boxes]
        dashed = [flag for _, flag in boxes]
        prem_lines = [_wrap(p, int(left_w / 6.4) - 2, 24) for p in premises]
        concl = _wrap(str(row.get("claim") or ""), int(right_w / 6.6) - 2, 24)
        prem_h = sum(len(lines) * 14 + 12 for lines in prem_lines) + 4 * (len(prem_lines) - 1)
        concl_h = len(concl) * 15 + 30
        row_h = max(prem_h, concl_h)
        py = y + (row_h - prem_h) / 2
        mids = []
        for lines, is_dashed in zip(prem_lines, dashed):
            h = len(lines) * 14 + 12
            stroke = (f'stroke="{MUTED}" stroke-width="1" stroke-dasharray="4 3"' if is_dashed
                      else f'stroke="{RULE}" stroke-width="1"')
            fill = WHITE if is_dashed else CREAM
            parts.append(f'<rect x="0" y="{py:.1f}" width="{left_w:.1f}" height="{h:.1f}" rx="4" '
                         f'fill="{fill}" {stroke}/>')
            for li, line in enumerate(lines):
                parts.append(_text(10, py + 17 + li * 14, line, size=SMALL_SIZE,
                                   fill=MUTED if is_dashed else INK))
            mids.append(py + h / 2)
            py += h + 4
        cy = y + row_h / 2
        for my in mids:
            parts.append(f'<path d="M{left_w:.1f},{my:.1f} C{left_w + arrow_w / 2:.1f},{my:.1f} '
                         f'{left_w + arrow_w / 2:.1f},{cy:.1f} {right_x - 6:.1f},{cy:.1f}" '
                         f'stroke="{MUTED}" stroke-width="1.2" fill="none"/>')
        parts.append(f'<path d="M{right_x - 7:.1f},{cy - 4:.1f} L{right_x - 1:.1f},{cy:.1f} L{right_x - 7:.1f},{cy + 4:.1f} Z" fill="{MUTED}"/>')
        cy0 = y + (row_h - concl_h) / 2
        parts.append(f'<rect x="{right_x:.1f}" y="{cy0:.1f}" width="{right_w:.1f}" height="{concl_h:.1f}" rx="4" '
                     f'fill="{WHITE}" stroke="{MODE_COLORS["inferred"]}" stroke-width="2"/>')
        for li, line in enumerate(concl):
            parts.append(_text(right_x + 10, cy0 + 18 + li * 15, line, size=LABEL_SIZE - 0.5, weight="600"))
        models = ", ".join(dict.fromkeys(short_model_name(str(m), aliases) for m in row.get("models") or []))
        meta = models + (f" · confidence {row['confidence']}" if row.get("confidence") else "")
        parts.append(_text(right_x + 10, cy0 + concl_h - 9, meta, size=SMALL_SIZE - 1, fill=MUTED))
        y += row_h + 14
    return svg_root(width, y, "".join(parts))


# --------------------------------------------------------------------------
# Citation fact-check
# --------------------------------------------------------------------------


def citation_accuracy_svg(
    summary: Mapping[str, Any] | None,
    *,
    aliases: dict[str, str] | None = None,
    width: int = 640,
) -> str:
    """Per model: cited sources that support, partly support, or fail the claim."""
    rows = [r for r in (summary or {}).get("by_model") or [] if int(r.get("checked") or 0) > 0]
    if not rows:
        return _empty(width, "No cited sources were available to check.")
    groups = [g for g in STATUS_GROUPS if any(sum(int(r.get(k) or 0) for k in g[4]) for r in rows)]
    # Legend: icon + label for each status present.
    parts: list[str] = []
    lx, ly = 120.0, 14.0
    for _key, label, color, icon, _members in groups:
        w = 20 + len(label) * 6.1 + 16
        if lx + w > width - 4 and lx > 120:
            lx, ly = 120.0, ly + 18
        parts.append(_icon(icon, lx + 6, ly - 4, color))
        parts.append(_text(lx + 16, ly, label, size=SMALL_SIZE))
        lx += w
    label_w, value_w, bar_h, gap = 120, 88, 18, 10
    top = ly + 14
    height = top + len(rows) * (bar_h + gap) + 8
    usable = width - label_w - value_w - 8
    peak = max(int(r.get("checked") or 0) for r in rows) or 1
    for i, row in enumerate(rows):
        y = top + i * (bar_h + gap)
        parts.append(_text(label_w - 10, y + bar_h - 5,
                           short_model_name(str(row.get("model") or ""), aliases), anchor="end", weight="600"))
        x = float(label_w)
        segs = [(g, sum(int(row.get(k) or 0) for k in g[4])) for g in groups]
        segs = [(g, v) for g, v in segs if v]
        for k, (group, value) in enumerate(segs):
            w = usable * value / peak
            last = k == len(segs) - 1
            draw_w = w - (0 if last else GAP)
            parts.append(_bar(x, y, max(draw_w, 1.5), bar_h, group[2], round_end=last))
            if draw_w >= 22:
                ink = "#0b0b0b" if group[0] in {"partial", "unknown"} else WHITE
                parts.append(_text(x + draw_w / 2, y + bar_h - 5, value, size=SMALL_SIZE,
                                   anchor="middle", fill=ink, mono=True))
            x += w
        rate = citation_rate(row)
        acc_txt = f"{rate['supported']}/{rate['judged']} · {rate['supported_pct']}%" if rate["judged"] else "none judged"
        parts.append(_text(x + 6, y + bar_h - 5, acc_txt, size=SMALL_SIZE, mono=True))
    parts.append(f'<line x1="{label_w}" y1="{top - 4}" x2="{label_w}" y2="{height - 6}" stroke="{RULE}" stroke-width="1"/>')
    return svg_root(width, height, "".join(parts))


# --------------------------------------------------------------------------
# Drift
# --------------------------------------------------------------------------


def drift_svg(
    drift: Mapping[str, Any] | None,
    *,
    aliases: dict[str, str] | None = None,
    width: int = 640,
) -> str:
    """Diverging bars per model: dropped findings left of zero, kept + new right."""
    rows = list((drift or {}).get("by_model") or [])
    if not rows:
        return _empty(width, "No earlier scan of this topic to compare against.")
    colors = {"dropped": "#A39E92", "retained": "#9FC9C1", "new": TEAL_DEEP}
    legend, legend_h = _legend(
        [("Dropped since last scan", colors["dropped"]), ("Stated again", colors["retained"]),
         ("New this scan", colors["new"])],
        x=120, y=16, width=width - 130,
    )
    label_w, bar_h, gap = 120, 16, 9
    top = 16 + legend_h + 4
    height = top + len(rows) * (bar_h + gap) + 8
    plot_w = width - label_w - 40
    left_peak = max(int(r.get("dropped") or 0) for r in rows)
    right_peak = max(int(r.get("retained") or 0) + int(r.get("new") or 0) for r in rows)
    total = (left_peak + right_peak) or 1
    zero = label_w + 20 + plot_w * left_peak / total
    unit = plot_w / total
    parts = [legend]
    for i, row in enumerate(rows):
        y = top + i * (bar_h + gap)
        parts.append(_text(label_w - 10, y + bar_h - 4,
                           short_model_name(str(row.get("model") or ""), aliases), anchor="end", weight="600"))
        dropped = int(row.get("dropped") or 0)
        retained = int(row.get("retained") or 0)
        new = int(row.get("new") or 0)
        if dropped:
            w = dropped * unit
            parts.append(_bar(zero - w, y, w - GAP / 2, bar_h, colors["dropped"]))
            parts.append(_text(zero - w - 4, y + bar_h - 4, dropped, size=SMALL_SIZE, anchor="end", mono=True))
        x = zero + GAP / 2
        if retained:
            w = retained * unit
            parts.append(_bar(x, y, w - (GAP if new else 0), bar_h, colors["retained"], round_end=not new))
            x += w
        if new:
            w = new * unit
            parts.append(_bar(x, y, w, bar_h, colors["new"], round_end=True))
            x += w
        if retained or new:
            parts.append(_text(x + 4, y + bar_h - 4, f"{retained}+{new}", size=SMALL_SIZE, mono=True))
    parts.append(f'<line x1="{zero:.1f}" y1="{top - 4}" x2="{zero:.1f}" y2="{height - 6}" stroke="{INK}" stroke-width="1"/>')
    return svg_root(width, height, "".join(parts))


# --------------------------------------------------------------------------
# Companion maps: cross-provider contests and bad citations
# --------------------------------------------------------------------------

# One-hue sequential ramp for contest rate (teal, validated --ordinal on
# white: monotone L, visible steps, light end 2.01:1). Ink flips to white
# from the third step.
CONTEST_STEPS = (
    (0.10, "#86C2B8", INK),
    (0.25, "#5AAE9F", INK),
    (0.40, "#3A8F81", WHITE),
    (0.60, "#2A6E63", WHITE),
    (1.01, "#1B4A43", WHITE),
)
CONTEST_BIN_LABELS = ("under 10%", "10–25%", "25–40%", "40–60%", "60%+")


def _contest_fill(rate: float) -> tuple[str, str]:
    for upper, fill, ink in CONTEST_STEPS:
        if rate < upper:
            return fill, ink
    return CONTEST_STEPS[-1][1], CONTEST_STEPS[-1][2]


def contest_heatmap_svg(
    contest: Mapping[str, Any] | None,
    *,
    width: int = 640,
) -> str:
    """Stated-by model (rows) × reviewer (columns): share of claims disputed.

    Each cell prints the rate and "contested of reviewed", so the number, not
    the shade, carries the value. Empty cells were not reviewed by that model
    (for example, the reviewer's own provider stated every claim).
    """
    contest = contest or {}
    stated = list(contest.get("stated") or [])
    reviewers = [r for r in contest.get("reviewers") or []]
    cells = contest.get("cells") or []
    if not stated or not reviewers:
        return _empty(width, "No second opinions were returned for the companion maps.")
    label_w = 128
    total_w = 74
    cols = len(reviewers)
    cell_w = min(118.0, (width - label_w - total_w - 8) / cols)
    cell_h = 38
    parts: list[str] = []
    # Legend: the five bins, ink labels beside swatches.
    legend, legend_h = _legend(
        [(label, fill) for label, (_u, fill, _i) in zip(CONTEST_BIN_LABELS, CONTEST_STEPS)],
        x=label_w, y=14, width=width - label_w - 4,
    )
    parts.append(_text(4, 14, "Disputed", size=SMALL_SIZE, fill=MUTED))
    parts.append(legend)
    head_y = 14 + legend_h + 6
    parts.append(_text(label_w - 10, head_y + 22, "Stated by ↓", size=SMALL_SIZE, anchor="end", fill=MUTED))
    for j, reviewer in enumerate(reviewers):
        cx = label_w + j * cell_w + cell_w / 2
        parts.append(_text(cx, head_y + 10, reviewer.get("model") or "", size=SMALL_SIZE, anchor="middle", weight="600"))
        parts.append(_text(cx, head_y + 24, f"({reviewer.get('provider_label') or ''})", size=9.5,
                           anchor="middle", fill=MUTED))
    parts.append(_text(label_w + cols * cell_w + total_w / 2 + 4, head_y + 10, "All reviewers", size=SMALL_SIZE,
                       anchor="middle", weight="600"))
    top = head_y + 34
    totals = {row.get("model"): row for row in contest.get("by_stated_model") or []}
    for i, model in enumerate(stated):
        y = top + i * (cell_h + GAP)
        parts.append(_text(label_w - 10, y + cell_h / 2 + 4, model, anchor="end", weight="600"))
        for j in range(cols):
            x = label_w + j * cell_w
            cell = cells[i][j] if i < len(cells) and j < len(cells[i]) else None
            w = cell_w - GAP
            if not cell or not cell.get("reviewed"):
                parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{cell_h}" rx="3" '
                             f'fill="{WHITE}" stroke="{RULE}" stroke-width="1" stroke-dasharray="3 3"/>')
                parts.append(_text(x + w / 2, y + cell_h / 2 + 4, "not reviewed", size=9.5, anchor="middle", fill=MUTED))
                continue
            rate = float(cell.get("rate") or 0)
            fill, ink = _contest_fill(rate)
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{cell_h}" rx="3" fill="{fill}"/>')
            parts.append(_text(x + w / 2, y + 16, f"{round(rate * 100)}%", size=LABEL_SIZE, anchor="middle",
                               weight="600", fill=ink, mono=True))
            parts.append(_text(x + w / 2, y + 30, f"{cell.get('contested', 0)} of {cell.get('reviewed', 0)}",
                               size=9.5, anchor="middle", fill=ink, mono=True))
        total = totals.get(model) or {}
        tx = label_w + cols * cell_w + 8
        rate_txt = f"{round(float(total['rate']) * 100)}%" if total.get("rate") is not None else "n/a"
        parts.append(_text(tx + total_w / 2 - 4, y + 16, rate_txt, size=LABEL_SIZE, anchor="middle", weight="600", mono=True))
        parts.append(_text(tx + total_w / 2 - 4, y + 30, f"{total.get('contested', 0)} of {total.get('reviewed', 0)}",
                           size=9.5, anchor="middle", fill=MUTED, mono=True))
    height = top + len(stated) * (cell_h + GAP) + 6
    excluded = int(contest.get("same_provider_excluded") or 0)
    if excluded:
        parts.append(_text(label_w, height + 8, f"{excluded} same-provider review{'s' if excluded != 1 else ''} "
                           "left out; a provider never judges its own claims.", size=9.5, fill=MUTED))
        height += 16
    return svg_root(width, height, "".join(parts))


def bad_citations_svg(
    rows: Sequence[Mapping[str, Any]] | None,
    *,
    width: int = 640,
) -> str:
    """Per model: share of independently checked citations that failed.

    Wrong (does not support / contradicts) and dead (broken or nonexistent)
    stack on a 0–100% track. Only checks by a model from another provider
    count; the right-hand label names who checked.
    """
    rows = [r for r in rows or [] if int(r.get("judged") or 0) > 0]
    if not rows:
        return _empty(width, "No citation could be checked by a model from another provider.")
    groups = [g for g in STATUS_GROUPS if g[0] in {"wrong", "dead"}]
    parts: list[str] = []
    lx, ly = 120.0, 14.0
    for _key, label, color, icon, _members in groups:
        parts.append(_icon(icon, lx + 6, ly - 4, color))
        parts.append(_text(lx + 16, ly, label, size=SMALL_SIZE))
        lx += 20 + len(label) * 6.1 + 16
    label_w, bar_h, gap = 120, 18, 22
    note_w = 210
    usable = width - label_w - note_w - 12
    top = ly + 16
    height = top + len(rows) * (bar_h + gap) + 2
    for i, row in enumerate(rows):
        y = top + i * (bar_h + gap)
        judged = int(row.get("judged") or 0)
        parts.append(_text(label_w - 10, y + bar_h - 5, row.get("model") or "", anchor="end", weight="600"))
        parts.append(f'<rect x="{label_w}" y="{y:.1f}" width="{usable:.1f}" height="{bar_h}" fill="{CREAM}"/>')
        x = float(label_w)
        segs = [(groups[0], int(row.get("wrong") or 0)), (groups[1], int(row.get("dead") or 0))]
        segs = [(g, v) for g, v in segs if v]
        for k, (group, value) in enumerate(segs):
            w = usable * value / judged
            last = k == len(segs) - 1
            draw_w = w - (0 if last else GAP)
            parts.append(_bar(x, y, max(draw_w, 1.5), bar_h, group[2], round_end=last))
            if draw_w >= 22:
                parts.append(_text(x + draw_w / 2, y + bar_h - 5, value, size=SMALL_SIZE, anchor="middle",
                                   fill=WHITE if group[0] == "wrong" else "#0b0b0b", mono=True))
            x += w
        bad = int(row.get("bad") or 0)
        rate = row.get("bad_rate")
        note_x = label_w + usable + 10
        parts.append(_text(note_x, y + 8, f"{round(float(rate) * 100) if rate is not None else 0}% failed · {bad} of {judged}",
                           size=SMALL_SIZE, mono=True))
        checkers = ", ".join(row.get("checkers") or []) or "another provider"
        parts.append(_text(note_x, y + 21, f"checked by {checkers}", size=9.5, fill=MUTED))
    parts.append(f'<line x1="{label_w}" y1="{top - 4}" x2="{label_w}" y2="{height - 6}" stroke="{RULE}" stroke-width="1"/>')
    return svg_root(width, height, "".join(parts))
