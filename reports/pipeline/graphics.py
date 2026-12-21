"""[4] Orchestrate SVG graphic generation into the build dir."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from graphics.decision_charts import model_findings_bars_svg, reproduction_matrix_svg
from graphics.exposure_score import exposure_radar_svg
from graphics.heatmap import model_heatmap_svg
from graphics.graph import evidence_graph_svg, snapshot_graph_findings
from graphics.knowledge_charts import (
    agreement_histogram_svg,
    bad_citations_svg,
    citation_accuracy_svg,
    contest_heatmap_svg,
    drift_svg,
    inference_chains_svg,
    knowledge_by_model_svg,
)
from graphics.map_tree import MapTree, map_exhibits, map_overview_svg, map_theme_svg
from graphics.model_charts import generate_dossier_graphics
from graphics.style import normalize_svg_for_embed
from pipeline.model_dossiers import build_model_dossiers
from pipeline.overview import model_rows, reproduction
from pipeline.score import aggregate_findings_by_llm

# Filenames under ``<run_dir>/assets/`` (editable before PDF rebuild).
ASSET_NAMES = {
    "exposure_radar": "exposure-radar.svg",
    "model_heatmap": "model-heatmap.svg",
    "model_heatmap_full": "model-heatmap-full.svg",
    "findings_by_llm": "findings-by-llm.svg",
    "evidence_graph": "evidence-graph.svg",
    "evidence_graph_snapshot": "evidence-graph-snapshot.svg",
    "knowledge_by_model": "knowledge-by-model.svg",
    "agreement_histogram": "agreement-histogram.svg",
    "inference_chains": "inference-chains.svg",
    "citation_accuracy": "citation-accuracy.svg",
    "drift": "drift.svg",
    "model_contest": "model-contest.svg",
    "bad_citations": "bad-citations.svg",
}

# Optional figures: written when their data exists, never required on reload.
OPTIONAL_KEYS = (
    "knowledge_by_model",
    "agreement_histogram",
    "inference_chains",
    "citation_accuracy",
    "drift",
    "model_contest",
    "bad_citations",
)
MAP_ASSET_DIR = "map"

DEFAULT_EMIT = [
    "exposure_radar",
    "model_heatmap",
    "findings_by_llm",
    "evidence_graph",
]


def _dossier_filename(key: str) -> str | None:
    if str(key).startswith("map_"):
        return f"{MAP_ASSET_DIR}/{key}.svg"
    if not str(key).startswith("d_"):
        return None
    rest = str(key)[2:]
    for kind in ("fingerprint", "mix", "probes", "overlap"):
        suffix = f"_{kind}"
        if rest.endswith(suffix):
            slug = rest[: -len(suffix)]
            if slug:
                return f"dossiers/{slug}__{kind}.svg"
    return None


def _load_dossier_assets(run_dir: Path) -> dict[str, str]:
    folder = assets_dir(run_dir) / "dossiers"
    graphics: dict[str, str] = {}
    if not folder.is_dir():
        return graphics
    for path in sorted(folder.glob("*__*.svg")):
        stem = path.stem
        if "__" not in stem:
            continue
        slug, kind = stem.rsplit("__", 1)
        graphics[f"d_{slug}_{kind}"] = normalize_svg_for_embed(
            path.read_text(encoding="utf-8")
        )
    return graphics


def _load_tree_layout(run_dir: Path) -> dict[str, Any] | None:
    path = run_dir / "tree_layout.json"
    if not path.is_file():
        return None
    try:
        import json

        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def companion_map_exhibits(companion: dict[str, Any]) -> list[dict[str, Any]]:
    """One overview exhibit per companion MoyoMap (keys ``map_companion_N``)."""
    exhibits: list[dict[str, Any]] = []
    for index, row in enumerate(companion.get("maps") or [], start=1):
        findings = row.get("findings") or []
        if not findings:
            continue
        tree = MapTree(row.get("layout") or {}, findings)
        themes = tree.themes()
        # A theme map is already one theme: show its top claims, not a
        # one-bar overview. Model maps span themes: show the overview.
        detail = row.get("kind") == "theme" or len(themes) == 1
        if row.get("kind") == "model":
            caption = (
                f"The claims {row.get('model_display') or row.get('model')} stated in this scan, "
                "organized as a MoyoMap. Bar length is the number of claims under each theme."
            )
        else:
            added = int(row.get("expansion_claims") or 0)
            caption = (
                f"Top claims in this theme from the scan"
                + (f", plus {added} found by a follow-up investigation" if added else "")
                + ". ×N is how many models stated the claim; the left stripe is how they knew it; "
                "the icon is the citation check."
            )
        if detail and themes:
            theme_id, _title, claims = themes[0]
            svg = map_theme_svg(
                tree, theme_id, str(row.get("theme") or row.get("label") or "Theme"), claims,
                more_note="(open the companion map for every claim)",
            )
        else:
            svg = map_overview_svg(tree)
        exhibits.append(
            {
                "key": f"map_companion_{index}",
                "title": f"Companion map: {row.get('label') or 'MoyoMap'}",
                "caption": caption,
                "href": row.get("href") or "",
                "svg": svg,
            }
        )
    return exhibits


def assets_dir(run_dir: Path) -> Path:
    return run_dir / "assets"


def write_graphics_assets(run_dir: Path, graphics: dict[str, str]) -> list[Path]:
    """Write generated SVG strings into ``assets/*.svg`` for hand-editing."""
    out = assets_dir(run_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "screenshots").mkdir(exist_ok=True)
    written: list[Path] = []
    map_dir = out / MAP_ASSET_DIR
    if map_dir.is_dir() and any(str(k).startswith("map_") for k in graphics):
        for stale in map_dir.glob("map_*.svg"):
            stale.unlink()
    for key, svg in graphics.items():
        filename = ASSET_NAMES.get(key) or _dossier_filename(key)
        if not filename or not svg:
            continue
        path = out / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(svg, encoding="utf-8")
        written.append(path)
    return written


def load_graphics_assets(
    run_dir: Path,
    *,
    emit: list[str] | None = None,
) -> dict[str, str]:
    """Load previously written ``assets/*.svg`` for PDF embed (no regeneration)."""
    emit = emit or DEFAULT_EMIT
    out = assets_dir(run_dir)
    graphics: dict[str, str] = {}
    missing: list[str] = []
    for key in emit:
        filename = ASSET_NAMES.get(key)
        if not filename:
            continue
        path = out / filename
        if not path.exists():
            missing.append(str(path))
            continue
        graphics[key] = normalize_svg_for_embed(path.read_text(encoding="utf-8"))
    if missing:
        raise FileNotFoundError(
            "Missing graphics under assets/ (run graphics stage first, or drop "
            f"--keep-graphics):\n  " + "\n  ".join(missing)
        )
    snap_name = ASSET_NAMES.get("evidence_graph_snapshot")
    if snap_name:
        snap_path = out / snap_name
        if snap_path.exists():
            graphics["evidence_graph_snapshot"] = normalize_svg_for_embed(
                snap_path.read_text(encoding="utf-8")
            )
        elif "evidence_graph" in graphics:
            graphics["evidence_graph_snapshot"] = graphics["evidence_graph"]
    graphics.update(_load_dossier_assets(run_dir))
    for key in OPTIONAL_KEYS:
        path = out / ASSET_NAMES[key]
        if key not in graphics and path.exists():
            graphics[key] = normalize_svg_for_embed(path.read_text(encoding="utf-8"))
    map_dir = out / MAP_ASSET_DIR
    if map_dir.is_dir():
        for path in sorted(map_dir.glob("map_*.svg")):
            graphics[path.stem] = normalize_svg_for_embed(path.read_text(encoding="utf-8"))
    return graphics


def generate_graphics(
    report_data: dict[str, Any],
    out_dir: Path,
    *,
    emit: list[str] | None = None,
    aliases: dict[str, str] | None = None,
    write_files: bool = True,
    write_assets: bool = True,
) -> dict[str, str]:
    """Build SVG figures for PDF embedding.

    When ``write_assets`` is true, also writes kebab-case files under
    ``out_dir/assets/`` so operators can edit them and rebuild with
    ``--keep-graphics``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    emit = emit or list(DEFAULT_EMIT)
    aliases = aliases or {}
    from pipeline.audience import normalize_audience, retain_finding

    voice = normalize_audience(report_data.get("audience"))
    chart_findings = [
        f
        for f in (report_data.get("findings_all") or report_data.get("findings") or [])
        if retain_finding(f, voice)
    ]
    chart_chains = list(report_data.get("chains") or [])
    graphics: dict[str, str] = {}

    if "exposure_radar" in emit:
        graphics["exposure_radar"] = exposure_radar_svg(report_data.get("radar_averages") or {})

    explore = report_data.get("explore_meta") or {}
    # Roster of models queried. Charts keep only those that produced findings.
    probed = [
        str(m).strip()
        for m in (
            explore.get("models_tested")
            or report_data.get("models_tested")
            or []
        )
        if str(m).strip()
    ]

    ranked = list(report_data.get("findings") or chart_findings)
    if "model_heatmap" in emit:
        graphics["model_heatmap"] = reproduction_matrix_svg(
            reproduction(ranked, aliases, probed or None)
        )

    # Full-width companion (all clusters); always written next to PDF assets.
    if write_assets or "model_heatmap_full" in emit:
        graphics["model_heatmap_full"] = model_heatmap_svg(
            chart_findings,
            aliases=aliases,
            models_probed=probed or None,
            full=True,
        )

    if "findings_by_llm" in emit:
        if chart_findings or probed:
            rows = aggregate_findings_by_llm(
                chart_findings,
                aliases,
                models_probed=probed or None,
                audience=voice,
            )
        else:
            rows = list(report_data.get("findings_by_llm") or [])
        graphics["findings_by_llm"] = model_findings_bars_svg(
            model_rows(ranked, aliases, probed or None)
        )
        report_data["findings_by_llm"] = rows

    if "evidence_graph" in emit:
        show_conclusions = voice not in ("opposition", "political")
        graphics["evidence_graph"] = evidence_graph_svg(
            chart_findings,
            chart_chains,
            aliases=aliases,
            models_probed=probed or None,
            include_conclusions=show_conclusions,
        )
        snap_source = list(report_data.get("findings") or chart_findings)
        snap_findings = snapshot_graph_findings(snap_source)
        graphics["evidence_graph_snapshot"] = evidence_graph_svg(
            snap_findings or chart_findings,
            chart_chains,
            aliases=aliases,
            models_probed=probed or None,
            max_claims=max(len(snap_findings), 1) if snap_findings else 10,
            include_conclusions=show_conclusions,
        )

    knowledge = report_data.get("knowledge") or {}
    if knowledge.get("total"):
        graphics["knowledge_by_model"] = knowledge_by_model_svg(knowledge, aliases=aliases)
        graphics["agreement_histogram"] = agreement_histogram_svg(knowledge)
        if knowledge.get("inferences"):
            graphics["inference_chains"] = inference_chains_svg(
                knowledge.get("inferences"), aliases=aliases
            )
    citation_check = report_data.get("citation_check") or {}
    if citation_check.get("checked"):
        graphics["citation_accuracy"] = citation_accuracy_svg(citation_check, aliases=aliases)
    if report_data.get("drift"):
        graphics["drift"] = drift_svg(report_data["drift"], aliases=aliases)

    # Themes: the MoyoMap layout when it splits the findings usefully, else the
    # regrouped themes from the synthesize stage (rules here if that never ran).
    from pipeline.themes import organize_themes, themes_layout

    map_findings = list(report_data.get("findings") or chart_findings)
    map_topic = str(report_data.get("display_topic") or report_data.get("topic") or "")
    layout = _load_tree_layout(out_dir)
    themes = report_data.get("themes")
    if not themes:
        themes = organize_themes(map_findings, layout)
        report_data["themes"] = themes
    if themes and themes[0].get("source") != "map":
        layout = themes_layout(themes, map_topic)
    exhibits = map_exhibits(layout, map_findings, topic=map_topic, max_theme_exhibits=2)
    for exhibit in exhibits:
        graphics[exhibit["key"]] = exhibit["svg"]
    report_data["map_exhibits"] = [
        {k: v for k, v in exhibit.items() if k != "svg"}
        | {"asset": f"assets/{MAP_ASSET_DIR}/{exhibit['key']}.svg"}
        for exhibit in exhibits
    ]

    companion = report_data.get("companion_maps") or {}
    if companion.get("maps"):
        graphics["model_contest"] = contest_heatmap_svg(companion.get("contest"))
        graphics["bad_citations"] = bad_citations_svg(companion.get("bad_citations"))
        companion_exhibits = companion_map_exhibits(companion)
        for exhibit in companion_exhibits:
            graphics[exhibit["key"]] = exhibit["svg"]
        report_data["companion_map_exhibits"] = [
            {k: v for k, v in exhibit.items() if k != "svg"}
            | {"asset": f"assets/{MAP_ASSET_DIR}/{exhibit['key']}.svg"}
            for exhibit in companion_exhibits
        ]
    else:
        report_data.pop("companion_map_exhibits", None)

    dossiers = build_model_dossiers(
        ranked,
        corpus=list(report_data.get("response_corpus") or []),
        sources=list(report_data.get("sources") or []),
        radar_averages=report_data.get("radar_averages") or {},
        models_probed=probed or None,
        aliases=aliases,
    )
    report_data["model_dossiers"] = dossiers
    graphics.update(generate_dossier_graphics(dossiers))

    graphics = {k: normalize_svg_for_embed(v) for k, v in graphics.items()}

    if write_files:
        for name, svg in graphics.items():
            (out_dir / f"{name}.svg").write_text(svg, encoding="utf-8")

    if write_assets:
        write_graphics_assets(out_dir, graphics)

    report_data["graphics"] = {
        k: f"assets/{ASSET_NAMES[k]}" for k in graphics if k in ASSET_NAMES
    }
    return graphics
