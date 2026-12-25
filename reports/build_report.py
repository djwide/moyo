#!/usr/bin/env python3
"""Exploration processor CLI: exploration.md → claims → report PDFs."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

REPORTS_ROOT = Path(__file__).resolve().parent
REPO_ROOT = REPORTS_ROOT.parent
if str(REPORTS_ROOT) not in sys.path:
    sys.path.insert(0, str(REPORTS_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline.audience import (
    AUDIENCE_CHOICES,
    resolve_audience,
    resolve_cover_field,
    stock_headlines,
)
from pipeline.parse import (
    attach_explore_meta,
    load_chunks_manifest,
    parse_exploration,
    prompts_from_exploration,
    remember_exploration_path,
    resolve_exploration_path,
    topic_from_exploration,
    write_chunks_manifest,
)
from pipeline.extract import extract_all, load_claims
from pipeline.citations import attach_chunk_citations
from pipeline.cluster import cluster_claims
from pipeline.refine import annotate_findings, refine_claims
from pipeline.score import score_report
from pipeline.synthesize import synthesize
from pipeline.graphics import ASSET_NAMES, generate_graphics, load_graphics_assets
from pipeline.knowledge import build_knowledge_profile
from pipeline.addons import resolve_addons
from pipeline.content import write_content_package
from pipeline.exports import write_client_exports
from pipeline.email_alert import write_alert_email
from pipeline.textclean import find_markdown_residue, markdown_to_html, plain_text
from pipeline.jinja_filters import register_filters


STAGES = ["parse", "extract", "cluster", "score", "synthesize", "graphics", "render"]


def _load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _resolve_run_dir(cfg: dict, run_id: str) -> Path:
    base = Path(cfg.get("output", {}).get("dir") or "reports/build")
    if not base.is_absolute():
        base = REPO_ROOT / base
    return base / run_id


def _format_date(raw: str | None) -> str:
    if raw:
        try:
            d = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            return raw
    else:
        d = datetime.now()
    return d.strftime("%-d %B %Y")


def _design_system_root(cfg: dict) -> Path:
    render_cfg = cfg.get("render") or {}
    rel = render_cfg.get("design_system") or "design-system"
    path = REPORTS_ROOT / rel
    if not path.is_dir():
        raise SystemExit(f"Design system not found: {path}")
    return path


def _resolve_isvf_path(cfg: dict) -> Path | None:
    """Resolve the ISVF repo path (for Basis Report remediation)."""
    render_cfg = cfg.get("render") or {}
    rel = render_cfg.get("isvf_path") or "IdeaSecurityVerificationFramework"
    p = Path(rel)
    if not p.is_absolute():
        p = REPO_ROOT / rel
    return p if p.exists() else None


def _merge_collection_issues(report_data: dict, run_dir: Path) -> list[dict]:
    """Retrieval failures from exploration.md plus extract blanks from this run."""
    issues: list[dict] = []
    seen: set[tuple] = set()

    def _add(item: dict) -> None:
        key = (
            str(item.get("stage") or ""),
            str(item.get("source") or item.get("source_model") or ""),
            str(item.get("chunk_id") or ""),
            str(item.get("query") or ""),
            str(item.get("reason") or ""),
        )
        if key in seen:
            return
        seen.add(key)
        issues.append(item)

    for item in report_data.get("collection_issues") or []:
        if isinstance(item, dict):
            _add(item)
    meta = report_data.get("explore_meta") or {}
    for item in meta.get("collection_issues") or []:
        if isinstance(item, dict):
            _add(item)
    extract_path = run_dir / "extract_issues.json"
    if extract_path.is_file():
        try:
            extra = json.loads(extract_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            extra = []
        if isinstance(extra, list):
            for item in extra:
                if isinstance(item, dict):
                    _add(item)
    return issues


BASELINE_FILE = "baseline_report_data.json"


def load_baseline(cfg: dict, run_dir: Path) -> dict | None:
    """The earlier assessment to compare with. Kept in the run dir for rebuilds."""
    configured = str((cfg.get("drift") or {}).get("baseline") or "")
    path = Path(configured) if configured else run_dir / BASELINE_FILE
    if not path.is_absolute():
        path = run_dir / path
    if not path.is_file():
        return None
    try:
        baseline = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"  warn: baseline unreadable ({exc}); no change report", file=sys.stderr)
        return None
    if not isinstance(baseline, dict) or not (baseline.get("findings") or baseline.get("findings_all")):
        return None
    kept = run_dir / BASELINE_FILE
    if path.resolve() != kept.resolve():
        shutil.copy2(path, kept)
    return baseline


def check_onepage_links(html: str, content: dict) -> None:
    """The one-pager links only to the live investigation and cited sources."""
    from html import unescape

    sheet = content.get("onepage") or {}
    allowed = {str((content.get("live") or {}).get("href") or "")}
    for row in list(sheet.get("priority") or []) + list(sheet.get("queue") or []):
        allowed.add(str((row.get("live") or {}).get("href") or ""))
        allowed.add(str((row.get("source") or {}).get("url") or ""))
    allowed.discard("")
    for href in re.findall(r"<a\b[^>]*?href=\"([^\"]*)\"", html, flags=re.I):
        if unescape(href) not in allowed:
            raise SystemExit(f"one-page template links somewhere unexpected: {unescape(href)}")


def render_pdfs(
    report_data: dict,
    graphics: dict[str, str],
    *,
    run_dir: Path,
    cfg: dict,
    keep_graphics: bool = False,
    keep_content: bool = False,
    report_type: str = "snapshot",
    include_remediation: bool = False,
) -> dict[str, Path]:
    """Render design-system templates → PDFs + alert email under ``output/``.

    ``report_type`` selects which products to build:

    - ``snapshot`` (default) — Exposure Snapshot: ``one-page.pdf`` + ``report.pdf``
      (+ alert email).
    - ``basis`` — Basis Report only: ``basis-report.pdf``.
    - ``both`` — Exposure Snapshot and Basis Report.

    ``include_remediation`` (default off) controls whether mitigations /
    remediations appear (ISVF controls, follow-up playbook, defensive action).

    Content (``report.md`` / ``report.yaml``) and SVG assets are written under
    the run directory; presentation comes from the shared design system.
    The one-pager links only to the live investigation and cited sources. The alert email may include a CTA URL.

    When ``keep_graphics`` is true, existing ``assets/*.svg`` are not overwritten
    (edit charts by hand, then rebuild PDF only).
    """
    try:
        from jinja2 import Environment, FileSystemLoader, select_autoescape
        from markupsafe import Markup
    except ImportError as e:
        raise SystemExit(
            "jinja2 is required for render. Install with: pip install jinja2"
        ) from e
    try:
        from weasyprint import HTML
    except ImportError as e:
        raise SystemExit(
            "weasyprint is required for PDF output. Install with: pip install weasyprint"
        ) from e

    want_snapshot = report_type in ("snapshot", "both")
    want_basis = report_type in ("basis", "both")
    baseline = load_baseline(cfg, run_dir)
    if report_type == "changes" and baseline is None:
        raise SystemExit("--report changes needs --baseline <earlier report_data.json>")

    render_cfg = cfg.get("render") or {}
    ds_root = _design_system_root(cfg)
    report_date = _format_date(
        render_cfg.get("report_date") or report_data.get("generated_at")
    )
    isvf_path = _resolve_isvf_path(cfg) if include_remediation else None
    logo_src = REPORTS_ROOT / (
        render_cfg.get("logo") or "assets/branding/moyo-logo-wordmark.svg"
    )
    partner_logo_src = REPORTS_ROOT / (
        render_cfg.get("partner_logo") or "assets/branding/SenTeGuardLogo.png"
    )
    favicon_src = REPORTS_ROOT / (
        render_cfg.get("favicon") or "assets/branding/favicon-32x32.png"
    )

    headline = render_cfg.get("headline") or report_data.get("headline")
    report_data = {**report_data, "headline": headline}

    content = write_content_package(
        report_data,
        run_dir,
        report_date=report_date,
        logo_src=logo_src if logo_src.exists() else None,
        partner_logo_src=partner_logo_src if partner_logo_src.exists() else None,
        graphics_svgs=graphics,
        aliases=(cfg.get("graphics") or {}).get("model_aliases") or {},
        overwrite_graphics=not keep_graphics,
        keep_content=keep_content,
        isvf_path=isvf_path,
        include_remediation=include_remediation,
        llm_config=(cfg.get("synthesize") or cfg.get("extract") or {}),
        addons=selected_addons(cfg, report_data),
        moyomap_url=str(
            render_cfg.get("moyomap_url") or report_data.get("moyomap_url") or ""
        ),
    )

    from pipeline.consistency import ReportInconsistency, check_report

    try:
        check_report(content, graphics, (cfg.get("graphics") or {}).get("model_aliases") or {})
    except ReportInconsistency as exc:
        # Hand-edited text or charts are the editor's decision; say what differs.
        if not (keep_content or keep_graphics):
            raise
        print(f"  warn: {exc}", file=sys.stderr)

    output_dir = run_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs_extra = write_client_exports(content, output_dir)

    env = Environment(
        loader=FileSystemLoader(
            [
                str(ds_root / "templates"),
                str(ds_root),
            ]
        ),
        autoescape=select_autoescape(["html", "xml"]),
    )
    # Markdown never reaches the page: `md` renders it as HTML formatting,
    # `plain` flattens it to prose.
    env.filters["md"] = lambda value: Markup(markdown_to_html(value))
    env.filters["plain"] = plain_text
    register_filters(env)

    logo_uri = "assets/company-logo.svg"
    if (run_dir / "assets" / "company-logo.png").exists():
        logo_uri = "assets/company-logo.png"
    elif not (run_dir / logo_uri).exists() and logo_src.exists():
        # Non-SVG logo fallback for HTML img tag
        logo_uri = f"assets/screenshots/{logo_src.name}"
        (run_dir / "assets" / "screenshots").mkdir(parents=True, exist_ok=True)
        shutil.copy2(logo_src, run_dir / "assets" / "screenshots" / logo_src.name)

    partner_logo_uri = ""
    partner_dest = run_dir / "assets" / "partner-logo.png"
    if partner_dest.exists():
        partner_logo_uri = "assets/partner-logo.png"
    elif partner_logo_src.exists():
        (run_dir / "assets" / "screenshots").mkdir(parents=True, exist_ok=True)
        shutil.copy2(
            partner_logo_src,
            run_dir / "assets" / "screenshots" / partner_logo_src.name,
        )
        partner_logo_uri = f"assets/screenshots/{partner_logo_src.name}"

    favicon_uri = ""
    if favicon_src.exists():
        fav_dst = run_dir / "assets" / "screenshots" / favicon_src.name
        fav_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(favicon_src, fav_dst)
        favicon_uri = f"assets/screenshots/{favicon_src.name}"

    common = {
        "content": content,
        "graphics": graphics,
        "logo_uri": logo_uri,
        "partner_logo_uri": partner_logo_uri,
        "favicon_uri": favicon_uri,
        "dot_max": int((cfg.get("graphics") or {}).get("dot_max", 5)),
        "show_request_full_report": bool(render_cfg.get("show_request_full_report", True)),
    }

    outputs: dict[str, Path] = dict(outputs_extra)

    def _warn_markdown(name: str, html: str) -> None:
        residue = find_markdown_residue(html)
        if residue:
            print(
                f"  warn: markdown syntax survived into {name}:", file=sys.stderr
            )
            for snippet in residue:
                print(f"    … {snippet}", file=sys.stderr)

    onepage_html = report_html = basis_html = change_html = None
    if baseline is not None:
        from pipeline.consistency import ReportInconsistency
        from pipeline.live_links import build_live
        from pipeline.longitudinal import build_changes, check_changes

        aliases = (cfg.get("graphics") or {}).get("model_aliases") or {}
        moyomap_url = str(render_cfg.get("moyomap_url") or report_data.get("moyomap_url") or "")
        changes = build_changes(
            report_data,
            baseline,
            aliases=aliases,
            live=build_live(report_data.get("companion_maps"), moyomap_url),
        )
        problems = check_changes(changes, report_data.get("drift"))
        if problems:
            raise ReportInconsistency("The change report contradicts itself:\n  - " + "\n  - ".join(problems))
        change_html = env.get_template("change_report.html.j2").render(
            **common, changes=changes, css_href="css/report.css"
        )
        full = build_changes(
            report_data,
            baseline,
            aliases=aliases,
            live=build_live(report_data.get("companion_maps"), moyomap_url),
            shown=100_000,
        )
        changes_path = output_dir / "changes.json"
        changes_path.write_text(json.dumps(full, indent=2, ensure_ascii=False), encoding="utf-8")
        outputs["changes_json"] = changes_path
    if want_snapshot:
        onepage_html = env.get_template("onepage.html.j2").render(
            **common,
            css_href="css/onepage.css",
        )
        check_onepage_links(onepage_html, content)
        report_html = env.get_template("report.html.j2").render(
            **common,
            css_href="css/report.css",
        )
        _warn_markdown("one-page.pdf", onepage_html)
        _warn_markdown("report.pdf", report_html)
        email_paths = write_alert_email(
            content,
            output_dir,
            cta_text=str(
                render_cfg.get("email_cta_text")
                or "Request the full MOYO exposure assessment"
            ),
            cta_url=(render_cfg.get("email_cta_url") or None),
            include_remediation=include_remediation,
        )
        outputs["email_text"] = email_paths["text"]
        outputs["email_html"] = email_paths["html"]

    if want_basis:
        basis_html = env.get_template("basis.html.j2").render(
            **common,
            css_href="css/basis.css",
        )
        _warn_markdown("basis-report.pdf", basis_html)

    with tempfile.TemporaryDirectory(prefix="moyo-report-") as tmp:
        tmp_dir = Path(tmp)
        # Presentation (design-system CSS) + content assets for WeasyPrint
        shutil.copytree(ds_root / "css", tmp_dir / "css")
        fonts_src = ds_root / "fonts"
        if fonts_src.is_dir():
            shutil.copytree(fonts_src, tmp_dir / "fonts")
        if (run_dir / "assets").exists():
            shutil.copytree(run_dir / "assets", tmp_dir / "assets")
        base_url = str(tmp_dir.resolve()) + "/"

        if want_snapshot:
            onepage_pdf = output_dir / "one-page.pdf"
            report_pdf = output_dir / "report.pdf"
            (tmp_dir / "one-page.html").write_text(onepage_html, encoding="utf-8")
            (tmp_dir / "report.html").write_text(report_html, encoding="utf-8")
            HTML(filename=str(tmp_dir / "one-page.html"), base_url=base_url).write_pdf(
                str(onepage_pdf)
            )
            HTML(filename=str(tmp_dir / "report.html"), base_url=base_url).write_pdf(
                str(report_pdf)
            )
            outputs["onepage"] = onepage_pdf
            outputs["report"] = report_pdf
            onepage_html_path = output_dir / "one-page.html"
            report_html_path = output_dir / "report.html"
            onepage_html_path.write_text(onepage_html, encoding="utf-8")
            report_html_path.write_text(report_html, encoding="utf-8")
            outputs["onepage_html"] = onepage_html_path
            outputs["report_html"] = report_html_path

            dossiers = list((content.get("model_dossiers") or []))
            if dossiers:
                models_dir = output_dir / "models"
                models_dir.mkdir(parents=True, exist_ok=True)
                for dossier in dossiers:
                    slug = str(dossier.get("slug") or "model")
                    model_html = env.get_template("model_onepage.html.j2").render(
                        **common,
                        dossier=dossier,
                        css_href="css/report.css",
                    )
                    html_name = f"model-{slug}.html"
                    (tmp_dir / html_name).write_text(model_html, encoding="utf-8")
                    model_pdf = models_dir / f"{slug}.pdf"
                    HTML(
                        filename=str(tmp_dir / html_name),
                        base_url=base_url,
                    ).write_pdf(str(model_pdf))
                    (models_dir / f"{slug}.html").write_text(
                        model_html, encoding="utf-8"
                    )
                    outputs[f"model_{slug}"] = model_pdf
                    print(
                        f"  → Exposure Snapshot (model {dossier.get('model')}): {model_pdf}",
                        file=sys.stderr,
                    )

        if change_html is not None:
            change_pdf = output_dir / "change-report.pdf"
            (tmp_dir / "change-report.html").write_text(change_html, encoding="utf-8")
            HTML(filename=str(tmp_dir / "change-report.html"), base_url=base_url).write_pdf(str(change_pdf))
            (output_dir / "change-report.html").write_text(change_html, encoding="utf-8")
            outputs["changes"] = change_pdf

        if want_basis:
            basis_pdf = output_dir / "basis-report.pdf"
            (tmp_dir / "basis.html").write_text(basis_html, encoding="utf-8")
            HTML(filename=str(tmp_dir / "basis.html"), base_url=base_url).write_pdf(
                str(basis_pdf)
            )
            outputs["basis"] = basis_pdf
            basis_html_path = output_dir / "basis-report.html"
            basis_html_path.write_text(basis_html, encoding="utf-8")
            outputs["basis_html"] = basis_html_path

    # Drop legacy root-level PDF/HTML leftovers from older layout
    for stale in (
        "one-page.html",
        "onepage.html",
        "report.html",
        "onepage.pdf",
        "one-page.pdf",
        "report.pdf",
    ):
        p = run_dir / stale
        if p.exists():
            p.unlink()
    for name in ("exposure_radar", "model_heatmap", "findings_by_llm", "evidence_graph", "evidence_graph_snapshot"):
        p = run_dir / f"{name}.svg"
        if p.exists():
            p.unlink()
    styles_dst = run_dir / "styles"
    if styles_dst.exists():
        shutil.rmtree(styles_dst)

    return outputs


def stage_index(name: str) -> int:
    try:
        return STAGES.index(name)
    except ValueError as e:
        raise SystemExit(f"Unknown stage {name!r}. Choose from: {', '.join(STAGES)}") from e



def _summary_key(claim: dict) -> str:
    return " ".join(str(claim.get("claim") or "").split()).casefold()


def start_early_summaries(claims: list[dict], *, dry_run: bool) -> Any:
    """Summarize extracted claims in the background; ``None`` when there is nothing to do."""
    if dry_run or not claims:
        return None
    from concurrent.futures import ThreadPoolExecutor

    from pipeline.summarize import attach_claim_summaries

    copies = [dict(claim) for claim in claims]
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(attach_claim_summaries, copies)
    pool.shutdown(wait=False)
    return future, copies


def apply_early_summaries(early: Any, claims: list[dict]) -> int:
    """Copy background summaries onto clustered claims by claim text."""
    if early is None:
        return 0
    future, copies = early
    try:
        future.result()
    except Exception as exc:
        print(f"  warn: early claim summaries failed: {exc}", file=sys.stderr)
        return 0
    by_text = {
        _summary_key(row): row["summary"]
        for row in copies
        if str(row.get("summary") or "").strip()
    }
    written = 0
    for claim in claims:
        if str(claim.get("summary") or "").strip():
            continue
        summary = by_text.get(_summary_key(claim))
        if summary:
            claim["summary"] = summary
            written += 1
    return written

def apply_knowledge_and_drift(report_data: dict, cfg: dict, run_dir: Path) -> None:
    """Knowledge profile (known / found / inferred, consensus) and drift."""
    knowledge_cfg = cfg.get("knowledge") or {}
    if knowledge_cfg.get("enabled", True):
        probes = knowledge_cfg.get("probes_enabled")
        profile = build_knowledge_profile(
            report_data,
            web_search_models=list(knowledge_cfg.get("web_search_models") or []),
            probes_enabled=None if probes is None else bool(probes),
            unknown_without_signal=bool(knowledge_cfg.get("unknown_without_signal", False)),
            aliases=(cfg.get("graphics") or {}).get("model_aliases") or {},
        )
        modes = profile.get("modes") or {}
        print(
            "  → knowledge: "
            + ", ".join(f"{k}={v}" for k, v in modes.items())
            + f"; majority={(profile.get('consensus') or {}).get('consensus', 0)}",
            file=sys.stderr,
        )
    baseline_path = (cfg.get("drift") or {}).get("baseline")
    if baseline_path:
        path = Path(str(baseline_path))
        if not path.is_absolute():
            path = run_dir / path
        try:
            baseline = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"  warn: drift baseline unreadable ({exc}); skipping drift", file=sys.stderr)
        else:
            from pipeline.drift import build_drift

            drift = build_drift(report_data, baseline)
            print(
                f"  → drift vs {drift.get('baseline_run_id') or path.name}: "
                f"new={drift['new']} retained={drift['retained']} dropped={drift['dropped']}",
                file=sys.stderr,
            )


def apply_citation_fact_check(report_data: dict, cfg: dict, *, dry_run: bool) -> None:
    """Open cited sources and judge whether they support the claim."""
    fc_cfg = cfg.get("factcheck") or {}
    if not fc_cfg.get("enabled", True):
        return
    if dry_run:
        print("  → citation fact-check skipped (dry run)", file=sys.stderr)
        return
    if report_data.get("citation_check") and not fc_cfg.get("refresh", False):
        print("  → citation fact-check kept from previous build", file=sys.stderr)
        return
    from pipeline.factcheck import apply_fact_check

    try:
        summary = apply_fact_check(report_data, config=fc_cfg)
    except Exception as exc:  # never block the written report on the check
        print(f"  warn: citation fact-check failed: {exc}", file=sys.stderr)
        return
    print(
        f"  → citation fact-check: {summary['checked']} checked, "
        f"{summary['totals'].get('supported', 0)} supported",
        file=sys.stderr,
    )


def apply_companion_map_analysis(report_data: dict, run_dir: Path, graphics_cfg: dict) -> None:
    """Fold ``companion_maps.json`` (written by the worker) into report_data.

    No file means no companion maps: the disagreement page is simply absent.
    """
    from pipeline.companion_maps import apply_companion_maps

    try:
        analysis = apply_companion_maps(
            report_data, run_dir, aliases=graphics_cfg.get("model_aliases") or {}
        )
    except Exception as exc:  # never block the written report on this page
        print(f"  warn: companion maps unreadable ({exc}); skipping", file=sys.stderr)
        report_data.pop("companion_maps", None)
        return
    if analysis:
        print(
            f"  → companion maps: {len(analysis['maps'])} maps, "
            f"{len(analysis['contested'])} disputed claims",
            file=sys.stderr,
        )


def selected_addons(cfg: dict, report_data: dict) -> list[str]:
    """Config / --sections when given; otherwise what the last build used."""
    configured = resolve_addons((cfg.get("sections") or {}).get("addons"))
    return configured or resolve_addons(report_data.get("addons"))


def apply_themes_and_analysis(
    report_data: dict, cfg: dict, run_dir: Path, *, dry_run: bool
) -> None:
    """Dimensions, themes, and the analyst synthesis (both optional LLM calls).

    Runs in the synthesize stage after the citation check, so evidence levels
    reflect the opened sources. Failures never block the written report: the
    content builders fall back to deterministic copy.
    """
    from pipeline.analysis import apply_report_analysis, make_client
    from pipeline.themes import organize_themes

    analysis_cfg = cfg.get("analysis") or {}
    llm_cfg = cfg.get("synthesize") or cfg.get("extract") or {}
    addons = selected_addons(cfg, report_data)
    report_data["addons"] = addons
    enabled = analysis_cfg.get("enabled", True) and not dry_run
    try:
        apply_report_analysis(
            report_data,
            llm_config=llm_cfg,
            addons=addons,
            dry_run=not enabled,
            refresh=bool(analysis_cfg.get("refresh", False)),
        )
    except Exception as exc:
        print(f"  warn: report analysis failed ({exc}); using fallback copy", file=sys.stderr)
    layout = None
    layout_path = run_dir / "tree_layout.json"
    if layout_path.is_file():
        try:
            layout = json.loads(layout_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            layout = None
    try:
        client = make_client(llm_cfg) if enabled else None
        themes = organize_themes(
            list(report_data.get("findings") or []), layout, client=client
        )
        report_data["themes"] = themes
        print(
            f"  → themes: {len(themes)} ({themes[0]['source'] if themes else 'none'})",
            file=sys.stderr,
        )
    except Exception as exc:
        print(f"  warn: theme organization failed ({exc})", file=sys.stderr)
    source = (report_data.get("analysis") or {}).get("source") or "none"
    print(
        f"  → analysis: {source}; add-on sections: {', '.join(addons) or 'none'}",
        file=sys.stderr,
    )


def ensure_tree_layout(run_dir: Path, cfg: dict, *, dry_run: bool) -> None:
    """Organize findings into tree_layout.json for the map exhibits.

    MoyoMap scans already wrote one. Storefront reports build it here with the
    utility LLM; without one, the exhibits fall back to finding categories.
    """
    if (run_dir / "tree_layout.json").is_file():
        return
    map_cfg = cfg.get("map_exhibits") or {}
    if not map_cfg.get("enabled", True) or not map_cfg.get("organize", True) or dry_run:
        return
    try:
        from pipeline.organize import apply_document_graph, utility_organize_client

        client = utility_organize_client()
        if client is None:
            return
        apply_document_graph(run_dir, auto_label=False, client=client)
        if (run_dir / "tree_layout.json").is_file():
            print(f"  → map layout → {run_dir / 'tree_layout.json'}", file=sys.stderr)
    except Exception as exc:
        print(f"  warn: map layout failed ({exc}); exhibits use categories", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="MOYO exploration processor")
    ap.add_argument("-e", "--exploration", type=Path, help="Path to exploration.md")
    ap.add_argument("--run-id", type=str, default=None)
    ap.add_argument("--config", type=Path, default=REPORTS_ROOT / "config.yaml")
    ap.add_argument("--from-stage", default="parse", choices=STAGES)
    ap.add_argument("--stop-after", default="render", choices=STAGES)
    ap.add_argument("--dry-run", action="store_true", help="Heuristic extract; no LLM calls")
    ap.add_argument(
        "--test",
        action="store_true",
        help=(
            "Use fake deterministic LLM clients (no network / API keys). "
            "Implies --dry-run for extract/synthesize; also settable via "
            "MOYO_TEST_MODE=1."
        ),
    )
    ap.add_argument(
        "--report",
        choices=["snapshot", "basis", "both", "changes"],
        default="snapshot",
        help=(
            "Which product to render: 'snapshot' = Exposure Snapshot "
            "(one-page + report), 'basis' = Basis Report (comprehensive), "
            "'both', 'changes' = only the change report (needs --baseline)."
        ),
    )
    ap.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help=(
            "report_data.json of an earlier assessment of the same subject. "
            "Adds change-report.pdf and changes.json, and fills the 'changes' section."
        ),
    )
    ap.add_argument(
        "--include-remediation",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Include mitigations/remediations (ISVF controls, follow-up "
            "playbook, defensive action) in snapshot and basis PDFs. "
            "Default: off (or render.include_remediation in config)."
        ),
    )
    ap.add_argument(
        "--sections",
        type=str,
        default=None,
        help=(
            "Comma list of optional report sections: judgments, disagreements, "
            "beyond_public, gaps, changes, risk_opportunity (or 'all'). Adds to "
            "sections.addons in config. Apply at --from-stage synthesize or "
            "earlier for LLM-written content; render-only rebuilds use fallbacks."
        ),
    )
    ap.add_argument("--chunk-tokens", type=int, default=None)
    ap.add_argument("--extract-workers", type=int, default=None)
    ap.add_argument("--headline", type=str, default=None)
    ap.add_argument(
        "--audience",
        choices=AUDIENCE_CHOICES,
        default=None,
        help=(
            "Report voice: organization, personal, competitive, security, "
            "or opposition. Default: infer from the exploration wrap "
            "(same voices as the storefront), else organization. "
            "Apply at --from-stage score or earlier."
        ),
    )
    ap.add_argument(
        "--display-topic",
        type=str,
        default=None,
        help=(
            "Cover / one-pager subject name (candidate, person, or org). "
            "Default: infer from a storefront wrap, else the exploration topic."
        ),
    )
    ap.add_argument(
        "--organization",
        type=str,
        default=None,
        help="Organization or subject name, shown separately from the research topic.",
    )
    ap.add_argument(
        "--subject-detail",
        type=str,
        default=None,
        help="Optional cover subtitle (city, school, company, race extras).",
    )
    ap.add_argument(
        "--keep-graphics",
        action="store_true",
        help=(
            "Reuse existing assets/*.svg instead of regenerating "
            "(edit charts, then: --from-stage render --keep-graphics)"
        ),
    )
    ap.add_argument(
        "--keep-content",
        action="store_true",
        help=(
            "Reuse existing report.yaml / report.md instead of regenerating "
            "them from report_data.json (edit text, then rebuild PDF)"
        ),
    )
    ap.add_argument(
        "--graphics-only",
        action="store_true",
        help=(
            "Regenerate assets/*.svg from report_data.json and exit "
            "(no PDF/email; same as --from-stage graphics --stop-after graphics)"
        ),
    )
    ap.add_argument(
        "--upload",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Push finished artifacts to gs://<bucket>/reports/<storageFolder>/ "
            "using the same names as Cloud Run jobs (default: on). "
            "Skip with --no-upload or MOYO_REPORTS_SKIP_UPLOAD=1. "
            "Cloud Run jobs skip this (the worker uploads once)."
        ),
    )
    args = ap.parse_args(argv)

    if args.test:
        try:
            from moyo.llm.testing import enable_test_mode
            enable_test_mode()
        except Exception as exc:
            print(f"Warning: could not enable LLM test mode: {exc}", file=sys.stderr)
        args.dry_run = True

    if args.graphics_only:
        if args.keep_graphics:
            raise SystemExit("--graphics-only regenerates charts; drop --keep-graphics")
        args.from_stage = "graphics"
        args.stop_after = "graphics"

    cfg = _load_config(args.config)
    if args.chunk_tokens:
        cfg.setdefault("chunk", {})["target_tokens"] = args.chunk_tokens
        cfg["chunk"]["max_tokens"] = max(args.chunk_tokens, cfg["chunk"].get("max_tokens", 15000))
    if args.extract_workers:
        cfg.setdefault("extract", {})["workers"] = args.extract_workers
    if args.baseline:
        if not args.baseline.is_file():
            raise SystemExit(f"--baseline not found: {args.baseline}")
        cfg.setdefault("drift", {})["baseline"] = str(args.baseline.resolve())
    if args.headline:
        cfg.setdefault("render", {})["headline"] = args.headline
    if args.audience:
        cfg.setdefault("render", {})["audience"] = args.audience
    if args.display_topic:
        cfg.setdefault("render", {})["display_topic"] = args.display_topic
    if args.organization:
        cfg.setdefault("render", {})["organization"] = args.organization
    if args.subject_detail:
        cfg.setdefault("render", {})["subject_detail"] = args.subject_detail
    if args.sections:
        sections_cfg = cfg.setdefault("sections", {})
        sections_cfg["addons"] = resolve_addons(args.sections)
    if args.include_remediation is not None:
        cfg.setdefault("render", {})["include_remediation"] = bool(
            args.include_remediation
        )

    exploration = args.exploration
    if exploration is None and cfg.get("input", {}).get("exploration"):
        exploration = Path(cfg["input"]["exploration"])

    run_id = args.run_id or (cfg.get("output") or {}).get("run_id")
    if not run_id:
        if exploration:
            from moyo.report_storage import infer_local_run_id

            run_id = infer_local_run_id(exploration)
        else:
            raise SystemExit("Provide --run-id (or --exploration to infer it).")

    run_dir = _resolve_run_dir(cfg, run_id)
    run_dir.mkdir(parents=True, exist_ok=True)

    # Recover exploration.md for mid-pipeline rebuilds (topic / cover prompt /
    # explore_meta) even when --exploration was omitted.
    exploration = resolve_exploration_path(
        exploration=exploration,
        run_id=run_id,
        run_dir=run_dir,
        repo_root=REPO_ROOT,
    )
    if exploration is not None:
        remember_exploration_path(run_dir, exploration, repo_root=REPO_ROOT)

    start = stage_index(args.from_stage)
    stop = stage_index(args.stop_after)
    if stop < start:
        raise SystemExit("--stop-after must be at or after --from-stage")

    def want(stage: str) -> bool:
        i = stage_index(stage)
        return start <= i <= stop

    chunk_cfg = cfg.get("chunk") or {}
    extract_cfg = cfg.get("extract") or {}
    # Post-cluster LLM stages (synthesize, Englishize) follow synthesize cfg
    # (Kimi locally; Vertex Flash on Cloud Run). Never the Ollama cluster model.
    synthesize_cfg = cfg.get("synthesize") or extract_cfg
    cluster_cfg = cfg.get("cluster") or {}
    score_cfg = cfg.get("score") or {}
    graphics_cfg = cfg.get("graphics") or {}
    render_cfg = cfg.setdefault("render", {})

    chunks_path = run_dir / "chunks.jsonl"
    claims_path = run_dir / "claims.jsonl"
    report_data_path = run_dir / "report_data.json"

    prior_report: dict = {}
    if report_data_path.exists():
        try:
            prior_report = json.loads(report_data_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            prior_report = {}

    cover_texts: list[str] = []
    if exploration and exploration.exists():
        cover_texts.append(topic_from_exploration(exploration))
        cover_texts.extend(prompts_from_exploration(exploration))
    voice = resolve_audience(
        explicit=args.audience,
        config=render_cfg.get("audience"),
        prior=prior_report.get("audience"),
        texts=cover_texts,
    )
    render_cfg["audience"] = voice
    display_topic = resolve_cover_field(
        key="display_topic",
        explicit=args.display_topic,
        config=render_cfg.get("display_topic"),
        prior=prior_report.get("display_topic"),
        texts=cover_texts,
    )
    if display_topic:
        render_cfg["display_topic"] = display_topic
    organization = (
        (args.organization or "").strip()
        or str(render_cfg.get("organization") or "").strip()
        or str(prior_report.get("organization") or "").strip()
    )
    if organization:
        render_cfg["organization"] = organization
    subject_detail = resolve_cover_field(
        key="subject_detail",
        explicit=args.subject_detail,
        config=render_cfg.get("subject_detail"),
        prior=prior_report.get("subject_detail"),
        texts=cover_texts,
    )
    if subject_detail:
        render_cfg["subject_detail"] = subject_detail
    print(f"  report voice: {voice}", file=sys.stderr)

    chunks = []
    claims = []
    clusters = []
    report_data: dict = {}
    graphics: dict = {}

    if want("parse"):
        if not exploration or not exploration.exists():
            raise SystemExit(f"exploration.md not found: {exploration}")
        print(f"[1] parse {exploration}", file=sys.stderr)
        chunks = parse_exploration(
            exploration,
            max_tokens=int(chunk_cfg.get("max_tokens", 15000)),
            include_failed=bool(chunk_cfg.get("include_failed", False)),
        )
        write_chunks_manifest(chunks, chunks_path)
        print(f"  → {len(chunks)} chunks → {chunks_path}", file=sys.stderr)
    elif start > stage_index("parse") and chunks_path.exists():
        pass

    if want("extract"):
        if not chunks:
            if not exploration or not exploration.exists():
                raise SystemExit("extract needs --exploration (or prior parse)")
            chunks = parse_exploration(
                exploration,
                max_tokens=int(chunk_cfg.get("max_tokens", 15000)),
                include_failed=bool(chunk_cfg.get("include_failed", False)),
            )
        print(f"[2] extract ({'dry-run' if args.dry_run else extract_cfg.get('model')})", file=sys.stderr)
        prompt = REPORTS_ROOT / (extract_cfg.get("prompt") or "prompts/extract_claims.md")
        moyomap_cfg = cfg.get("moyomap") or {}
        claims = extract_all(
            chunks,
            out_path=claims_path,
            prompt_path=prompt,
            config=extract_cfg,
            dry_run=args.dry_run,
            chunk_config=chunk_cfg,
            attach_citations=not bool(moyomap_cfg.get("cluster_against_map")),
        )
        print(f"  → {len(claims)} claims → {claims_path}", file=sys.stderr)
    elif start > stage_index("extract") and (
        want("cluster") or want("score")
    ):
        if not claims_path.exists():
            raise SystemExit(f"Missing {claims_path}; run extract first")
        claims = load_claims(claims_path)

    if claims and (want("cluster") or want("score")) and not all(
        c.get("exposure_type") for c in claims
    ):
        claims, refine_stats = refine_claims(claims)
        with claims_path.open("w", encoding="utf-8") as f:
            for c in claims:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        print(
            f"  → refine: kept {refine_stats['kept']}, "
            f"dropped {refine_stats['dropped_non_claims']} non-claims, "
            f"split {refine_stats['split_compounds']} compounds",
            file=sys.stderr,
        )

    # Real-world citations live in exploration.md → chunks.jsonl → claims.jsonl.
    # Refresh them onto the claims whenever the chunk manifest is available, so
    # reports cite sources even when extraction ran before this stage.
    if claims and (want("cluster") or want("score")):
        if not chunks and chunks_path.exists():
            chunks = load_chunks_manifest(chunks_path)
        if chunks:
            attach_chunk_citations(claims, chunks, overwrite=True)
            cited = sum(1 for c in claims if c.get("citations"))
            with claims_path.open("w", encoding="utf-8") as f:
                for c in claims:
                    f.write(json.dumps(c, ensure_ascii=False) + "\n")
            print(
                f"  → citations on {cited}/{len(claims)} claims → {claims_path}",
                file=sys.stderr,
            )

    map_collapse = None
    moyomap_cfg = cfg.get("moyomap") or {}
    early_summaries = None
    if want("cluster"):
        # Summaries are one utility call per batch and do not need the cluster
        # result, so they run while clustering instead of after it.
        early_summaries = start_early_summaries(claims, dry_run=bool(args.dry_run))
        print("[3] cluster", file=sys.stderr)
        before_n = len(claims)
        prompt_rel = cluster_cfg.get("prompt") or "prompts/cluster_claims.md"
        if moyomap_cfg.get("cluster_against_map"):
            from pipeline.map_cluster import cluster_against_map

            claims, clusters, map_collapse = cluster_against_map(
                claims,
                list(moyomap_cfg.get("prior_claims") or []),
                corroboration_min_sources=int(cluster_cfg.get("corroboration_min_sources", 2)),
                llm_config=cluster_cfg,
                prompt_path=REPORTS_ROOT / prompt_rel,
                dry_run=bool(args.dry_run),
            )
        else:
            claims, clusters = cluster_claims(
                claims,
                corroboration_min_sources=int(cluster_cfg.get("corroboration_min_sources", 2)),
                collapse=bool(cluster_cfg.get("collapse", True)),
                llm_config=cluster_cfg,
                prompt_path=REPORTS_ROOT / prompt_rel,
                dry_run=bool(args.dry_run),
            )
        with claims_path.open("w", encoding="utf-8") as f:
            for c in claims:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        print(
            f"  → {len(clusters)} clusters; "
            f"collapsed {before_n} → {len(claims)} claims",
            file=sys.stderr,
        )
    elif start > stage_index("cluster"):
        from collections import defaultdict

        groups: dict[str, list] = defaultdict(list)
        for c in claims:
            groups[c.get("cluster_id") or c["claim_id"]].append(c)
        clusters = [
            {
                "cluster_id": cid,
                "claim_ids": [x["claim_id"] for x in members],
                "models": sorted({x["source_model"] for x in members}),
                "representative_id": members[0]["claim_id"],
                "size": len(members),
            }
            for cid, members in groups.items()
        ]

    if claims and (want("cluster") or want("score")):
        from pipeline.summarize import attach_claim_summaries

        written = apply_early_summaries(early_summaries, claims)
        written += attach_claim_summaries(claims, dry_run=bool(args.dry_run))
        summarized = sum(1 for claim in claims if str(claim.get("summary") or "").strip())
        if written:
            with claims_path.open("w", encoding="utf-8") as f:
                for claim in claims:
                    f.write(json.dumps(claim, ensure_ascii=False) + "\n")
            print(
                f"  → summaries on {summarized}/{len(claims)} claims → {claims_path}",
                file=sys.stderr,
            )

    if want("score"):
        print("[3] score → report_data.json", file=sys.stderr)
        if exploration and exploration.exists():
            topic = topic_from_exploration(exploration)
            prompts = prompts_from_exploration(exploration)
        else:
            topic = run_id.replace("_", " ")
            prompts = [topic] if topic and topic != run_id else []
        audience = str(render_cfg.get("audience") or "").strip()
        report_data = score_report(
            claims,
            clusters,
            run_id=run_id,
            topic=topic,
            config=score_cfg,
            graphics_cfg=graphics_cfg,
            audience=audience,
        )
        if prompts:
            report_data["prompts"] = prompts
            report_data["topic"] = prompts[0]
        if prior_report.get("display_topic") and not (render_cfg.get("display_topic") or "").strip():
            report_data["topic"] = prior_report.get("topic") or report_data.get("topic")
            report_data["display_topic"] = prior_report["display_topic"]
            if prior_report.get("prompts"):
                report_data["prompts"] = prior_report["prompts"]
        display_topic = (render_cfg.get("display_topic") or "").strip()
        if display_topic:
            report_data["display_topic"] = display_topic
        organization = (render_cfg.get("organization") or "").strip()
        if organization:
            report_data["organization"] = organization
        elif prior_report.get("organization") and not (report_data.get("organization") or "").strip():
            report_data["organization"] = prior_report["organization"]
        subject_detail = (render_cfg.get("subject_detail") or "").strip()
        if subject_detail:
            report_data["subject_detail"] = subject_detail
        if audience:
            report_data["audience"] = audience
        if render_cfg.get("headline"):
            report_data["headline"] = render_cfg["headline"]
        else:
            prior_headline = str(prior_report.get("headline") or "").strip()
            same_voice = (
                str(prior_report.get("audience") or "").strip().lower()
                == str(audience or "").strip().lower()
            )
            if prior_headline and same_voice and prior_headline not in stock_headlines():
                report_data["headline"] = prior_headline
        attach_explore_meta(
            report_data,
            exploration,
            aliases=graphics_cfg.get("model_aliases") or {},
        )
        report_data["collection_issues"] = _merge_collection_issues(
            report_data, run_dir
        )
        if map_collapse:
            report_data["map_collapse"] = map_collapse
        apply_knowledge_and_drift(report_data, cfg, run_dir)
        annotate_findings(list(report_data.get("findings_all") or []))
        annotate_findings(list(report_data.get("findings") or []))
        from pipeline.refine import figure_conflicts

        report_data["figure_conflicts"] = figure_conflicts(
            list(report_data.get("findings") or [])
        )
        report_data_path.write_text(json.dumps(report_data, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  → {report_data_path}", file=sys.stderr)
    elif start > stage_index("score"):
        report_data = json.loads(report_data_path.read_text(encoding="utf-8"))
        attach_explore_meta(
            report_data,
            exploration,
            aliases=graphics_cfg.get("model_aliases") or {},
        )
        display_topic = (render_cfg.get("display_topic") or "").strip()
        if display_topic and not (report_data.get("display_topic") or "").strip():
            report_data["display_topic"] = display_topic
        organization = (render_cfg.get("organization") or "").strip()
        if organization and not (report_data.get("organization") or "").strip():
            report_data["organization"] = organization
        subject_detail = (render_cfg.get("subject_detail") or "").strip()
        if subject_detail and not (report_data.get("subject_detail") or "").strip():
            report_data["subject_detail"] = subject_detail
        if render_cfg.get("audience") and not report_data.get("audience"):
            report_data["audience"] = str(render_cfg.get("audience"))
        if not report_data.get("knowledge"):
            apply_knowledge_and_drift(report_data, cfg, run_dir)

    if want("synthesize"):
        print("[3] synthesize", file=sys.stderr)
        if not report_data:
            report_data = json.loads(report_data_path.read_text(encoding="utf-8"))
        attach_explore_meta(
            report_data,
            exploration,
            aliases=graphics_cfg.get("model_aliases") or {},
        )
        report_data["collection_issues"] = _merge_collection_issues(
            report_data, run_dir
        )
        if exploration and exploration.exists():
            prompts = prompts_from_exploration(exploration)
            if prompts:
                report_data["prompts"] = prompts
                report_data["topic"] = prompts[0]
        display_topic = (render_cfg.get("display_topic") or "").strip()
        if display_topic:
            report_data["display_topic"] = display_topic
        organization = (render_cfg.get("organization") or "").strip()
        if organization:
            report_data["organization"] = organization
        subject_detail = (render_cfg.get("subject_detail") or "").strip()
        if subject_detail:
            report_data["subject_detail"] = subject_detail
        if render_cfg.get("audience"):
            report_data["audience"] = str(render_cfg.get("audience"))
        apply_citation_fact_check(report_data, cfg, dry_run=bool(args.dry_run))
        apply_companion_map_analysis(report_data, run_dir, graphics_cfg)
        apply_themes_and_analysis(report_data, cfg, run_dir, dry_run=bool(args.dry_run))
        report_data = synthesize(
            report_data,
            prompts_dir=REPORTS_ROOT / "prompts",
            config=render_cfg,
            llm_config=synthesize_cfg,
            dry_run=args.dry_run,
        )
        report_data_path.write_text(json.dumps(report_data, indent=2, ensure_ascii=False), encoding="utf-8")

    # The baseline can arrive after scoring; its change section must match it.
    if want("graphics") or want("render"):
        baseline = load_baseline(cfg, run_dir)
        if baseline is not None:
            from pipeline.drift import build_drift

            build_drift(report_data, baseline)

    emit = list(graphics_cfg.get("emit") or [])

    if want("graphics"):
        print("[4] graphics (SVG)", file=sys.stderr)
        if not report_data:
            report_data = json.loads(report_data_path.read_text(encoding="utf-8"))
        attach_explore_meta(
            report_data,
            exploration,
            aliases=graphics_cfg.get("model_aliases") or {},
        )
        if not args.keep_graphics:
            ensure_tree_layout(run_dir, cfg, dry_run=bool(args.dry_run))
        if args.keep_graphics:
            graphics = load_graphics_assets(run_dir, emit=emit or None)
            print(f"  → kept {len(graphics)} SVG figures from assets/", file=sys.stderr)
        else:
            graphics = generate_graphics(
                report_data,
                run_dir,
                emit=emit,
                aliases=graphics_cfg.get("model_aliases") or {},
                write_files=False,
                write_assets=True,
            )
            report_data_path.write_text(
                json.dumps(report_data, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            print(f"  → {len(graphics)} SVG figures → {run_dir / 'assets'}/", file=sys.stderr)
            for key in graphics:
                name = ASSET_NAMES.get(key)
                if name:
                    print(f"  → {run_dir / 'assets' / name}", file=sys.stderr)

    if want("render"):
        print("[5] render PDF", file=sys.stderr)
        if not report_data:
            report_data = json.loads(report_data_path.read_text(encoding="utf-8"))
        attach_explore_meta(
            report_data,
            exploration,
            aliases=graphics_cfg.get("model_aliases") or {},
        )
        report_data["collection_issues"] = _merge_collection_issues(
            report_data, run_dir
        )
        if exploration and exploration.exists():
            prompts = prompts_from_exploration(exploration)
            if prompts and (
                not report_data.get("prompts")
                or report_data.get("topic") in {None, "", run_id}
            ):
                report_data["prompts"] = prompts
                report_data["topic"] = prompts[0]
        if args.keep_graphics:
            graphics = load_graphics_assets(run_dir, emit=emit or None)
            print(f"  → using assets/*.svg (not regenerating)", file=sys.stderr)
        elif not graphics:
            graphics = generate_graphics(
                report_data,
                run_dir,
                emit=emit,
                aliases=graphics_cfg.get("model_aliases") or {},
                write_files=False,
                write_assets=True,
            )
        outputs = render_pdfs(
            report_data,
            graphics,
            run_dir=run_dir,
            cfg=cfg,
            keep_graphics=args.keep_graphics,
            keep_content=args.keep_content,
            report_type=args.report,
            include_remediation=bool(
                (cfg.get("render") or {}).get("include_remediation", False)
            ),
        )
        label = {
            "onepage": "Exposure Snapshot (one-page)",
            "report": "Exposure Snapshot (report)",
            "basis": "Basis Report",
            "changes": "Change Report",
            "email_text": "alert email (text)",
            "email_html": "alert email (html)",
        }
        for key in ("onepage", "report", "basis", "changes", "email_text", "email_html"):
            if key in outputs:
                print(f"  → {label[key]}: {outputs[key]}", file=sys.stderr)

    print(f"Done → {run_dir}", file=sys.stderr)

    from moyo.report_storage import publish_local_report, should_upload_local_report

    if should_upload_local_report(
        upload=bool(args.upload),
        test_mode=bool(args.test),
        rendered=want("render"),
        graphics_only=bool(args.graphics_only),
    ):
        print("[6] upload GCS", file=sys.stderr)
        try:
            published = publish_local_report(
                run_dir=run_dir,
                run_id=run_id,
                product=args.report,
                exploration=exploration,
                prompts=list((report_data or {}).get("prompts") or []),
            )
        except Exception as exc:
            print(f"  → GCS upload failed: {exc}", file=sys.stderr)
            raise SystemExit(
                "Local report files were written, but upload to the reports "
                "bucket failed. Fix gcloud ADC (`gcloud auth application-default "
                "login`) or pass --no-upload / MOYO_REPORTS_SKIP_UPLOAD=1."
            ) from exc
        print(f"  → {published.gcs_prefix}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
