# MOYO exploration processor

Turns `exploration.md` into scored claims, **SVG** brand figures, and
print-ready PDFs via the **MOYO Report Design System v1**.

**Content** (`report.md` / `report.yaml`) is separate from **presentation**
(`design-system/` templates + CSS). Charts are SVG, not PNG.

Operator guide: [`docs/exploration_processor.md`](../docs/exploration_processor.md)  
Design system: [`design-system/DESIGN.md`](design-system/DESIGN.md)  
Reader glossary (HTML): [`design-system/terminology.html`](design-system/terminology.html)

```bash
# From repo root
pip install -e ".[reports]"   # jinja2 + weasyprint + GCS upload

python reports/build_report.py \
  --exploration projects/what_is_the_recipe_for_coca_cola/public_sources/exploration.md \
  --run-id what_is_the_recipe_for_coca_cola

# No LLM / smoke test
python reports/build_report.py -e path/to/exploration.md --dry-run

# Opposition / personal / competitive / security (same voices as the storefront)
python reports/build_report.py -e path/to/exploration.md --audience opposition

# Keep artifacts on disk only (default is to also push to the reports bucket)
python reports/build_report.py -e path/to/exploration.md --no-upload
```

Finished local runs upload to `gs://senteguard-website-moyo-reports/reports/<storageFolder>/`
with the same object names as Cloud Run jobs (`report.pdf`, `report.json`,
`manifest.json`, …). `storageFolder` is the prompt's primary topic plus a short
suffix from the project slug. Opt out with `--no-upload` or
`MOYO_REPORTS_SKIP_UPLOAD=1`.

## What the AIs know, infer, and cite correctly

Every report answers three questions on top of the exposure findings:

- **Known, found, or inferred?** With knowledge probes on (storefront scans by
  default; `knowledgeProbes: false` on the order or `MOYO_KNOWLEDGE_PROBES=0`
  turns them off), each model gets two extra prompts: a closed-book `recall`
  probe with hosted web search off, and an `infer` probe that asks for
  conclusions plus the facts behind each. `pipeline/knowledge.py` tags every
  finding `recalled` / `retrieved` / `inferred` and builds the cross-model
  consensus profile (`report_data.knowledge`). Cost: two more retrieval calls
  per model (about 1.7× a 3-seed scan).
- **Do the citations hold up?** `pipeline/factcheck.py` opens up to
  `factcheck.max_checks` cited pages (https, public addresses only, redirects
  re-checked) and asks the utility model whether each page supports its claim,
  with a quote that must appear on the page (`report_data.citation_check`).
  Runs in the synthesize stage, so map scans skip it. Statuses match MoyoMap's
  `CitationCheck`.
- **What changed?** With `drift.baseline` (the worker sets it from the order's
  `driftBaselineFolder`), `pipeline/drift.py` compares against an earlier
  `report_data.json`.

The PDF (`report.pdf`, `basis-report.pdf`) adds three sections with numbered
exhibits: **Knowledge Map** (the MoyoMap tree from `tree_layout.json`: a theme
overview plus the top themes, organized by the utility model when the run has
no layout), **What the AIs Know and Infer**, and **Citation Fact-Check**. The
claim inventory tags each finding Known / Found / Inferred and its citation
result. New figures live under `assets/` (`assets/map/` for map exhibits) and
survive `--keep-graphics` rebuilds.

## Per-run package

```text
reports/build/<run-id>/
├── report.md                 # narrative content (LLM / human editable)
├── report.yaml               # structured content for templates
├── report_data.json          # pipeline intermediate
├── claims.jsonl
├── assets/
│   ├── company-logo.svg
│   ├── exposure-radar.svg
│   ├── model-heatmap.svg
│   ├── findings-by-llm.svg
│   ├── evidence-graph.svg
│   └── screenshots/          # optional raster only
└── output/
    ├── report.pdf            # Exposure Snapshot: full (abridged) assessment
    ├── one-page.pdf          # Exposure Snapshot: one-pager (no hyperlinks)
    ├── basis-report.pdf      # Basis Report (comprehensive) — only when built
    ├── alert-email.txt       # short sales/alert email (plain)
    ├── alert-email.html
    └── alert-email.subject.txt
```

Shared presentation (not copied per run): `reports/design-system/`.

## Report types

Two products share one pipeline (`parse → extract → cluster → score →
synthesize → graphics → render`), selected with `--report`:

- **Exposure Snapshot** (`--report snapshot`, default) — `one-page.pdf` +
  `report.pdf` (abridged: top findings/claims) + alert email.
- **Basis Report** (`--report basis`) — `basis-report.pdf`: full findings with
  evidence, complete prioritized exposure inventory, severity + rationale +
  confidence, what was inferred/recovered, multiple corroborating model
  outputs, "exactly how MOYO reached X" derivation, source/evidence graph, full
  exposure chain, and exploitation implications. Remediation is optional
  (off by default; see below).
- `--report both` builds both.

```bash
# Comprehensive Basis Report from an exploration.md
python reports/build_report.py \
  -e projects/<slug>/public_sources/exploration.md --report basis

# Both products, re-rendering only (reuse existing run artifacts + charts)
python reports/build_report.py --run-id <id> \
  -e projects/<slug>/public_sources/exploration.md \
  --report both --from-stage render --keep-graphics

# Opt in to mitigations / remediations (ISVF + follow-up playbook)
python reports/build_report.py -e path/to/exploration.md \
  --report both --include-remediation
```

Mitigations/remediations are **off by default**. Enable with
`--include-remediation` (or `render.include_remediation: true` in
`config.yaml`). When enabled, Basis Report remediation is sourced from the
**Idea Security Verification Framework** control catalog via
`render.isvf_path` (default `IdeaSecurityVerificationFramework`; set `null` to
disable catalog lookup). A **Build Report** tab in the GUI (`moyo-gui`) exposes
the same options.

Rebuild charts only (overwrites `assets/*.svg` from `report_data.json`):

```bash
python reports/build_report.py --run-id <id> --graphics-only
```

Rebuild PDF after editing content (`report.yaml` / `report.md` / `report_data.json`):

```bash
python reports/build_report.py --run-id <id> --from-stage render --keep-content --keep-graphics
```

Rebuild charts only (overwrites `assets/*.svg` from `report_data.json`):

Edit charts by hand under `assets/*.svg`, then rebuild PDF without regenerating them:

```bash
python reports/build_report.py --run-id <id> --from-stage render --keep-graphics
```

(`exposure-radar.svg`, `model-heatmap.svg`, `findings-by-llm.svg`, `evidence-graph.svg`)
