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
  `report_data.json`, and `pipeline/longitudinal.py` builds a **Change Report**
  (`change-report.pdf`, `changes.json`): new claims, claims with more support,
  claims disproved or corrected, changes in what the models generate, changes
  in exposure by model and language, and outstanding investigations. Human
  edits come from the live map's history.

The PDF (`report.pdf`, `basis-report.pdf`) is ordered as Executive Summary,
**Knowledge Map** (overview, theme table, and one or two thematic diagrams;
remaining diagrams go to the appendix), **What the AIs Know and Infer**,
**Priority Leads**, **Evidence, Source Quality, and Citation Fact-Check**,
**Model Reliability and Disagreement**, **Verification Plan**, and
**Methodology and Limitations**. The claim inventory tags each finding with
exposure type, retrieval method, Known / Found / Inferred, and its citation
result. New figures live under `assets/` (`assets/map/` for map exhibits) and
survive `--keep-graphics` rebuilds.

After extract, `pipeline/refine.py` drops non-claims, splits compound claims
whose parts rest on different figures, and tags assertion kind, incident
status, exposure type, and retrieval method. Clustering then merges
paraphrases, including a final same-fact pass.

## Dimensions, analysis, and add-on sections

Every finding carries independent dimensions (`pipeline/dimensions.py`),
used across the PDFs and exports:

- **Significance** (High / Medium / Low): how much it matters if true.
- **Evidence** (Supported / Partial / Unsupported / Unchecked): what opened
  sources establish, from the citation check. A human verdict from MoyoMap
  (`checked_by: human`) overrides the automated one. A URL alone is Unchecked.
  An unsupported citation is a bad cite, not proof the claim is false.
- **Agreement** ("2 of 4"): how many models returned it. Not accuracy.
- **Exposure type**: Public information, Aggregated intelligence, Sensitive
  inference, or Potential confidential exposure. A public contract can be
  highly significant without being an information-security exposure.
- **Retrieval method**: closed-book, web-assisted, or model inference.

The synthesize stage then runs two optional LLM calls (`pipeline/analysis.py`,
`analysis.enabled` in config): an analyst synthesis (what the findings mean for
the client; per-lead implications, missing evidence, and verification action;
open questions per theme; add-on content) and an inference reconstruction
(proposed premises, evidence gaps, counterarguments, always labeled apart from
the premises the model stated). Dry runs and keyless builds use deterministic
fallbacks, so every section renders.

Themes (`pipeline/themes.py`): when the MoyoMap layout has one theme, or one
theme holds most findings, findings are regrouped into themes and subthemes
(`prompts/organize_themes.md`, else investigation areas). The Knowledge Map
shows a theme table with counts on the three dimensions, open questions, and a
link to the matching companion map or `render.moyomap_url`.

Live links (`pipeline/live_links.py`): when the companion maps include the full
investigation map, the one-pager, the cover, and every page footer carry its
link and QR code, and claims link to the same claim on the live map. Without
one, `render.moyomap_url` is used if set; otherwise no link or QR is printed.

One definition per number (`pipeline/counts.py`): use these helpers for any
count, percentage, "majority" wording, or claim reference. Before any PDF is
written, `pipeline/consistency.py` recounts the figures shown in the text,
charts, and tables and stops the build if they disagree or if an internal claim
id (`C0001`) is printed instead of the inventory id (`CL001`). Rebuilds with
`--keep-content` or `--keep-graphics` only warn.

Optional sections, chosen per customer (`sections.addons` in config,
`--sections` on the CLI, `addonSections` on an order):

| key | section | length |
| --- | --- | --- |
| `judgments` | Key Analytical Judgments | 1 page |
| `disagreements` | Material Disagreements | ½–1 page |
| `beyond_public` | Exposure Beyond Public Information | 1 page |
| `gaps` | Information Gaps | ½ page |
| `changes` | Changes Since Previous Assessment | 1 page |
| `risk_opportunity` | Risk and Opportunity Assessment | 1 page |

```bash
python reports/build_report.py --run-id <id> --from-stage synthesize --sections judgments,gaps
```

Run from `synthesize` (or earlier) for LLM-written add-on content; a render-only
rebuild uses the fallbacks. `--sections` replaces the configured list; with
neither, a rebuild keeps the sections the last build used.

Structured client exports land in `output/` next to the PDFs
(`pipeline/exports.py`): `findings.csv` (every finding with significance,
evidence, agreement, exposure type, retrieval method, verified-by, theme,
area, and verification action), `verification-tasks.json`
(investigation tasks by area, keyed by claim and MoyoMap node id, for flagging
in MoyoMap), `themes.json`, and `citation-checks.csv`.

Cross-model comparison graphics: rows in `report_data["model_compare_exhibits"]`
(`{key, title, caption, asset}`) are numbered as exhibits and render in the
reserved slot on the Model Reliability and Disagreement page (inline SVG when
`graphics[key]` is set, else the asset file).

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
    ├── one-page.pdf          # Exposure Snapshot: one-pager (live map link + QR)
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
- **Change Report** (`--report changes --baseline <earlier report_data.json>`)
  — `change-report.pdf` + `changes.json` only. With `--baseline`, the other
  choices build it as well.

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
