# moyo GUI

A PyQt5 desktop interface for the moyo barrier-probing pipeline. The GUI lives
inside the main package at `moyo/gui/app.py` and is launched via the `moyo-gui`
console script.

## Installation

```bash
pip install -e ".[gui,embeddings,ingest]"
```

This installs `PyQt5`, `matplotlib`, `scikit-learn`, and the local
embeddings/ingest stack (torch, FAISS, document parsers). Optional extras:

```bash
pip install umap-learn          # enables UMAP in the Visualize Indices tab
pip install scipy               # enables KDE density contours
```

## Running

Pick one of:

```bash
moyo-gui                          # console script (preferred)
python -m moyo.gui.app            # module entry point
./scripts/launch-moyo-gui.sh      # used by the Windows Desktop shortcut
```

### Desktop logo / shortcut (Windows → WSL)

The window and taskbar icon is `moyo/gui/assets/MoyoDesktopLogo.png`. The in-window wordmark is `moyo/gui/assets/moyo-logo.png`, the same mark as moyomap.com.

On your **Windows Desktop**:

| Item | What it does |
| ---- | ------------ |
| **moyo** (`.lnk`) | Double-click to open the GUI (silent; uses WSLg) |
| **Launch moyo GUI.bat** | Same launch, with a console — useful if something fails |

Both call `wsl.exe -d Ubuntu -- bash scripts/launch-moyo-gui.sh`, which starts
the PyQt app inside WSL. Launchers and the `.ico` also live under
`%LOCALAPPDATA%\moyo\`.

To recreate the Desktop shortcut from WSL:

```bash
/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe \
  -NoProfile -ExecutionPolicy Bypass -File scripts/create-moyo-desktop-shortcut.ps1
```

If the window does not appear, check `/tmp/moyo-gui-launch.log` in WSL (or
`%LOCALAPPDATA%\moyo\launch.log` on Windows) and confirm WSLg is working
(`echo $DISPLAY` in a WSL terminal should show `:0`).

## Tabs

The main window has a **Project** bar: pick an existing engagement, **New…**
(creates `projects/<slug>/`), or **Open folder…**. Phrases, FAISS indexes, and
public sources all live inside that project directory. Tabs search the current
project for `phrases/corpus.jsonl`, `*.faiss`, `sources.json`, and
`exploration.md`, and corpus / FAISS builds default to that folder.

| Tab                       | Backed by                                              |
| ------------------------- | ------------------------------------------------------ |
| Private Data Input        | `moyo.privateside.phrases` (per-project phrase store)  |
| Create Private Index      | `shared_utils.embeddings` + `shared_utils.faiss_index` |
| Gather Public Sources     | `moyo.publicside.gatherpublicsources.PublicSourcesCrawler` |
| Build Public Corpus       | `moyo.publicside.barrierprobe.PublicIndexBuilder`      |
| Build Report              | `reports/build_report.py`                              |
| Barrier Probe             | `moyo.publicside.barrierprobe.BarrierAnalyzer`         |
| LLM Fuzzer                | `moyo.publicside.barrierprobe.LLMFuzzer`               |
| Visualize Indices         | matplotlib + sklearn (+ optional UMAP / scipy)         |

Each project looks like:

```
projects/<slug>/
  phrases/                 pending.jsonl, corpus.jsonl, corpus.txt
  indexes/private/         private FAISS
  indexes/public/          public FAISS
  public_sources/          crawl / explore outputs
  compare/                 last Kimi naive-compare result
```

### Private Data Input

Chunk and prepare text from direct input, a single file, or a folder. Kimi
extracts sensitive phrases into **this project's** `phrases/` store. Approve
them here; **Create Private Index** embeds those approved phrases into the
project's private FAISS index.

**Naive corpus compare (Kimi)** — same pane as on Build Report. Sends
approved phrases plus `extracted.json` (else `exploration.md` /
`sources.json`) to Moonshot Kimi and shows how the two differ: three
buckets (private-only / already public / public-only), a phrase table, and
a bar of private-only phrases by label. Requires `MOONSHOT_API_KEY`. Result
is saved to `projects/<slug>/compare/last.json`. This is a qualitative
judgment, not Barrier Probe cosine distance.

### Create Private Index

Embed prepared chunks and write a FAISS index (`flat`, `ivf`, or `hnsw`) under
the current project's `indexes/private/` (or `indexes/public/` if you switch
the destination).

Choose an **embedding model** from the shared catalog (default **BGE-base**,
plus MiniLM, MPNet, E5, multilingual, OpenAI) and a **device** (`Auto` /
`CUDA` / `CPU`). See [`docs/embeddings.md`](embeddings.md) for tier
recommendations. **Public and private indexes must use the same model.**

### Gather Public Sources

Two modes:

1. **Crawl** — topic or token list → `sources.json` for the public corpus builder.
   Parameters: max per source, max total, request delay, source-type filters,
   output directory. Adapters call public APIs (PatentsView/Google Patents,
   GDELT, GitHub, arXiv/OpenAlex, NVD/GHSA); see [`docs/crawler.md`](crawler.md).

2. **Naive prompt (AI explore)** — one or more plain-language prompts (one per line) → multi-LLM fan-out per prompt
   report. Pick fuzz mode **basic** or **multilingual** (extra languages when
   multilingual). Choose **Compute location**:

   - **Local** — runs in this GUI process. Writes `exploration.md` under
     the current project's `public_sources/<slug>/`. Uses local Ollama for
     rewording and `config/retrieval_llms.json` for fan-out.
   - **Cloud** — writes a Firestore order and executes the Cloud Run job
     `moyo-report-worker-no-vpc` (explore → extract → cluster → PDFs). Rewording,
     translation, clustering, and summaries use OpenRouter Llama 3.1 8B
     Instruct (`OPENROUTER_API_KEY`), not local Ollama. Artifacts land in
     `gs://senteguard-website-moyo-reports/reports/<storageFolder>/`.
     Requires `gcloud` auth. Optional: wait and stream execution logs.

   Preflight LLM status streams into the log at scan start for local runs.

### Build Public Corpus

Defaults to the current project's `public_sources/` folder — the same
directory **Gather Public Sources** writes to. Loads both artifacts gather
produces:

- `sources.json` — topic / token crawl
- `exploration.md` — naive-prompt explore

Click **Extract relevant text (Kimi)** to pull relevant passages from
`sources.json` / `exploration.md`. A determinate progress bar counts Kimi
windows toward completion. Optional **direction** is appended after each
source (`direction: …`). The extracted corpus is written to
`public_sources/extracted.json`; the GUI shows that path and tells you when
the write finishes.

CLI: `moyo-gather extract --project <slug>` (same progress bar on stderr).

**Build Index** and **Naive corpus compare** both read `extracted.json`, not
the raw gather dump. Extract first.

Then builds a FAISS index. Exposes the full `IndexConfig`: embedding model +
device, chunk size/overlap, min/max chunk length, source-type / relevance /
confidence filters, deduplication and normalization toggles, and index type.
**Private and public indexes must use the same embedding model.** Model tiers
are documented in [`docs/embeddings.md`](embeddings.md). The default is
`bge-base`.

### Build Report

Renders MOYO report products from an `exploration.md` via
`reports/build_report.py`. Choose Exposure Snapshot, Basis Report, or both.
**Report voice** is the same as the storefront scan: organization, personal,
competitive, security, or opposition. **Auto** infers the voice from a
storefront-style wrap in `exploration.md` (for example an opposition wrap
starting with “Compile opposition research…”). Pick **Security** explicitly —
it shares a wrap with competitive. Rebuild from **score** (or earlier) after
changing the voice. Optional **Cover topic** is the name on the one-pager
(candidate, person, or org); otherwise it is inferred from the wrap.
Local builds also upload finished artifacts to
`gs://senteguard-website-moyo-reports/reports/<storageFolder>/` by default
(same object names as Cloud Run). Uncheck **Upload artifacts to GCS** or pass
`--no-upload` to skip. **Compute location** can be local (this machine) or
**Cloud** (same Cloud Run worker as explore: re-runs the prompt, does not
upload `exploration.md`).
**From stage** resumes the pipeline at a chosen step (earlier stages are
skipped if their artifacts already exist). The local GUI and the website admin
QC panel use the same list. Locally you pick an `exploration.md` on disk;
admin QC uses the order's Storage artifacts and the existing Cloud Run worker.

The same **Naive corpus compare (Kimi)** pane as Private Data Input lives
here so you can run it against the exploration.md selected for the report.

| Stage | What it does |
| ----- | ------------ |
| `parse` | Split `exploration.md` into language/query/model chunks |
| `extract` | Pull claim objects from each chunk (LLM or dry-run) |
| `cluster` | Dedupe paraphrases and group related claims |
| `score` | Score sensitivity/specificity and build exposure chains |
| `synthesize` | Draft report narrative (headline, findings, summary) |
| `graphics` | Generate SVG charts (radar, heatmap, bars, graph) |
| `render` | Fill templates and write the PDF products |

### Barrier Probe

Compares a public and a private index. For each private chunk it finds the
nearest public neighbour and assigns a risk level by cosine distance
(`≤0.1` high, `≤0.3` medium, otherwise low). A second layer reports
**Semantic Separation** (JS over cluster occupancy), **Pairwise Exposure**,
and **Concentrated Matches** (close pairs with a large top-1/top-2 margin
or low top-k entropy). High Semantic Separation is not barrier integrity.
Results land in a sortable, colour-coded table, with one-click export to
JSON or HTML. The probe must be configured with matching chunk granularity
and the same embedding model on both sides.

### LLM Fuzzer

Iteratively rewrites input phrases toward a target concept and probes how
close they land to corpus content. White-box operators: **paraphrase** and
**translate** (into Spanish, Chinese, French, and Japanese by default).
``typo`` and ``shuffle`` remain available a la carte. Supports:

- `local` — embedding-only synonym shuffler (no API key, no server)
- `ollama` — a **real local LLM** served by [Ollama](https://ollama.com);
  defaults to `qwen2.5:7b`; set **Base URL** if not on
  `http://localhost:11434`. No API key required. See "Local LLM setup" below
  and [`configuration_and_monitoring_summary.md`](configuration_and_monitoring_summary.md)
  for WSL auto-start tips.
- `openai` — defaults to `gpt-4o`; reads `OPENAI_API_KEY`
- `anthropic` — defaults to `claude-sonnet-4-6`; reads `ANTHROPIC_API_KEY`
- `custom` — any OpenAI-compatible endpoint (base URL + key)

A **Test LLM Connection** button verifies the provider before a full run.
Parameters: max rounds, live nodes (keep-k), calls per strategy, target
similarity, search-K, similarity threshold, temperature, strategies
(paraphrase / translate; typo and shuffle a la carte), and translate languages.

#### Local LLM setup (Ollama)

The `ollama` provider runs a genuine instruction-tuned LLM entirely on your
machine, offloading to an NVIDIA GPU via CUDA when available.

```bash
# 1. Install Ollama (Linux / WSL2):
curl -fsSL https://ollama.com/install.sh | sh

# 2. Start the server — either from a terminal:
ollama serve
# or click **Start Ollama Serve** in the GUI (LLM Fuzzer tab, or Gather
# Public Sources). That runs `ollama serve` in WSL in the background if
# nothing is already listening on http://localhost:11434.

# 3. Pull a model that fits your GPU. For an 8 GB card, a 7–8B model at the
#    default Q4 quantisation is the sweet spot (~4.7 GB VRAM):
ollama pull qwen2.5:7b        # general default
#   alternatives: qwen2.5:7b, mistral:7b, gemma2:9b (tighter fit)
#   smaller / faster: llama3.2:3b, phi3:mini

# 4. Verify from moyo:
moyo-probe test-llm --llm-provider ollama --model qwen2.5:7b
```

In the GUI, pick **Provider = ollama**, leave **Base URL** at the default,
click **Start Ollama Serve** if needed, then **Test LLM Connection**. On the
CLI, pass `--llm-provider ollama --model qwen2.5:7b` (and `--base-url` if
remote).

VRAM guidance for an 8 GB GPU:

| Model            | Quant | ~VRAM | Notes                              |
| ---------------- | ----- | ----- | ---------------------------------- |
| `llama3.2:3b`    | Q4    | ~3 GB | fastest, lightest                  |
| `phi3:mini`      | Q4    | ~3 GB | strong for its size                |
| `mistral:7b`     | Q4    | ~4.4 GB | solid all-rounder                |
| `qwen2.5:7b`    | Q4    | ~4.7 GB | recommended default              |
| `qwen2.5:7b`     | Q4    | ~4.7 GB | good at instruction-following    |
| `gemma2:9b`      | Q4    | ~6.5 GB | tight fit; close other GPU apps  |

If a model is larger than free VRAM, Ollama still runs it by splitting layers
to CPU/RAM — slower but functional (you have 32 GB system RAM to spare).

### Visualize Indices

Loads a private + public FAISS index pair once, then lets you switch between
plot types without reloading.

**Dimensionality reduction** (used by Scatter and Density Contours):

- **MDS** — preserves pairwise distances. Best for showing relative
  semantic proximity. Slow on large corpora (>1k chunks).
- **PCA** — fast linear projection. Good for a first look at how spread
  out the embeddings are.
- **t-SNE** — emphasises local neighbourhoods. Good for spotting tight
  clusters but distances between clusters are *not* meaningful.
- **UMAP** *(requires `umap-learn`)* — preserves both local and global
  structure. Often the most readable plot for >500 points.

**Plot types**:

1. **Scatter (2D projection)** — colour-coded private/public scatter, with
   optional nearest-neighbour distance lines and KMeans cluster colouring.
2. **Distance histogram** — overlays the distribution of *all* public-vs-
   private distances against the per-private *nearest* distances; the
   left tail flags potential leakage.
3. **Nearest-neighbour CDF** — cumulative curve answering "what fraction
   of my private chunks have a public chunk within distance `x`?". The
   steeper the early rise, the higher the barrier-breach risk.
4. **Density contours (KDE)** *(requires `scipy`)* — KDE contours per
   corpus on the chosen projection, showing where each side concentrates.
5. **Cross-distance heatmap** — 2D binned heatmap of mean public–private
   distance across the projected space; hot regions highlight zones with
   strong cross-corpus proximity.
6. **Pairwise distance matrix** — full N×N cosine-distance matrix with a
   white line dividing the private vs public blocks. Useful as a sanity
   check and for reports.

Each plot can be exported to PNG/PDF/SVG via the **Export Current Plot**
button.

## Architecture

```
moyo/gui/
├── __init__.py        # re-exports `main`
├── app.py             # MoyoGUI + all tab classes + BackgroundWorker
└── assets/
    ├── MoyoDesktopLogo.png   # window / taskbar icon
    ├── MoyoDesktopLogo.ico   # Windows Desktop shortcut icon
    ├── moyo-logo.png         # wordmark on light backgrounds
    └── moyo-logo-dark.png    # wordmark on dark backgrounds
```

Long-running operations (crawling, embedding, analysis, fuzzing) are
dispatched through `BackgroundWorker` (a `QThread` wrapping any callable) so
the UI thread stays responsive. Stdout/stderr from the worker is streamed
into each tab's log pane.

## Future improvements

- Persist last-used paths/options via `QSettings`.
- Move each tab into its own module under `moyo/gui/tabs/`.
- Add a unified Project workflow (a wizard that runs gather → build → probe
  → fuzz sequentially on one topic).
- Add a Stop button to in-flight workers.

## Offline / `--test` mode

Any CLI that talks to an LLM accepts a top-level ``--test`` flag (or
``MOYO_TEST_MODE=1``). That swaps in fake deterministic clients — no API keys,
no Ollama, no network:

```bash
moyo-gather --test explore -p "What is X?"
moyo-probe --test test-llm
python reports/build_report.py -e path/to/exploration.md --test
```

``reports/build_report.py --test`` also implies ``--dry-run`` (heuristic extract).

## Troubleshooting

| Symptom | Fix |
| ------- | --- |
| `moyo-gui: command not found` | Run `pip install -e ".[gui,embeddings,ingest]"`, then `pyenv rehash` (if using pyenv). |
| Black canvas / no plot | Click **Load Indices** first; the **Generate Plot** button is disabled until then. |
| `UMAP not installed` | `pip install umap-learn` |
| `scipy not available` | `pip install scipy` |
| `LLM client not initialised` | Either install `openai`/`anthropic`, or set `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`, or use the `local` provider. |
| Device shows "CUDA not available" | See [`docs/embeddings.md`](embeddings.md) § GPU setup (`nvidia-smi`, `/dev/nvidia*`, WSL restart, CUDA PyTorch build). |
