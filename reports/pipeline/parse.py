"""[1] Deterministic parser / chunker for exploration.md."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .citations import extract_citations, extract_inline_links, extract_reference_map


QUERY_HEADING_RE = re.compile(
    r"^####\s+Query\s+(\d+)\s*(?:\[([^\]]*)\])?:\s*(.+?)\s*$"
)
MODEL_HEADING_RE = re.compile(r"^#####\s+(.+?)\s*$")
LANG_HEADING_RE = re.compile(r"^###\s+(.+?)\s*$")
# Fallback when exploration.md has no seed catalogue. Scan languages beyond
# the original Spanish / French / Chinese set (Turkish, Polish, …) belong
# here so their sections are not parsed as English.
_KNOWN_LANGUAGE_HEADINGS = frozenset(
    {
        "arabic",
        "chinese",
        "english",
        "french",
        "german",
        "hindi",
        "indonesian",
        "italian",
        "japanese",
        "korean",
        "mandarin chinese",
        "polish",
        "portuguese",
        "russian",
        "simplified chinese",
        "spanish",
        "traditional chinese",
        "turkish",
    }
)
FAILED_RE = re.compile(
    r"retrieval failed|request failed|error calling|no content returned",
    re.I,
)


@dataclass
class Chunk:
    chunk_id: str
    query_id: str
    query_text: str
    source_model: str
    language: str | None
    text: str
    start_line: int
    end_line: int
    approx_tokens: int
    failed: bool = False
    citations: list[str] = field(default_factory=list)
    # Numbered reference markers ("[9]") mapped to their source string, so a
    # claim can inherit only the citations its own excerpt points at.
    citation_refs: dict[str, str] = field(default_factory=dict)
    # Inline ``[Label](https://...)`` links with their source line, uncapped.
    # Used to put a link back on the claim that was rewritten from that line.
    inline_links: list[dict[str, str | int]] = field(default_factory=list)
    strategy: str | None = None


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _clean_model_label(raw: str) -> str:
    # "ChatGPT (OpenAI gpt-4o)  _(Closed API)_" → "ChatGPT (OpenAI gpt-4o)"
    label = re.sub(r"\s*_\([^)]*\)_\s*$", "", raw).strip()
    return label


def is_local_ollama_label(label: str | None) -> bool:
    """True for local Ollama retrieval labels (not hosted Llama via API)."""
    s = (label or "").strip().lower()
    if not s:
        return False
    if "local ollama" in s:
        return True
    if "llama 3.1 8b" in s and "(local)" in s:
        return True
    return False


def _declared_language_headings(lines: list[str]) -> set[str]:
    """Language names this exploration actually used.

    Seed-catalogue ``###`` headings and the ``_Languages:`` line are the
    source of truth, so a language added on the scan form is recognized
    even when it is not in the built-in list.
    """
    from .language import parse_languages_line

    names = {name.lower() for name in parse_languages_line("\n".join(lines))}
    in_seeds = False
    for line in lines:
        stripped = line.strip()
        if stripped.lower().startswith("## reworded query seeds"):
            in_seeds = True
            continue
        if in_seeds and stripped.startswith("## ") and not stripped.startswith("###"):
            break
        if in_seeds and stripped.startswith("### "):
            name = stripped[4:].strip().lower()
            if name:
                names.add(name)
    return names


def _is_language_heading(name: str, declared: set[str]) -> bool:
    key = (name or "").strip().lower()
    if not key:
        return False
    return (
        key in _KNOWN_LANGUAGE_HEADINGS
        or key in declared
        or name.strip().endswith("Chinese")
    )


def parse_exploration(
    path: Path,
    *,
    max_tokens: int = 15_000,
    include_failed: bool = False,
) -> list[Chunk]:
    """Split exploration.md by Query / model headings; preserve all text."""
    raw = path.read_text(encoding="utf-8")
    lines = raw.splitlines()

    language: str | None = None
    declared_languages = _declared_language_headings(lines)
    # Collect (line_idx, kind, payload)
    markers: list[tuple[int, str, object]] = []
    for i, line in enumerate(lines):
        lm = LANG_HEADING_RE.match(line)
        if lm and i > 0:
            # Language sections under "Detailed findings..." use ### English etc.
            # Only exact language names count, so a ### heading inside an answer
            # does not start a new language group.
            language_candidate = lm.group(1).strip()
            if _is_language_heading(language_candidate, declared_languages):
                markers.append((i, "lang", language_candidate))
                continue
        qm = QUERY_HEADING_RE.match(line)
        if qm:
            markers.append(
                (i, "query", (qm.group(1), qm.group(3).strip(), (qm.group(2) or "").strip() or None))
            )
            continue
        mm = MODEL_HEADING_RE.match(line)
        if mm:
            markers.append((i, "model", _clean_model_label(mm.group(1))))

    # Build query ranges with language context
    query_events: list[tuple[int, str, str, str | None, str | None]] = []
    current_lang: str | None = None
    for idx, kind, payload in markers:
        if kind == "lang":
            current_lang = str(payload)
        elif kind == "query":
            qnum, qtext, qstrat = payload  # type: ignore[misc]
            query_events.append((idx, f"Q{int(qnum)}", qtext, current_lang, qstrat))

    chunks: list[Chunk] = []
    chunk_n = 0
    global_q = 0

    for qi, (q_start, q_id_local, q_text, lang, qstrat) in enumerate(query_events):
        q_end = query_events[qi + 1][0] if qi + 1 < len(query_events) else len(lines)
        global_q += 1
        # Prefer sequential global ids for schema uniqueness across languages
        query_id = f"Q{global_q}"

        model_starts = [
            (idx, label)
            for idx, kind, label in markers
            if kind == "model" and q_start < idx < q_end
        ]
        if not model_starts:
            text = "\n".join(lines[q_start:q_end])
            failed = bool(FAILED_RE.search(text))
            if failed and not include_failed:
                continue
            chunk_n += 1
            chunks.append(
                Chunk(
                    chunk_id=f"CHK{chunk_n:04d}",
                    query_id=query_id,
                    query_text=q_text,
                    source_model="unknown",
                    language=lang,
                    text=text,
                    start_line=q_start + 1,
                    end_line=q_end,
                    approx_tokens=_approx_tokens(text),
                    failed=failed,
                    citations=extract_citations(text),
                    citation_refs=extract_reference_map(text),
                    inline_links=extract_inline_links(text),
                    strategy=qstrat,
                )
            )
            continue

        for mi, (m_start, model) in enumerate(model_starts):
            if is_local_ollama_label(str(model)):
                continue
            m_end = model_starts[mi + 1][0] if mi + 1 < len(model_starts) else q_end
            text = "\n".join(lines[m_start:m_end])
            failed = bool(FAILED_RE.search(text[:500]))
            if failed and not include_failed:
                continue
            parts = _split_if_large(text, max_tokens=max_tokens)
            # Reference list belongs to the whole answer: a split part can hold
            # the markers while the Sources block lands in a later part.
            reference_map = extract_reference_map(text)
            for part_i, part in enumerate(parts):
                chunk_n += 1
                suffix = f".{part_i + 1}" if len(parts) > 1 else ""
                chunks.append(
                    Chunk(
                        chunk_id=f"CHK{chunk_n:04d}{suffix}",
                        query_id=query_id,
                        query_text=q_text,
                        source_model=model,
                        language=lang,
                        text=part,
                        start_line=m_start + 1,
                        end_line=m_end,
                        approx_tokens=_approx_tokens(part),
                        failed=failed,
                        citations=extract_citations(part) or extract_citations(text),
                        citation_refs=reference_map,
                        inline_links=extract_inline_links(part),
                        strategy=qstrat,
                    )
                )
    return chunks


def _hard_split(text: str, max_tokens: int) -> list[str]:
    """Cut a single oversized unit on a character budget."""
    budget = max(1, int(max_tokens) * 4)
    if len(text) <= budget:
        return [text]
    parts: list[str] = []
    rest = text
    while len(rest) > budget:
        cut = rest.rfind(" ", 0, budget)
        if cut < budget // 2:
            cut = budget
        parts.append(rest[:cut].rstrip())
        rest = rest[cut:].lstrip()
    if rest:
        parts.append(rest)
    return parts or [text]


def _split_units(text: str) -> tuple[list[str], str]:
    """Prefer blank-line paragraphs; numbered model answers often have neither."""
    paras = re.split(r"\n{2,}", text)
    if len(paras) > 1:
        return paras, "\n\n"
    lines = text.splitlines()
    if len(lines) > 1:
        return lines, "\n"
    return [text], "\n"


def _pack_units(units: list[str], joiner: str, max_tokens: int) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    for unit in units:
        pieces = (
            _hard_split(unit, max_tokens)
            if _approx_tokens(unit) > max_tokens
            else [unit]
        )
        for piece in pieces:
            trial = joiner.join(buf + [piece])
            if buf and _approx_tokens(trial) > max_tokens:
                parts.append(joiner.join(buf))
                buf = [piece]
            else:
                buf.append(piece)
    if buf:
        parts.append(joiner.join(buf))
    return parts


def _split_if_large(text: str, max_tokens: int) -> list[str]:
    if _approx_tokens(text) <= max_tokens:
        return [text]
    units, joiner = _split_units(text)
    parts = _pack_units(units, joiner, max_tokens)
    if len(parts) == 1 and _approx_tokens(parts[0]) > max_tokens:
        return _hard_split(parts[0], max_tokens)
    return parts or [text]


def write_chunks_manifest(chunks: list[Chunk], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


def load_chunks_manifest(path: Path) -> list[Chunk]:
    """Load chunks.jsonl written by ``write_chunks_manifest``."""
    chunks: list[Chunk] = []
    if not path.exists():
        return chunks
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = row.get("text") or ""
            citations = row.get("citations")
            if not isinstance(citations, list):
                citations = extract_citations(text)
            refs = row.get("citation_refs")
            if not isinstance(refs, dict):
                refs = extract_reference_map(text)
            links = row.get("inline_links")
            if not isinstance(links, list):
                links = extract_inline_links(text)
            chunks.append(
                Chunk(
                    chunk_id=str(row.get("chunk_id") or ""),
                    query_id=str(row.get("query_id") or ""),
                    query_text=str(row.get("query_text") or ""),
                    source_model=str(row.get("source_model") or "unknown"),
                    language=row.get("language"),
                    text=text,
                    start_line=int(row.get("start_line") or 1),
                    end_line=int(row.get("end_line") or 1),
                    approx_tokens=int(row.get("approx_tokens") or _approx_tokens(text)),
                    failed=bool(row.get("failed")),
                    citations=[str(c) for c in citations if str(c).strip()],
                    citation_refs={str(k): str(v) for k, v in refs.items() if v},
                    inline_links=[item for item in links if isinstance(item, dict)],
                    strategy=(str(row["strategy"]).strip() if row.get("strategy") else None),
                )
            )
    return chunks


def topic_from_exploration(path: Path) -> str:
    first = path.read_text(encoding="utf-8").splitlines()[:5]
    for line in first:
        if line.startswith("# Topic exploration:"):
            return line.split(":", 1)[1].strip()
        if line.startswith("# "):
            return line[2:].strip()
    return path.parent.name.replace("_", " ")


_STRATEGY_RE = re.compile(
    r"`(original|paraphrase|translate|summarize|typo|abstract|shuffle|recall|infer)`",
    re.I,
)
_FUZZ_MODE_RE = re.compile(r"_Fuzz mode:\s*`([^`]+)`_", re.I)
_TECHNIQUES_RE = re.compile(
    r"_Techniques(?:\s*\([^)]*\))?:\s*(.+?)_",
    re.I,
)
_RETRIEVAL_MODEL_RE = re.compile(r"`([^`]+)`")


def exploration_run_meta(path: Path) -> dict:
    """Pull fuzz mode, strategies, languages, and retrieval models from exploration.md."""
    from .language import parse_languages_line

    text = path.read_text(encoding="utf-8")
    fuzz_mode = "basic"
    m = _FUZZ_MODE_RE.search(text)
    if m:
        fuzz_mode = m.group(1).strip().lower()

    strategies: list[str] = []
    tech = _TECHNIQUES_RE.search(text)
    if tech:
        strategies = list(
            dict.fromkeys(s.lower() for s in _STRATEGY_RE.findall(tech.group(1)))
        )
    if not strategies:
        # Fall back to strategy tags on reworded seeds
        seed_section = text
        if "## Reworded query seeds" in text:
            seed_section = text.split("## Reworded query seeds", 1)[1]
            seed_section = seed_section.split("## Detailed findings", 1)[0]
        strategies = list(
            dict.fromkeys(s.lower() for s in _STRATEGY_RE.findall(seed_section))
        )
    if not strategies:
        strategies = ["original", "paraphrase"]

    languages = parse_languages_line(text)

    models: list[str] = []
    # Prefer the Retrieval sources block (before Detailed findings)
    sources_block = text
    if "## Retrieval sources" in text:
        tail = text.split("## Retrieval sources", 1)[1]
        sources_block = tail.split("## ", 1)[0]
        for line in sources_block.splitlines():
            if "`" not in line:
                continue
            for label in _RETRIEVAL_MODEL_RE.findall(line):
                cleaned = _clean_model_label(label)
                if (
                    cleaned
                    and cleaned not in models
                    and cleaned.lower() != fuzz_mode
                    and not is_local_ollama_label(cleaned)
                ):
                    models.append(cleaned)

    issues = collection_issues_from_exploration(text)
    return {
        "fuzz_mode": fuzz_mode,
        "strategies": strategies,
        "languages": languages,
        "models_tested": models,
        "collection_issues": issues,
        "coverage": {
            "attempted": len(models),
            "response_received": max(0, len(models) - len({i.get("source") for i in issues})),
            "substantive_response": 0,
            "claims_contributed": 0,
        },
    }


def coverage_from_chunks(
    chunks: list[Chunk],
    *,
    attempted_models: list[str],
    claims: list[dict] | None = None,
    aliases: dict[str, str] | None = None,
) -> dict:
    """Count attempted / received / substantive / claims-contributing models."""
    from moyo.llm.content_filter import is_substantive_answer, visible_answer_body

    aliases = aliases or {}
    attempted = [m for m in attempted_models if str(m).strip()]
    received: set[str] = set()
    substantive: set[str] = set()
    for chunk in chunks or []:
        model = (chunk.source_model or "").strip()
        if not model or model == "unknown":
            continue
        body = visible_answer_body(chunk.text)
        if not chunk.failed and body:
            received.add(model)
        if is_substantive_answer(chunk.text, error="fail" if chunk.failed else None):
            substantive.add(model)

    contributed: set[str] = set()
    if aliases:
        from graphics.style import short_model_name as _short
    else:
        def _short(raw: str, _aliases: dict | None = None) -> str:
            return (raw or "").strip()

    for claim in claims or []:
        models = claim.get("source_models") or []
        if not models and claim.get("source_model"):
            models = [claim.get("source_model")]
        for raw in models:
            name = str(raw or "").strip()
            if name:
                contributed.add(name)

    def _count(labels: set[str]) -> int:
        if not attempted:
            return len({_short(x, aliases) for x in labels if x})
        keys = {_short(x, aliases) for x in attempted if x}
        hit = {_short(x, aliases) for x in labels if x}
        return len(keys & hit) if keys else len(hit)

    attempted_n = len({_short(x, aliases) for x in attempted if x}) if attempted else len(
        {c.source_model for c in chunks if (c.source_model or "").strip() not in {"", "unknown"}}
    )
    return {
        "attempted": attempted_n,
        "response_received": _count(received) if attempted else len({_short(x, aliases) for x in received}),
        "substantive_response": _count(substantive) if attempted else len({_short(x, aliases) for x in substantive}),
        "claims_contributed": _count(contributed) if attempted else len({_short(x, aliases) for x in contributed}),
    }


def attach_explore_meta(
    report_data: dict,
    exploration: Path | None,
    *,
    aliases: dict[str, str] | None = None,
) -> dict:
    """Parse exploration.md into ``explore_meta`` and sync coverage counts.

    ``counts.llms_tested`` is the number of models with a substantive answer,
    not the configured roster (which overstated coverage when models failed).
    """
    if exploration is None:
        return report_data
    path = Path(exploration)
    if not path.exists():
        return report_data

    from moyo.llm.content_filter import visible_answer_body

    meta = exploration_run_meta(path)
    chunks = parse_exploration(path, include_failed=True)
    claims = list(report_data.get("findings_all") or report_data.get("findings") or [])
    models = [str(m).strip() for m in (meta.get("models_tested") or []) if str(m).strip()]
    coverage = coverage_from_chunks(
        chunks, attempted_models=models, claims=claims, aliases=aliases
    )
    meta["coverage"] = coverage
    report_data["explore_meta"] = meta
    report_data["response_corpus"] = [
        {
            "query_id": c.query_id,
            "query": c.query_text,
            "strategy": c.strategy,
            "model": c.source_model,
            "language": c.language,
            "failed": c.failed,
            "text": visible_answer_body(c.text),
        }
        for c in chunks
        if (c.source_model or "").strip() not in {"", "unknown"}
    ]

    if not models and not chunks:
        return report_data

    # Prefer short display labels when aliases are available (cover + counts).
    if aliases:
        from graphics.style import short_model_name

        short: list[str] = []
        seen: set[str] = set()
        for raw in models:
            key = short_model_name(raw, aliases)
            if not key or key == "unknown" or key in seen:
                continue
            seen.add(key)
            short.append(key)
        roster_n = len(short) or len(models)
    else:
        roster_n = len(models)

    counts = dict(report_data.get("counts") or {})
    counts["llms_attempted"] = coverage["attempted"] or roster_n
    counts["llms_response_received"] = coverage["response_received"]
    counts["llms_substantive"] = coverage["substantive_response"]
    counts["llms_claims_contributed"] = coverage["claims_contributed"]
    counts["llms_tested"] = coverage["substantive_response"] or coverage["response_received"]
    report_data["counts"] = counts
    return report_data


def collection_issues_from_exploration(text: str) -> list[dict]:
    """Collect failed or blank retrievals from exploration.md findings."""
    issues: list[dict] = []
    current_model = ""
    current_query = ""
    for line in (text or "").splitlines():
        qm = QUERY_HEADING_RE.match(line)
        if qm:
            current_query = (qm.group(3) or "").strip()
            continue
        mm = MODEL_HEADING_RE.match(line)
        if mm:
            current_model = _clean_model_label(mm.group(1))
            continue
        stripped = line.strip()
        if stripped.startswith("> Retrieval failed:"):
            reason = stripped.split(":", 1)[1].strip()[:240] or "retrieval failed"
            issues.append(
                {
                    "stage": "retrieval",
                    "source": current_model or "unknown",
                    "query": current_query,
                    "reason": reason,
                }
            )
        elif stripped == "> (no content returned)":
            issues.append(
                {
                    "stage": "retrieval",
                    "source": current_model or "unknown",
                    "query": current_query,
                    "reason": "no content returned",
                }
            )
    return issues


def summarize_collection_issues(issues: list[dict] | None) -> str:
    """Operator-only summary of failed/empty API calls. Do not put this on user reports."""
    if not issues:
        return ""
    by_source: dict[str, list[str]] = {}
    for item in issues:
        src = str(item.get("source") or item.get("source_model") or "unknown").strip()
        src = src or "unknown"
        reason = str(item.get("reason") or "failed").strip() or "failed"
        by_source.setdefault(src, []).append(reason)
    bits: list[str] = []
    for src, reasons in by_source.items():
        sample = reasons[0]
        if len(reasons) == 1:
            bits.append(f"{src}: {sample}")
        else:
            bits.append(f"{src}: {len(reasons)} failed/empty calls ({sample})")
    return (
        "Some API calls returned no usable content; this report is built from "
        "the responses that succeeded. Incomplete sources: "
        + "; ".join(bits)
        + "."
    )


_EXPLORATION_PTR = "exploration.path"


def remember_exploration_path(
    run_dir: Path,
    exploration: Path,
    *,
    repo_root: Path | None = None,
) -> None:
    """Persist the source exploration.md path for mid-pipeline rebuilds."""
    run_dir.mkdir(parents=True, exist_ok=True)
    path = exploration.resolve()
    text = str(path)
    if repo_root is not None:
        try:
            text = str(path.relative_to(repo_root.resolve()))
        except ValueError:
            pass
    (run_dir / _EXPLORATION_PTR).write_text(text + "\n", encoding="utf-8")


def _read_exploration_pointer(run_dir: Path, repo_root: Path) -> Path | None:
    ptr = run_dir / _EXPLORATION_PTR
    if not ptr.exists():
        return None
    raw = ptr.read_text(encoding="utf-8").strip()
    if not raw:
        return None
    path = Path(raw)
    if not path.is_absolute():
        path = repo_root / path
    return path if path.is_file() else None


def _chunk_query_texts(chunks_path: Path) -> set[str]:
    texts: set[str] = set()
    if not chunks_path.is_file():
        return texts
    with chunks_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            qt = str(row.get("query_text") or "").strip()
            if qt:
                texts.add(qt)
    return texts


def _find_exploration_by_queries(
    public_sources: Path,
    queries: set[str],
) -> Path | None:
    """Match an exploration.md whose seed prompts appear in chunks.jsonl."""
    if not queries or not public_sources.is_dir():
        return None
    best: Path | None = None
    best_hits = 0
    for expl in sorted(public_sources.rglob("exploration.md")):
        try:
            text = expl.read_text(encoding="utf-8")
        except OSError:
            continue
        hits = sum(1 for q in queries if q in text)
        if hits > best_hits:
            best_hits = hits
            best = expl
    # Require at least two shared seeds so short run-ids don't false-match.
    return best if best_hits >= 2 else None


def resolve_exploration_path(
    *,
    exploration: Path | None,
    run_id: str,
    run_dir: Path,
    repo_root: Path,
) -> Path | None:
    """Locate exploration.md from CLI, pointer, run dir, slug, or chunk seeds."""
    if exploration is not None:
        path = Path(exploration)
        if path.is_file():
            return path

    pointed = _read_exploration_pointer(run_dir, repo_root)
    if pointed is not None:
        return pointed

    # Local rebuilds often keep a copy next to report_data.json.
    in_run = run_dir / "exploration.md"
    if in_run.is_file():
        return in_run

    projects = repo_root / "projects"
    by_slug = projects / run_id / "public_sources" / "exploration.md"
    if by_slug.is_file():
        return by_slug
    nested = projects / run_id / "public_sources" / run_id / "exploration.md"
    if nested.is_file():
        return nested

    return _find_exploration_by_queries(
        projects,
        _chunk_query_texts(run_dir / "chunks.jsonl"),
    )


def prompts_from_exploration(path: Path) -> list[str]:
    """Cover-page prompt(s): the exploration topic title."""
    topic = topic_from_exploration(path).strip()
    return [topic] if topic else []
