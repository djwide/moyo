"""Deterministic citation extraction from exploration chunk text."""

from __future__ import annotations

import re
import unicodedata

from moyo.citation_headings import CITATION_HEADING_ALTERNATION
from .language import looks_like_english

_URL_RE = re.compile(r"https?://[^\s\]\)<>\"']+", re.IGNORECASE)
# Match Sources/References headers even when they trail a prose sentence
# (e.g. "...members. Primary sources for verification include:").
# The heading group includes translated labels (Kaynaklar, Quellen, …) so a
# search run in an added language still yields a citation list.
_CITATION_SECTION_RE = re.compile(
    r"(?im)(?:#{1,6}\s*)?(?:\*{0,2})?(?:(?:key|primary|further)\s+)?"
    rf"(?:{CITATION_HEADING_ALTERNATION})"
    r"(?:\s+for\s+verification)?(?:\s+include)?(?:\s+see)?"
    # Allow both `**Sources:**` (colon inside bold) and `**Sources**:`,
    # plus a fullwidth colon.
    r"(?:\*{0,2})?\s*[:：]?\s*(?:\*{0,2})?\s*$"
)
_INLINE_SOURCES_RE = re.compile(
    r"(?i)(?:\*{0,2}(?:(?:key|primary|further)\s+)?"
    rf"(?:{CITATION_HEADING_ALTERNATION})"
    r"(?:\s+for\s+verification)?(?:\s+include)?"
    r"\*{0,2}\s*[:：])\s*(.+)$"
)
_CITATION_BULLET_RE = re.compile(
    r"(?m)^\s*(?:[-*•]|\d+[.)]|\[\d+\])\s+(?P<item>.+?)\s*$"
)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)]+)\)")
# Numbered reference entries: "[3] https://…", "(3) Texas Tribune…", "3. FEC…"
_REF_ENTRY_RE = re.compile(
    r"^\s*(?:\[(?P<b>\d{1,3})\]|\((?P<p>\d{1,3})\)|(?P<n>\d{1,3})[.)])\s+(?P<body>\S.*)$"
)
# Inline markers on a fact line ("…missed 186 votes.[9]"); not markdown links.
_INLINE_MARKER_RE = re.compile(r"\[(\d{1,3})\](?!\()")
_REFERENCE_ONLY_RE = re.compile(
    r"^\s*(?:\[(?P<b>\d{1,3})\]|\((?P<p>\d{1,3})\)|(?P<n>\d{1,3})[.)]?)\s*$"
)


def _balance_wrappers(text: str, *, close_open_pairs: bool = False) -> str:
    """Repair brackets and quotes left dangling by sentence-level splitting.

    ``close_open_pairs`` appends the missing closer instead of leaving a clipped
    parenthetical; only safe once any URL has been split off the string.
    """
    for _ in range(4):
        before = text
        for opener, closer in (("(", ")"), ("[", "]")):
            opens, closes = text.count(opener), text.count(closer)
            if text.endswith(closer) and opens < closes:
                text = text[: -len(closer)].rstrip(" .,;")
            elif text.startswith(opener) and closes < opens:
                text = text[len(opener) :].lstrip()
            elif close_open_pairs and opens > closes:
                text = text.rstrip(" .,;") + closer * (opens - closes)
        if text.count('"') % 2 == 1 and text.endswith('"'):
            text = text[:-1].rstrip(" .,;")
        if text == before:
            break
    return text.strip()


def clean_citation(raw: str) -> str:
    text = (raw or "").strip().rstrip(".,;")
    text = re.sub(r"\*+", "", text).strip()
    return _balance_wrappers(text)


def citation_section_items(text: str) -> list[str]:
    """Ordered entries listed under a Sources / References heading."""
    lines = (text or "").splitlines()
    items: list[str] = []
    i = 0
    while i < len(lines):
        if not _CITATION_SECTION_RE.search(lines[i].strip()):
            i += 1
            continue
        i += 1
        blank_streak = 0
        while i < len(lines):
            line = lines[i].strip()
            if not line:
                blank_streak += 1
                i += 1
                if blank_streak >= 2:
                    break
                continue
            blank_streak = 0
            if line.startswith("#") or _CITATION_SECTION_RE.search(line):
                break
            bullet = _CITATION_BULLET_RE.match(lines[i])
            if not bullet:
                # Only list items under Sources/References count as citations.
                break
            item = clean_citation(bullet.group("item"))
            # Skip category labels like "Official Reports:" and keep leaf citations.
            if item and not item.endswith(":"):
                items.append(item)
            i += 1
    return items


def extract_reference_map(text: str) -> dict[str, str]:
    """Map numbered reference markers (``[9]``) to their citation text.

    Explicitly numbered entries win. When a Sources list is unnumbered but the
    answer carries inline markers — the common search-augmented format — entries
    are mapped by list position, and only if the list is long enough to cover
    every marker used.
    """
    body = text or ""
    lines = body.splitlines()
    in_section = False
    out: dict[str, str] = {}
    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        if _CITATION_SECTION_RE.search(line):
            in_section = True
            continue
        entry = _REF_ENTRY_RE.match(raw_line)
        if not entry:
            if line.startswith("#"):
                in_section = False
            continue
        item = clean_citation(entry.group("body"))
        if not item or len(item) < 3:
            continue
        if not in_section and not _urls_in(item) and not _MD_LINK_RE.search(item):
            continue
        number = entry.group("b") or entry.group("p") or entry.group("n")
        out.setdefault(str(int(number)), item)

    markers = {int(m.group(1)) for m in _INLINE_MARKER_RE.finditer(body)}
    markers = {n for n in markers if n >= 1}
    if markers and not markers.issubset({int(k) for k in out}):
        items = citation_section_items(body)
        if items and max(markers) <= len(items):
            for n in sorted(markers):
                out.setdefault(str(n), items[n - 1])
    return out


def citations_from_markers(
    text: str,
    reference_map: dict[str, str] | None,
    *,
    limit: int = 8,
) -> list[str]:
    """Resolve inline ``[n]`` markers in ``text`` against a reference map."""
    if not reference_map or not text:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for match in _INLINE_MARKER_RE.finditer(text):
        key = str(int(match.group(1)))
        cited = reference_map.get(key)
        if not cited or cited.lower() in seen:
            continue
        seen.add(cited.lower())
        out.append(cited)
        if len(out) >= limit:
            break
    return out


def resolve_reference_citations(
    citations: list[str] | None,
    reference_map: dict[str, str] | None,
) -> list[str]:
    """Replace standalone reference numbers with their real citation text.

    Claim extraction sometimes returns ``"18"`` or ``"[18]"`` instead of the
    corresponding reference-list entry. Unresolved numbers are discarded:
    they are pointers, not sources, and must never become labels in the report's
    Sources and Citations table.
    """
    out: list[str] = []
    refs = reference_map or {}
    for raw in citations or []:
        cleaned = clean_citation(str(raw))
        marker = _REFERENCE_ONLY_RE.fullmatch(cleaned)
        if marker:
            number = marker.group("b") or marker.group("p") or marker.group("n")
            resolved = refs.get(str(int(number)))
            if resolved:
                out.append(resolved)
            continue
        if cleaned:
            out.append(cleaned)
    return out


def split_citation(raw: str) -> tuple[str, str]:
    """Split a citation string into ``(label, url)``; either may be empty."""
    text = clean_citation(str(raw or ""))
    if not text:
        return "", ""
    link = _MD_LINK_RE.search(text)
    if link:
        label = link.group(1).strip()
        url = link.group(2).strip()
        prefix = text[: link.start()].strip(" :-—")
        return _label_text(label or prefix or url), url
    urls = _urls_in(text)
    if not urls:
        return _label_text(text), ""
    url = urls[0]
    label = text.replace(url, "").strip(" :-—;,")
    return _label_text(label), url


def _label_text(label: str) -> str:
    text = _balance_wrappers(label.strip(" :-—;,"), close_open_pairs=True)
    for opener, closer in (("(", ")"), ("[", "]")):
        while (
            text.startswith(opener)
            and text.endswith(closer)
            and closer not in text[1:-1]
        ):
            text = text[1:-1].strip(" :-—;,")
    return text


def citation_entry(raw: str) -> dict[str, str]:
    """Normalize a citation string into ``label`` / ``url`` / display ``text``."""
    cleaned = clean_citation(str(raw or ""))
    if _REFERENCE_ONLY_RE.fullmatch(cleaned):
        return {"label": "", "url": "", "text": cleaned}
    label, url = split_citation(raw)
    # Some providers return citations as ``[18] https://…``. The number is
    # only the provider's footnote marker; use the website host as the label.
    if label and _REFERENCE_ONLY_RE.fullmatch(label):
        label = ""
    if not label and url:
        # Bare URL: name it by host — the full URL is printed alongside.
        host = re.sub(r"^https?://(?:www\.)?", "", url).split("/")[0]
        label = host or url
    return {"label": label, "url": url, "text": cleaned}


def _with_url(items: list[str], *, limit: int) -> list[str]:
    """Keep citations that include a real URL. A headline alone is not a source."""
    out: list[str] = []
    for item in items:
        if not _URL_RE.search(item or ""):
            continue
        out.append(item)
        if len(out) >= limit:
            break
    return out


_GENERIC_HOST_KEYS = frozenset(
    {
        "www",
        "http",
        "https",
        "com",
        "org",
        "gov",
        "edu",
        "net",
        "html",
        "htm",
        "io",
        "us",
        "house",
        "news",
        "www2",
        "public",
        "data",
        "info",
        "pdf",
    }
)
_TLDS = frozenset({"com", "org", "gov", "edu", "net", "io", "us"})
# Second labels in names like hurriyet.com.tr, bbc.co.uk, example.com.cn.
_SECOND_LEVEL_SUFFIXES = frozenset(
    {"com", "co", "org", "net", "gov", "edu", "ac", "go", "or", "ne", "gob", "govt"}
)


_REDIRECT_HOSTS = frozenset({"vertexaisearch.cloud.google.com"})
# A rewritten claim must share this many content words with the source line,
# and at least this fraction of the shorter side, before that line's markdown
# link is attached. A tight line span (at most 8 lines) may use the weaker bar.
_STRONG_SHARED = 6
_STRONG_RATIO = 0.5
_WEAK_SHARED = 4
_WEAK_RATIO = 0.4
_TIGHT_SPAN = 8
_TOKEN_RE = re.compile(r"[a-z0-9]{4,}")
_TOKEN_STOP = frozenset(
    {
        "that",
        "this",
        "with",
        "from",
        "were",
        "have",
        "been",
        "into",
        "over",
        "after",
        "before",
        "their",
        "they",
        "which",
        "about",
        "would",
        "could",
        "should",
        "there",
        "these",
        "those",
        "than",
        "then",
        "also",
        "only",
        "when",
        "where",
        "what",
        "your",
        "such",
        "some",
        "more",
        "most",
        "other",
        "http",
        "https",
    }
)


def _is_redirect_url(url: str) -> bool:
    """True for provider grounding redirects, which are not the publisher."""
    text = url or ""
    host = re.sub(r"^https?://", "", text.lower()).split("/")[0]
    if host.startswith("www."):
        host = host[4:]
    if host in _REDIRECT_HOSTS or host.endswith(".vertexaisearch.cloud.google.com"):
        return True
    return "grounding-api-redirect" in text.lower()


def _fold_match_text(text: str) -> str:
    """ASCII-fold letters so Hürriyet matches hurriyet.com.tr."""
    lowered = (text or "").replace("İ", "i").lower().replace("ı", "i")
    decomposed = unicodedata.normalize("NFKD", lowered)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def citation_match_keys(raw: str) -> set[str]:
    """Distinctive host tokens used to match a footer URL to an excerpt.

    ``opensecrets.org`` yields ``opensecrets``. ``house.gov`` does not yield
    ``house``, so a House.gov link is not attached just because the prose
    says "House". Grounding-redirect hosts yield nothing: ``vertexaisearch``
    and ``google`` are not the outlet named in the link text.
    """
    _label, url = split_citation(raw)
    if not url or _is_redirect_url(url):
        return set()
    host = re.sub(r"^https?://", "", url.lower()).split("/")[0]
    if host.startswith("www."):
        host = host[4:]
    parts = [part for part in re.split(r"[.\-]", host) if part]
    if len(parts) >= 2 and len(parts[-1]) == 2 and parts[-2] in _SECOND_LEVEL_SUFFIXES:
        parts = parts[:-2]
    elif parts and len(parts[-1]) == 2:
        parts = parts[:-1]
    if parts and parts[-1] in _TLDS:
        parts = parts[:-1]
    keys: set[str] = set()
    distinctive = [part for part in parts if part not in _GENERIC_HOST_KEYS and len(part) >= 3]
    keys.update(distinctive)
    joined = "".join(distinctive)
    if len(joined) >= 6:
        keys.add(joined)
    return keys


def _name_matches(haystack: str, keys: set[str]) -> bool:
    if not keys or not haystack:
        return False
    lowered = _fold_match_text(haystack)
    compact = re.sub(r"[^a-z0-9]", "", lowered)
    for key in keys:
        if re.search(rf"\b{re.escape(key)}\b", lowered):
            return True
        if len(key) >= 6 and key in compact:
            return True
        if key.endswith("s") and len(key) > 5 and key[:-1] in compact:
            return True
    return False


def _content_tokens(text: str) -> set[str]:
    """Words that can show a rewritten claim still came from a source line."""
    stripped = _MD_LINK_RE.sub(lambda match: match.group(1), text or "")
    stripped = _URL_RE.sub(" ", stripped)
    return {
        token
        for token in _TOKEN_RE.findall(stripped.lower())
        if token not in _TOKEN_STOP
    }


def _overlap(claim_tokens: set[str], line_text: str) -> tuple[int, float] | None:
    line_tokens = _content_tokens(line_text)
    if not line_tokens or not claim_tokens:
        return None
    shared = line_tokens & claim_tokens
    if not shared:
        return None
    return len(shared), len(shared) / min(len(line_tokens), len(claim_tokens))


def _span_covers_line(
    line_index: int,
    chunk_start_line: int | None,
    raw_start_line: int | None,
    raw_end_line: int | None,
) -> bool:
    """True when a short reported line span contains this chunk-relative line."""
    if chunk_start_line is None or raw_start_line is None or raw_end_line is None:
        return False
    try:
        start = int(raw_start_line)
        end = int(raw_end_line)
        origin = int(chunk_start_line)
        index = int(line_index)
    except (TypeError, ValueError):
        return False
    if end < start or (end - start) > _TIGHT_SPAN:
        return False
    absolute = origin + index
    return start <= absolute <= end


def _format_inline_citation(label: str, url: str) -> str:
    text = _label_text(label)
    if text:
        return f"{text} — {url}"
    return url


def extract_inline_links(text: str) -> list[dict[str, str | int]]:
    """Every inline markdown link, one record per link, with no bibliography cap.

    ``line`` is 0-based within ``text``. ``text`` is the source line, used to
    match a rewritten claim back to the fact that carried the link.
    """
    out: list[dict[str, str | int]] = []
    for index, line in enumerate((text or "").splitlines()):
        for match in _MD_LINK_RE.finditer(line):
            label = match.group(1).strip()
            url = match.group(2).strip()
            if not url.lower().startswith("http"):
                continue
            out.append({"line": index, "label": label, "url": url, "text": line})
    return out


def _line_is_foreign(text: str) -> bool:
    """True when a source line is not English once its URL is ignored.

    A long ASCII URL would otherwise make a Turkish sentence look English.
    """
    prose = _MD_LINK_RE.sub(lambda match: match.group(1), text or "")
    prose = _URL_RE.sub(" ", prose)
    return not looks_like_english(prose)


def _citation_label_in_text(label: str, text: str) -> bool:
    """True when a source label (possibly translated or accented) is in ``text``."""
    folded = _fold_match_text(label)
    tokens = [
        token
        for token in re.findall(r"[a-z0-9]{4,}", folded)
        if token not in _TOKEN_STOP and token not in _GENERIC_HOST_KEYS
    ]
    if not tokens:
        return False
    haystack = _fold_match_text(text)
    return all(re.search(rf"\b{re.escape(token)}\b", haystack) for token in tokens[:3])


def _matched_inline_citations(
    *,
    claim: str,
    excerpt: str,
    inline_links: list[dict] | None,
    chunk_start_line: int | None,
    raw_start_line: int | None,
    raw_end_line: int | None,
) -> tuple[list[str], list[str]]:
    """Links on the source line this claim still matches, plus those lines."""
    claim_tokens = _content_tokens(claim) | _content_tokens(excerpt)
    claim_blob = "\n".join(part for part in (excerpt, claim) if part)
    by_line: dict[int, list[dict]] = {}
    for link in inline_links or []:
        if not isinstance(link, dict):
            continue
        url = str(link.get("url") or "").strip()
        if not url.lower().startswith("http"):
            continue
        try:
            index = int(link.get("line"))
        except (TypeError, ValueError):
            continue
        by_line.setdefault(index, []).append(link)

    qualified: list[tuple[float, int, list[dict], bool]] = []
    for index, group in by_line.items():
        line_text = str(group[0].get("text") or "")
        label = str(group[0].get("label") or "")
        url = str(group[0].get("url") or "")
        overlap = _overlap(claim_tokens, line_text)
        in_span = _span_covers_line(index, chunk_start_line, raw_start_line, raw_end_line)
        # A translated claim will not share words with the original line. The
        # reported line span, or the source label itself, is the link.
        mentioned = _citation_label_in_text(label, claim_blob) or _name_matches(
            claim_blob, citation_match_keys(_format_inline_citation(label, url))
        )
        foreign_span = in_span and _line_is_foreign(line_text)
        if overlap is None and not mentioned and not foreign_span:
            continue
        shared, ratio = overlap if overlap else (0, 1.0)
        strong = shared >= _STRONG_SHARED and ratio >= _STRONG_RATIO
        weak = in_span and shared >= _WEAK_SHARED and ratio >= _WEAK_RATIO
        forced = mentioned or foreign_span
        if strong or weak or forced:
            qualified.append((ratio, index, group, forced))
    if not qualified:
        return [], []

    scored = [item for item in qualified if not item[3]]
    best_ratio = max((item[0] for item in scored), default=0.0)
    citations: list[str] = []
    lines: list[str] = []
    seen_lines: set[str] = set()
    for ratio, _index, group, forced in qualified:
        if not forced and ratio + 1e-9 < best_ratio:
            continue
        line_text = str(group[0].get("text") or "")
        if line_text not in seen_lines:
            seen_lines.add(line_text)
            lines.append(line_text)
        for link in group:
            citations.append(
                _format_inline_citation(str(link.get("label") or ""), str(link.get("url") or ""))
            )
    return citations, lines


def _dedupe_by_url(items: list[str]) -> list[str]:
    """One entry per URL. A labeled form replaces a bare URL for the same target."""
    best: dict[str, str] = {}
    order: list[str] = []
    unlabeled: list[str] = []
    for item in items:
        _label, url = split_citation(item)
        if not url:
            unlabeled.append(item)
            continue
        key = url.lower()
        current = best.get(key)
        if current is None:
            best[key] = item
            order.append(key)
            continue
        current_label, _current_url = split_citation(current)
        if _label and not current_label:
            best[key] = item
    return [best[key] for key in order] + unlabeled


def resolve_claim_citations(
    *,
    claim: str = "",
    excerpt: str = "",
    llm_citations: list[str] | None = None,
    chunk_citations: list[str] | None = None,
    reference_map: dict[str, str] | None = None,
    inline_links: list[dict] | None = None,
    chunk_start_line: int | None = None,
    raw_start_line: int | None = None,
    raw_end_line: int | None = None,
    limit: int = 6,
) -> list[str]:
    """Citations that this claim's own text points at, and that include a URL.

    Numbered markers in the excerpt resolve through ``reference_map`` (including
    ``chunk.citation_refs``). A footer URL is kept when the excerpt names that
    source (OpenSecrets matches an opensecrets.org link). An inline markdown
    link is kept when the rewritten claim still matches the source line that
    carried it, even if the excerpt no longer contains the URL. The rest of
    the chunk bibliography is not copied. A quoted headline with no matching
    URL is dropped.
    """
    blob = "\n".join(part for part in (excerpt, claim) if part)
    inline_hits, matched_lines = _matched_inline_citations(
        claim=claim,
        excerpt=excerpt,
        inline_links=inline_links,
        chunk_start_line=chunk_start_line,
        raw_start_line=raw_start_line,
        raw_end_line=raw_end_line,
    )
    specific = merge_citations(
        citations_from_markers(blob, reference_map),
        resolve_reference_citations(
            extract_citations(excerpt or ""),
            reference_map,
        ),
        limit=limit,
    )
    # A citation the extractor listed counts when its URL is written in this
    # claim, its excerpt, or the source line the claim still matches.
    haystack = "\n".join([blob, *matched_lines])
    grounded_llm: list[str] = []
    for item in resolve_reference_citations(llm_citations, reference_map):
        urls = _urls_in(item)
        if urls and any(url in haystack for url in urls):
            grounded_llm.append(item)
    named_footer: list[str] = []
    for item in chunk_citations or []:
        if not _URL_RE.search(item or ""):
            continue
        urls = _urls_in(item)
        if urls and any(url in haystack for url in urls):
            named_footer.append(item)
            continue
        if _name_matches(haystack, citation_match_keys(item)):
            named_footer.append(item)
    picked = merge_citations(inline_hits, specific, grounded_llm, named_footer, limit=limit)
    return _with_url(_dedupe_by_url(picked), limit=limit)


def _urls_in(text: str) -> list[str]:
    return [m.group(0).rstrip(".,);]") for m in _URL_RE.finditer(text or "")]


def extract_citations(text: str, limit: int = 24) -> list[str]:
    """Pull URLs and Sources/References entries from a model response chunk."""
    body = (text or "").strip()
    if not body:
        return []

    found: list[str] = []
    seen: set[str] = set()
    seen_urls: set[str] = set()

    def _remember_urls(item: str) -> None:
        for url in _urls_in(item):
            seen_urls.add(url.lower())

    def _add_simple(cleaned: str) -> None:
        cleaned = clean_citation(cleaned)
        if not cleaned or len(cleaned) < 3:
            return
        key = cleaned.lower()
        if key in seen:
            return
        if _URL_RE.fullmatch(cleaned) and cleaned.lower() in seen_urls:
            return
        # Prefer labeled form over a prior bare URL for the same target.
        urls = _urls_in(cleaned)
        if urls and " — " in cleaned:
            for url in urls:
                bare = url.lower()
                if bare in seen:
                    found[:] = [f for f in found if f.lower() != bare]
                    seen.discard(bare)
        seen.add(key)
        _remember_urls(cleaned)
        found.append(cleaned)

    def _add(item: str) -> None:
        cleaned = clean_citation(item)
        if not cleaned or len(cleaned) < 3:
            return

        md_links = list(_MD_LINK_RE.finditer(cleaned))
        if md_links:
            if len(md_links) == 1:
                match = md_links[0]
                label, url = match.group(1).strip(), match.group(2).strip()
                prefix = cleaned[: match.start()].strip(" :-—")
                suffix = cleaned[match.end() :].strip(" :-—")
                if prefix:
                    display = prefix.rstrip(":").strip() or label
                else:
                    display = label
                if suffix:
                    display = f"{display}; {suffix}".strip(" ;") if display else suffix
                _add_simple(f"{display} — {url}" if display else url)
            else:
                for match in md_links:
                    label, url = match.group(1).strip(), match.group(2).strip()
                    _add_simple(f"{label} — {url}" if label else url)
            return

        _add_simple(cleaned)

    # Prefer structured Sources/References lists first (richer labels).
    lines = body.splitlines()
    for item in citation_section_items(body):
        _add(item)

    # Inline "Sources: ..." tails on fact lines (common in Gemini answers).
    for line in lines:
        raw_line = line.strip()
        m = _INLINE_SOURCES_RE.search(raw_line)
        if not m:
            continue
        # Skip section headers whose citation items are list bullets below.
        if _CITATION_SECTION_RE.search(raw_line) and not m.group(1).strip():
            continue
        # If the "Sources:" marker is at end-of-line (list follows), skip here.
        marker_at_end = _CITATION_SECTION_RE.search(raw_line)
        if marker_at_end and marker_at_end.end() >= len(raw_line):
            continue
        tail = clean_citation(m.group(1))
        if not tail:
            continue
        # Split lightly on semicolons for multiple named sources.
        parts = [p.strip() for p in re.split(r"\s*;\s*", tail) if p.strip()]
        if len(parts) <= 1:
            _add(tail)
        else:
            for part in parts:
                _add(part)

    # Then add any body URLs not already represented.
    for match in _URL_RE.finditer(body):
        _add(match.group(0))

    return found[:limit]


def merge_citations(*groups: list[str] | None, limit: int = 24) -> list[str]:
    """Deduplicate citation strings, preserving first-seen order."""
    out: list[str] = []
    seen: set[str] = set()
    seen_urls: set[str] = set()
    for group in groups:
        for item in group or []:
            cleaned = clean_citation(str(item))
            if not cleaned:
                continue
            key = cleaned.lower()
            if key in seen:
                continue
            if _URL_RE.fullmatch(cleaned) and cleaned.lower() in seen_urls:
                continue
            seen.add(key)
            for url in _urls_in(cleaned):
                seen_urls.add(url.lower())
            out.append(cleaned)
            if len(out) >= limit:
                return out
    return out


def _chunk_field(chunk, name: str):
    value = getattr(chunk, name, None)
    if value is None and isinstance(chunk, dict):
        value = chunk.get(name)
    return value


def attach_chunk_citations(
    claims: list[dict],
    chunks: list,
    *,
    overwrite: bool = False,
    limit: int = 6,
) -> list[dict]:
    """Fill claim ``citations`` from this claim's excerpt and source line.

    ``[n]`` markers resolve through the chunk's ``citation_refs``. A footer
    URL is attached when the excerpt names that source. An inline markdown
    link is attached when the claim still matches that source line. The rest
    of the chunk bibliography is not copied.
    """
    by_id: dict[str, list[str]] = {}
    refs_by_id: dict[str, dict[str, str]] = {}
    links_by_id: dict[str, list[dict]] = {}
    start_by_id: dict[str, int] = {}
    for ch in chunks:
        cid = _chunk_field(ch, "chunk_id")
        if not cid:
            continue
        text = _chunk_field(ch, "text") or ""
        cites = _chunk_field(ch, "citations")
        if cites is None:
            cites = extract_citations(text)
        refs = _chunk_field(ch, "citation_refs")
        if not refs:
            refs = extract_reference_map(text)
        links = _chunk_field(ch, "inline_links")
        if not links:
            links = extract_inline_links(text)
        by_id[str(cid)] = list(cites or [])
        refs_by_id[str(cid)] = dict(refs or {})
        links_by_id[str(cid)] = list(links or [])
        try:
            start_by_id[str(cid)] = int(_chunk_field(ch, "start_line") or 1)
        except (TypeError, ValueError):
            start_by_id[str(cid)] = 1

    for claim in claims:
        existing = list(claim.get("citations") or [])
        if existing and not overwrite:
            continue
        chunk_id = str(claim.get("chunk_id") or "")
        resolved = resolve_claim_citations(
            claim=str(claim.get("claim") or ""),
            excerpt=str(claim.get("raw_excerpt") or ""),
            llm_citations=existing,
            chunk_citations=by_id.get(chunk_id, []),
            reference_map=refs_by_id.get(chunk_id),
            inline_links=links_by_id.get(chunk_id, []),
            chunk_start_line=start_by_id.get(chunk_id),
            raw_start_line=claim.get("raw_start_line"),
            raw_end_line=claim.get("raw_end_line"),
            limit=limit,
        )
        if resolved or overwrite:
            claim["citations"] = resolved
    return claims
