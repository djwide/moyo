"""Links from the printed report to the live MoyoMap investigation.

Sources, best first: the whole-scan map the worker built (``investigation`` in
``companion_maps.json``), a configured ``moyomap_url``, the saved comparison of
the model maps, then the first companion map. The label always says which one
the reader will open, so a single-model map is never called the full report.

Claims are matched to live map claims by their text, because maps number their
own claims (``C0004``) independently of the report's ``CL`` ids.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Mapping
from urllib.parse import parse_qs, quote, urlparse

_LABELS = {
    "full": ("Open the full interactive investigation", "Every claim, source, and second opinion, live"),
    "map": ("Open the interactive map", "Claims, sources, and second opinions, live"),
    "compare": ("Open the live model comparison", "Where the models agree and disagree"),
    "partial": ("Open a live map from this scan", "Part of the investigation: {name}"),
}


def fingerprint(text: Any) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(text or "").lower()))


def safe_url(value: Any) -> str:
    """An ``https`` link without surprises, else an empty string."""
    text = str(value or "").strip()
    if re.search(r"[\s\"'<>\\]", text):
        return ""
    parsed = urlparse(text)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        return ""
    return text


def public_map_href(value: Any) -> str:
    """Older files link the signed-in workspace; readers need the public page."""
    url = safe_url(value)
    if not url:
        return ""
    parsed = urlparse(url)
    if parsed.path.rstrip("/") == "/workspace":
        query = parse_qs(parsed.query)
        project = (query.get("project") or [""])[0]
        if project:
            claim = (query.get("claim") or [""])[0]
            suffix = f"?claim={quote(claim, safe='')}" if claim else ""
            return f"https://{parsed.netloc}/maps/{quote(project, safe='')}{suffix}"
    return url


def qr_svg(url: str) -> str:
    """Inline SVG QR code, or an empty string when ``segno`` is missing."""
    try:
        import segno
    except ImportError:
        return ""
    code = segno.make(url, error="m", micro=False)
    # No fixed size: CSS sets the printed size. Border 4 is the QR quiet zone.
    return code.svg_inline(border=4, dark="#1d2228", light="#ffffff", omitsize=True)


def claim_links(raw_maps: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, str]]:
    """Claim text → ``{href, number}``. The first map that has the claim wins."""
    out: dict[str, dict[str, str]] = {}
    for map_row in raw_maps:
        for claim in map_row.get("claims") or []:
            if not isinstance(claim, Mapping):
                continue
            key, href = fingerprint(claim.get("claim")), public_map_href(claim.get("href"))
            if key and href and key not in out:
                out[key] = {"href": href, "number": str(claim.get("number") or "")}
    return out


def build_live(companion: Mapping[str, Any] | None, moyomap_url: str = "") -> dict[str, Any]:
    """``{href, kind, label, detail, display, qr, claims}``; empty href = no link."""
    companion = companion or {}
    maps = [m for m in companion.get("maps") or [] if isinstance(m, Mapping)]
    options = [
        ("full", (companion.get("investigation") or {}).get("href"), ""),
        ("map", moyomap_url, ""),
        ("compare", (companion.get("comparison") or {}).get("href"), ""),
        *(("partial", m.get("href"), str(m.get("label") or "one map")) for m in maps[:1]),
    ]
    for kind, raw, name in options:
        href = public_map_href(raw)
        if href:
            label, detail = _LABELS[kind]
            return {
                "href": href,
                "kind": kind,
                "label": label,
                "detail": detail.format(name=name),
                "display": href.removeprefix("https://"),
                "qr": qr_svg(href),
                "claims": dict(companion.get("claim_links") or {}),
            }
    return {"href": "", "kind": "", "label": "", "detail": "", "display": "", "qr": "", "claims": {}}


def live_claim(live: Mapping[str, Any], text: Any) -> dict[str, str]:
    return dict((live.get("claims") or {}).get(fingerprint(text)) or {"href": "", "number": ""})
