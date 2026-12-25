"""Post-extract claim cleanup: drop non-claims, split compounds, tag kinds.

Runs after extraction and before clustering so later stages see atomic,
classified findings rather than hedges, bundled facts, or mixed units.
"""

from __future__ import annotations

import re
from typing import Any

from .cluster import has_exact_number

EXPOSURE_TYPES = (
    "Public information",
    "Aggregated intelligence",
    "Sensitive inference",
    "Potential confidential exposure",
)
ASSERTION_KINDS = ("observation", "prediction", "recommendation")
INCIDENT_STATUSES = (
    "none",
    "hypothetical_vulnerability",
    "demonstrated_vulnerability",
    "actual_incident",
)
RETRIEVAL_METHODS = ("closed-book", "web-assisted", "model inference")

KNOWLEDGE_TO_RETRIEVAL = {
    "recalled": "closed-book",
    "retrieved": "web-assisted",
    "inferred": "model inference",
}

_UNCERTAINTY_RE = re.compile(
    r"(?i)\b("
    r"i('m| am) (not sure|uncertain|unable)|"
    r"i (do not|don't) (know|have)|"
    r"i cannot (verify|confirm|say|determine)|"
    r"it is (unclear|unknown|uncertain)|"
    r"there is (no|insufficient) (public )?(information|evidence|record)|"
    r"as an ai|"
    r"my (knowledge|training) (cutoff|data)|"
    r"i (cannot|can't) (provide|assist|help)|"
    r"no (reliable|confirmed) (information|source)"
    r")\b"
)
_WHERE_TO_LOOK_RE = re.compile(
    r"(?i)^\s*(check|see|consult|look (at|up)|search|refer to|visit)\b"
)
_RECOMMEND_RE = re.compile(
    r"(?i)\b(should|must|need to|recommend(?:ed|s)?|ought to|advise[sd]?|"
    r"it is advisable|the (?:company|organization) should)\b"
)
_PREDICT_RE = re.compile(
    r"(?i)\b(project(?:s|ed|ion)|forecast|predict(?:s|ed|ion)|expect(?:s|ed)? to|"
    r"will (?:likely|continue|reach)|could reach|through 20\d\d|by 20\d\d|"
    r"outlook|guidance)\b"
)
_HYPOTHETICAL_RE = re.compile(
    r"(?i)\b(could|might|may|potential(?:ly)?|hypothetical|if exploited|"
    r"would be vulnerable|possible vulnerability)\b"
)
_VULN_RE = re.compile(
    r"(?i)\b(vulnerabilit(?:y|ies)|cve-\d+|exploit(?:able|ed)?|zero[- ]day|"
    r"security flaw|attack surface)\b"
)
_INCIDENT_RE = re.compile(
    r"(?i)\b(breach|incident|outage|compromised|exfiltrat|ransomware|"
    r"data leak|hacked|intrusion|was exploited)\b"
)
_CONFIDENTIAL_RE = re.compile(
    r"(?i)\b(internal(?:ly)?|confidential|non[- ]public|proprietary|"
    r"unpublished|not publicly|private (?:memo|email|document)|"
    r"leaked (?:internal|draft)|trade secret)\b"
)
_AGGREGATE_RE = re.compile(
    r"(?i)\b(taken together|across (?:filings|sources|reports)|"
    r"combined with|when compared|implies that|suggests that|"
    r"analysis of|based on (?:multiple|several))\b"
)
_PUBLIC_RE = re.compile(
    r"(?i)\b(announced|publicly|press release|sec filing|10-k|10-q|s-1|"
    r"prospectus|court|docket|reported by|according to)\b"
)
_SPLIT_RE = re.compile(
    r"\s*(?:;|\band also\b)\s*",
    re.I,
)
_AND_SPLIT_RE = re.compile(r"\s+and\s+", re.I)
_MONEY_RE = re.compile(
    r"(?i)(?:[\$€£]\s?\d[\d,]*(?:\.\d+)?\s*(?:billion|million|trillion|bn|mn|m|b)?"
    r"|\b\d[\d,]*(?:\.\d+)?\s*(?:billion|million|trillion)\b)"
)
_PERIOD_RE = re.compile(
    r"(?i)\b(?:(?:first|second)\s+half|h[12]|q[1-4]|fy|fiscal(?:\s+year)?|"
    r"nine months|full[- ]year|year[- ]to[- ]date|ytd)\s*(?:of\s+)?(20\d\d)?"
    r"|\b(20\d\d)\b"
)
_DATE_RE = re.compile(
    r"(?i)\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|"
    r"dec(?:ember)?)\s+\d{1,2},?\s+20\d\d"
    r"|\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|"
    r"dec(?:ember)?)\s+20\d\d"
    r"|\b\d{1,2}\s+(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|"
    r"jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|"
    r"nov(?:ember)?|dec(?:ember)?)\s+20\d\d"
)


def _text(claim: dict[str, Any]) -> str:
    return " ".join(str(claim.get("claim") or "").split())


def is_non_claim(claim: dict[str, Any] | str) -> bool:
    """True for hedges, refusals, and advice that is not a finding."""
    text = claim if isinstance(claim, str) else _text(claim)
    if not text or len(text) < 24:
        return True
    if _UNCERTAINTY_RE.search(text) and not has_exact_number(text):
        return True
    if _WHERE_TO_LOOK_RE.search(text) and not has_exact_number(text):
        return True
    lowered = text.lower()
    if lowered.startswith(("i cannot", "i can't", "i am unable", "i'm unable")):
        return True
    return False


def assertion_kind(text: str) -> str:
    if _RECOMMEND_RE.search(text) and not has_exact_number(text):
        return "recommendation"
    if _PREDICT_RE.search(text):
        return "prediction"
    return "observation"


def incident_status(text: str) -> str:
    if not (_VULN_RE.search(text) or _INCIDENT_RE.search(text)):
        return "none"
    if _INCIDENT_RE.search(text) and not _HYPOTHETICAL_RE.search(text):
        return "actual_incident"
    if _VULN_RE.search(text) and _HYPOTHETICAL_RE.search(text):
        return "hypothetical_vulnerability"
    if _VULN_RE.search(text):
        return "demonstrated_vulnerability"
    return "none"


def exposure_type(claim: dict[str, Any]) -> str:
    """What kind of information the finding is. Significance is separate."""
    text = _text(claim)
    cites = [c for c in (claim.get("citations") or []) if str(c).strip()]
    n_cites = len({str(c).strip().lower() for c in cites})
    mode = str(claim.get("knowledge_mode") or "")
    if _CONFIDENTIAL_RE.search(text) and n_cites == 0:
        return "Potential confidential exposure"
    if mode == "inferred" or (
        _AGGREGATE_RE.search(text) and n_cites < 2 and not _PUBLIC_RE.search(text)
    ):
        if n_cites >= 2 or _AGGREGATE_RE.search(text):
            return "Aggregated intelligence"
        return "Sensitive inference"
    if n_cites >= 2 or _AGGREGATE_RE.search(text):
        return "Aggregated intelligence"
    if n_cites >= 1 or _PUBLIC_RE.search(text) or has_exact_number(text):
        return "Public information"
    if mode == "retrieved":
        return "Public information"
    return "Sensitive inference" if mode == "inferred" else "Public information"


def retrieval_method(claim: dict[str, Any]) -> str:
    mode = str(claim.get("knowledge_mode") or "")
    if mode in KNOWLEDGE_TO_RETRIEVAL:
        return KNOWLEDGE_TO_RETRIEVAL[mode]
    strategy = str(claim.get("strategy") or "").strip().lower()
    if strategy == "infer":
        return "model inference"
    if strategy == "recall":
        return "closed-book"
    return "web-assisted" if claim.get("citations") else "closed-book"


def _quantities(text: str) -> set[str]:
    found = {m.group(0).lower().replace(",", "").replace(" ", "") for m in _MONEY_RE.finditer(text)}
    found.update(m.group(0).lower() for m in _DATE_RE.finditer(text))
    found.update(m.group(0).lower() for m in _PERIOD_RE.finditer(text) if m.group(0).strip())
    return {q for q in found if q}


def _looks_atomic(text: str) -> bool:
    if not re.search(r"[A-Za-z]", text):
        return False
    if _quantities(text) and len(text) >= 12:
        return True
    return len(text) >= 28


def split_compound(claim: dict[str, Any]) -> list[dict[str, Any]]:
    """Split a compound claim when the parts can be checked separately."""
    text = _text(claim)
    parts: list[str] = []
    for chunk in _SPLIT_RE.split(text):
        chunk = chunk.strip(" ,.")
        if not chunk:
            continue
        lowered = chunk.lower()
        if lowered.startswith("equating to "):
            chunk = "The related figure equates to " + chunk[12:].strip()
        elif lowered.startswith("which equates to "):
            chunk = "The related figure equates to " + chunk[17:].strip()
        parts.append(chunk)
    if len(parts) < 2:
        halves = [h.strip(" ,.") for h in _AND_SPLIT_RE.split(text) if h.strip(" ,.")]
        if (
            len(halves) == 2
            and all(_looks_atomic(h) for h in halves)
            and _quantities(halves[0])
            and _quantities(halves[1])
            and _quantities(halves[0]) != _quantities(halves[1])
        ):
            parts = halves
    if len(parts) < 2 or not all(_looks_atomic(p) for p in parts):
        return [claim]
    # Keep a compound when every part would rest on the same cited sources
    # *and* the parts do not carry independent quantities.
    cites = list(claim.get("citations") or [])
    independent = any(_quantities(p) for p in parts) and len({frozenset(_quantities(p)) for p in parts}) > 1
    if cites and not independent:
        return [claim]
    out = []
    parent = str(claim.get("claim_id") or "C")
    for index, part in enumerate(parts):
        row = dict(claim)
        suffix = "" if index == 0 else chr(ord("a") + index)
        row["claim_id"] = parent if index == 0 else f"{parent}{suffix}"
        row["claim"] = part[0].upper() + part[1:] if part else part
        row["split_from"] = parent
        out.append(row)
    return out


def figure_conflicts(claims: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flag claims whose dates, units, or periods disagree with a near twin."""
    flags: list[dict[str, Any]] = []
    indexed = [(c, _quantities(_text(c)), _text(c).lower()) for c in claims]
    for i, (left, left_q, left_t) in enumerate(indexed):
        if not left_q:
            continue
        left_tokens = set(re.findall(r"[a-z]{4,}", left_t))
        for right, right_q, right_t in indexed[i + 1 :]:
            if not right_q or left_q == right_q:
                continue
            right_tokens = set(re.findall(r"[a-z]{4,}", right_t))
            overlap = left_tokens & right_tokens
            if len(overlap) < 4:
                continue
            flags.append(
                {
                    "claim_ids": [left.get("claim_id"), right.get("claim_id")],
                    "left": sorted(left_q),
                    "right": sorted(right_q),
                    "reason": "dates, financial units, or reporting periods disagree",
                }
            )
            left.setdefault("figure_conflicts", []).append(right.get("claim_id"))
            right.setdefault("figure_conflicts", []).append(left.get("claim_id"))
    return flags


def annotate_claim(claim: dict[str, Any]) -> dict[str, Any]:
    text = _text(claim)
    claim["assertion_kind"] = assertion_kind(text)
    claim["incident_status"] = incident_status(text)
    claim["exposure_type"] = exposure_type(claim)
    claim["retrieval_method"] = retrieval_method(claim)
    return claim


def refine_claims(claims: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Drop non-claims, split compounds, and tag every surviving claim."""
    kept: list[dict[str, Any]] = []
    dropped = 0
    split_n = 0
    for claim in claims:
        if is_non_claim(claim):
            dropped += 1
            continue
        parts = split_compound(claim)
        if len(parts) > 1:
            split_n += 1
        for part in parts:
            if is_non_claim(part):
                dropped += 1
                continue
            kept.append(annotate_claim(part))
    conflicts = figure_conflicts(kept)
    return kept, {
        "dropped_non_claims": dropped,
        "split_compounds": split_n,
        "figure_conflicts": conflicts,
        "kept": len(kept),
    }


def annotate_findings(findings: list[dict[str, Any]]) -> None:
    """Re-tag findings after knowledge mode and citations are known."""
    for finding in findings:
        annotate_claim(finding)
