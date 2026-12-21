"""Specific verification tasks, grouped by investigation area.

"Verify the cited sources" is not a plan. Each finding is mapped to an
investigation area (litigation, financial liabilities, regulatory orders, …)
by keyword rules over its claim and category, and each area carries a concrete
task: which primary record to obtain and what to reconcile against it.

Tasks are also exported as ``verification-tasks.json`` keyed by claim id (and
MoyoMap node id when known) so they can be flagged for investigation in
MoyoMap.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Iterable

from .provenance import research_significance

# (key, area, recommended investigation, pattern). First match wins, so the
# narrower areas come before broader ones.
AREAS: tuple[tuple[str, str, str, str], ...] = (
    (
        "litigation",
        "Litigation",
        "Obtain the actual court filings, docket entries, and settlement documents; "
        "confirm parties, amounts, rulings, and dates against the record.",
        r"lawsuit|litigation|\bsued\b|\bsuit\b|court|settle(?:d|ment)|complaint|plaintiff|"
        r"defendant|class action|\bjudge\b|verdict|damages|\bv\.\s|infring|copyright",
    ),
    (
        "regulatory",
        "Regulatory restrictions",
        "Verify the applicable government orders, agency actions, and judicial decisions; "
        "obtain the order text and check its scope, effective date, and appeal status.",
        r"regulat|government|agency|department of|commerce|export control|sanction|\bban(?:ned)?\b|"
        r"designat|executive order|pentagon|\bdod\b|ftc|\bsec\b investigation|antitrust|"
        r"compliance|license|investigation|subpoena|congress|ethics",
    ),
    (
        "misconduct",
        "Misconduct and allegations",
        "Locate the primary record of the allegation (complaint, indictment, regulator finding, "
        "sworn testimony) and the subject's response or the outcome.",
        r"fraud|mislead|misled|deceiv|conceal|cover[- ]?up|whistleblow|falsif|manipulat|"
        r"allegation|alleged|accus|kickback|brib|secret(?:ly)?|covert",
    ),
    (
        "infrastructure",
        "Infrastructure commitments",
        "Examine the contractual payment obligations and cancellation provisions behind the "
        "commitment; match amounts and counterparties to filed agreements or disclosures.",
        r"data ?cent(?:er|re)|campus|compute|capacity|gigawatt|\bgw\b|purchase commitment|"
        r"construction|cloud agreement|chips?\b|gpu|nvidia|tpu|infrastructure|lease commitment",
    ),
    (
        "liabilities",
        "Financial liabilities",
        "Reconcile the reported liabilities with the primary financial statements and notes "
        "(balance sheet, commitments and contingencies, debt schedules).",
        r"liabilit|debt|borrow|loan|deficit|net loss|obligation|off-balance|convertible|"
        r"credit facility|bond|cash burn|free cash flow|default|impair",
    ),
    (
        "forecasts",
        "Unsupported forecasts",
        "Identify the original forecasting source and its assumptions; separate the "
        "forecaster's estimate from reported results.",
        r"project(?:s|ed|ion)|forecast|predict|expect(?:s|ed)? to|estimat|analysts?|"
        r"outlook|guidance|could reach|through 20\d\d|by 20\d\d|will (?:likely|continue)",
    ),
    (
        "revenue",
        "Revenue and performance",
        "Tie revenue, margin, and growth figures to audited filings or company-reported "
        "results; record the period and the basis (GAAP, run-rate, annualized).",
        r"revenue|run[- ]rate|margin|profit|earnings|\barr\b|sales|income|ebitda|growth",
    ),
    (
        "funding",
        "Funding, valuation, and ownership",
        "Confirm round terms, valuation, and ownership in primary records (filings, "
        "offering documents, investor announcements).",
        r"valuation|raised|funding|series [a-z]\b|invest(?:ment|or)|stake|shares|ipo|"
        r"offering|equity|ownership|acquisi",
    ),
    (
        "security",
        "Security and safety incidents",
        "Locate the incident disclosure, advisory, or primary report; confirm scope, "
        "dates, and remediation from the organization or an authority.",
        r"breach|leak|exfiltrat|vulnerab|hack|incident|outage|safety|misuse|shutdown|"
        r"blackmail|jailbreak|exploit",
    ),
    (
        "governance",
        "Leadership and governance",
        "Check governance filings, proxy statements, and official announcements for the "
        "named people, roles, and dates.",
        r"\bceo\b|founder|board|executive|director|resign|appoint|governance|chair",
    ),
    (
        "commercial",
        "Commercial relationships",
        "Confirm the relationship and its terms with the counterparty's own announcement, "
        "filings, or the agreement itself.",
        r"partner|customer|client|contract|\bdeal\b|agreement|alliance|supplier|vendor|retail",
    ),
    (
        "product",
        "Product and technology claims",
        "Obtain product documentation, inspection or audit reports, or independent test results, "
        "and compare them with the claim.",
        r"product|device|technolog|platform|\btests?\b|testing|\blab\b|laborator|accuracy|"
        r"quality|feature|prototype|analy[sz]er|model release|software|hardware",
    ),
    (
        "personal",
        "Personal and biographical records",
        "Match the detail against public records (property, court, corporate registry, "
        "official biographies) before repeating it.",
        r"\bborn\b|address|family|spouse|married|education|degree|resid|home",
    ),
)
GENERAL = (
    "general",
    "Other matters",
    "Locate a primary record that states the claim directly, not only the topic.",
)

_COMPILED = [(key, area, task, re.compile(pattern, re.I)) for key, area, task, pattern in AREAS]
_AREA_BY_KEY = {key: (key, area, task) for key, area, task, _ in AREAS} | {GENERAL[0]: GENERAL}
_AMOUNT_RE = re.compile(r"[$€£]\s?\d[\d,.]*\s*(?:billion|million|thousand|bn|m|b|k)?|\d[\d,.]*\s*%", re.I)


def classify_area(finding: dict[str, Any]) -> str:
    text = " ".join(
        str(finding.get(key) or "") for key in ("claim", "category", "summary")
    ).replace("_", " ")
    for key, _area, _task, pattern in _COMPILED:
        if pattern.search(text):
            return key
    return GENERAL[0]


def area_label(key: str) -> str:
    return _AREA_BY_KEY.get(key, GENERAL)[1]


def area_task(key: str) -> str:
    return _AREA_BY_KEY.get(key, GENERAL)[2]


def _specific(finding: dict[str, Any]) -> str:
    amounts = list(dict.fromkeys(m.group(0).strip() for m in _AMOUNT_RE.finditer(str(finding.get("claim") or ""))))
    return ", ".join(amounts[:2])


def verification_action(finding: dict[str, Any]) -> str:
    """One specific next step for one finding, shaped by its evidence level."""
    key = classify_area(finding)
    dims = finding.get("dimensions") or {}
    evidence = dims.get("evidence") or "Unchecked"
    figures = _specific(finding)
    record = {
        "litigation": "the court filing or settlement document",
        "regulatory": "the government order or decision",
        "infrastructure": "the contract or filed agreement",
        "liabilities": "the financial statements and notes",
        "forecasts": "the original forecast and its assumptions",
        "revenue": "the reported results for the stated period",
        "funding": "the offering document or investor announcement",
        "security": "the incident disclosure or advisory",
        "governance": "the governance filing or official announcement",
        "personal": "the public record",
    }.get(key, "a primary record")
    target = f" for {figures}" if figures else ""
    if evidence == "Supported":
        return f"Cited source states the claim. Confirm it against {record}{target} before relying on it."
    if evidence == "Partial":
        return f"Cited source covers part of the claim. Find {record} that states the rest{target}."
    if evidence == "Unsupported":
        return f"Cited source did not support the claim. Find {record}{target} or drop the claim."
    if dims.get("source_cited"):
        return f"Open the cited source, then confirm against {record}{target}."
    return f"No source cited. Locate {record}{target} before treating this as fact."


def missing_evidence(finding: dict[str, Any]) -> str:
    """Plain statement of what the evidence does not yet establish."""
    dims = finding.get("dimensions") or {}
    evidence = dims.get("evidence") or "Unchecked"
    agree = int(dims.get("agreement") or 1)
    parts = []
    if evidence == "Supported":
        parts.append("A cited page states the claim, but no primary record has been reviewed")
    elif evidence == "Partial":
        parts.append("The cited page supports only part of the claim")
    elif evidence == "Unsupported":
        parts.append("The cited page does not state the claim")
    elif dims.get("source_cited"):
        parts.append("The cited source has not been opened and judged")
    else:
        parts.append("No source was cited")
    if agree < 2:
        parts.append("only one model returned it")
    if dims.get("contested"):
        parts.append("models disagree on a material point")
    text = "; ".join(parts)
    return text[0].upper() + text[1:] + "."


def build_tasks(
    findings: Iterable[dict[str, Any]],
    *,
    max_claims_per_task: int = 6,
    min_significance: str = "High",
) -> list[dict[str, Any]]:
    """Group high-significance findings by area into investigation tasks."""
    keep = {"High"} if min_significance == "High" else {"High", "Medium"}
    groups: dict[str, list[dict[str, Any]]] = {}
    for finding in findings:
        if research_significance(finding) not in keep:
            continue
        groups.setdefault(classify_area(finding), []).append(finding)
    tasks = []
    for key, members in groups.items():
        evidence = Counter((m.get("dimensions") or {}).get("evidence") or "Unchecked" for m in members)
        claims = [
            {
                "id": str(m.get("present_id") or m.get("cluster_id") or m.get("claim_id") or ""),
                "claim_id": str(m.get("claim_id") or ""),
                "moyomap_node_id": m.get("moyomap_node_id") or None,
                "claim": str(m.get("claim") or ""),
                "evidence": (m.get("dimensions") or {}).get("evidence") or "Unchecked",
                "action": verification_action(m),
            }
            for m in members[:max_claims_per_task]
        ]
        tasks.append(
            {
                "key": key,
                "area": area_label(key),
                "investigation": area_task(key),
                "count": len(members),
                "evidence": dict(evidence),
                "open": sum(v for k, v in evidence.items() if k != "Supported"),
                "claims": claims,
                "status": "open",
            }
        )
    tasks.sort(key=lambda t: (t["key"] == GENERAL[0], -t["open"], -t["count"]))
    return tasks
