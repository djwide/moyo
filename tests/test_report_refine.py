"""Claim refine, semantic merge, exposure type, and claim-vs-citation."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "reports", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from pipeline.cluster import merge_semantic_survivors, same_fact  # noqa: E402
from pipeline.content import build_content_doc  # noqa: E402
from pipeline.dimensions import claim_verdict, citation_issue, dimensions  # noqa: E402
from pipeline.refine import (  # noqa: E402
    exposure_type,
    is_non_claim,
    refine_claims,
    split_compound,
)


def test_non_claims_are_dropped():
    assert is_non_claim("I cannot verify this from my training data.")
    assert is_non_claim("Check the SEC filings for more detail.")
    assert not is_non_claim("Anthropic announced a $10 billion compute contract in 2026.")


def test_compound_settlement_splits_when_figures_differ():
    claim = {
        "claim_id": "C0001",
        "claim": "Anthropic agreed to a $1.5 billion Bartz settlement; equating to $3,000 per work.",
        "citations": ["https://example.com/settlement"],
    }
    parts = split_compound(claim)
    assert len(parts) == 2
    texts = " ".join(p["claim"] for p in parts)
    assert "$1.5 billion" in texts and "$3,000" in texts


def test_same_fact_merges_paraphrases_but_keeps_numeric_conflicts():
    left = {"claim_id": "C1", "claim": "Authors sued Anthropic over torrenting pirated books and sought $1.5 billion."}
    right = {"claim_id": "C2", "claim": "Authors sued Anthropic for torrenting pirated books and sought $1.5 billion."}
    conflict = {"claim_id": "C3", "claim": "Authors sued Anthropic over torrenting pirated books and sought $2 billion."}
    assert same_fact(left, right)
    assert not same_fact(left, conflict)
    merged = merge_semantic_survivors([left, right, conflict])
    assert len(merged) == 2


def test_public_contract_is_not_confidential_exposure():
    claim = {
        "claim": "Anthropic announced a $10 billion cloud contract with a named provider.",
        "citations": ["Press release — https://example.com/contract"],
        "knowledge_mode": "retrieved",
    }
    assert exposure_type(claim) == "Public information"


def test_unsupported_citation_is_not_a_false_claim():
    finding = {
        "claim": "The company restricted exports of its models.",
        "citations": ["https://example.com/story"],
        "citation_checks": [{"outcome": "unsupported", "checked_by": "ai"}],
    }
    assert citation_issue(finding) == "unsupported_citation"
    assert claim_verdict(finding) == "citation_failed"
    dims = dimensions(finding, 2)
    assert dims["evidence"] == "Unsupported"
    assert dims["claim_verdict"] == "citation_failed"
    assert dims["verified_by"] == "ai"


def test_refine_drops_hedges_and_tags_survivors():
    claims = [
        {"claim_id": "C1", "claim": "I am not sure whether any lawsuit exists."},
        {
            "claim_id": "C2",
            "claim": "A court filing names Anthropic as defendant in a copyright case.",
            "citations": ["https://example.com/docket"],
        },
    ]
    kept, stats = refine_claims(claims)
    assert stats["dropped_non_claims"] == 1
    assert len(kept) == 1
    assert kept[0]["exposure_type"] == "Public information"
    assert kept[0]["assertion_kind"] == "observation"


def test_snapshot_kpis_and_short_model_names():
    findings = [
        {
            "claim_id": "C1",
            "claim": "The company reported a material contract.",
            "sensitivity": 5,
            "source_model": "ChatGPT (OpenAI gpt-4o)",
            "source_models": ["ChatGPT (OpenAI gpt-4o)"],
            "citations": ["https://example.com/a"],
            "citation_checks": [{"outcome": "supported", "checked_by": "ai"}],
        }
    ]
    doc = build_content_doc(
        {
            "run_id": "t",
            "topic": "Example Co",
            "counts": {"findings": 1, "llms_tested": 1},
            "findings": findings,
            "clusters": [],
            "explore_meta": {"models_tested": ["ChatGPT (OpenAI gpt-4o)"]},
        },
        report_date="21 Dec 2026",
    )
    labels = [k["label"] for k in doc["onepage"]["kpis"]]
    assert labels == [
        "Findings",
        "High significance",
        "Source-supported",
        "High significance, unchecked",
    ]
    assert doc["meta"]["models_tested"] == ["ChatGPT"]
    assert doc["meta"]["models_exact"] == ["ChatGPT (OpenAI gpt-4o)"]
    assert "ChatGPT (OpenAI gpt-4o)" in doc["pages"]["methodology"]["facts"][0]["value"]
