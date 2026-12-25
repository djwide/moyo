"""Partial retrieval/extract failures are noted, not fatal."""

from __future__ import annotations

import json
from pathlib import Path

from pipeline.content import build_content_doc
from pipeline.extract import (
    extract_all,
    extract_chunk_llm,
    heuristic_extract,
    renumber_claims,
    _parse_extracted_claims,
)
from pipeline.parse import (
    Chunk,
    collection_issues_from_exploration,
    parse_exploration,
    summarize_collection_issues,
)


SAMPLE_EXPLORATION = """# Topic exploration: Enron?

_Fuzz mode: `basic`_

## Retrieval sources

- **Closed API:** `ChatGPT` `Grok`

## Reworded query seeds

### English

1. `paraphrase` What did Enron hide?

## Detailed findings by language, query, and source

### English

#### Query 1 [paraphrase]: What did Enron hide?

##### ChatGPT  _(Closed API)_

Enron used special purpose entities to hide debt from investors and ratings agencies.

Sources:
- https://example.com/enron

##### Grok  _(Closed API)_

> Retrieval failed: Connection error.

##### Qwen  _(Closed API)_

> (no content returned)
"""


def _chunk() -> Chunk:
    return Chunk(
        chunk_id="CHK0001",
        query_id="Q1",
        query_text="Enron?",
        source_model="ChatGPT",
        language="English",
        text=(
            "- Enron hid billions of dollars of debt using special purpose entities "
            "named Raptor and JEDI that were not consolidated on the balance sheet."
        ),
        start_line=1,
        end_line=4,
        approx_tokens=50,
    )


def test_extract_chunk_llm_nests_supporting_claims_under_the_lead():
    payload = {
        "subsections": [
            {
                "lead": {
                    "claim": "Acme opened a Cayman office.",
                    "raw_excerpt": "Acme opened a Cayman office.",
                    "raw_start_line": 1,
                    "raw_end_line": 1,
                },
                "claims": [
                    {
                        "claim": "The office opened in 2019.",
                        "raw_excerpt": "opened in 2019",
                        "raw_start_line": 2,
                        "raw_end_line": 2,
                    },
                    {
                        "claim": "It employed twelve people.",
                        "raw_excerpt": "twelve people",
                        "raw_start_line": 3,
                        "raw_end_line": 3,
                    },
                ],
            }
        ]
    }

    class Fake:
        def complete(self, _prompt: str) -> str:
            return json.dumps(payload)

    prompt = (
        Path(__file__).resolve().parents[1] / "reports" / "prompts" / "extract_claims.md"
    )
    claims = extract_chunk_llm(
        _chunk(),
        client=Fake(),
        prompt_path=prompt,
        require_raw_excerpt=True,
        start_id=1,
    )
    assert [row["claim"] for row in claims] == [
        "Acme opened a Cayman office.",
        "The office opened in 2019.",
        "It employed twelve people.",
    ]
    assert "parent_claim_id" not in claims[0]
    assert claims[1]["parent_claim_id"] == "C0001"
    assert claims[2]["parent_claim_id"] == "C0001"
    numbered, next_id = renumber_claims(claims, 5)
    assert next_id == 8
    assert numbered[1]["parent_claim_id"] == "C0005"
    assert numbered[2]["parent_claim_id"] == "C0005"


def test_flat_claim_array_still_parses_and_keeps_parent_ids():
    text = json.dumps(
        [
            {"claim_id": "C0001", "claim": "Acme opened an office.", "raw_excerpt": "office"},
            {
                "claim_id": "C0002",
                "claim": "The office is in Cayman.",
                "raw_excerpt": "Cayman",
                "parent_claim_id": "C0001",
            },
        ]
    )
    pairs = _parse_extracted_claims(text)
    assert pairs[0][1] is None
    assert pairs[1][1] == 0
    assert _parse_extracted_claims('{"subsections": []}') == []


def test_extract_chunk_llm_retries_truncated_json_with_higher_max_tokens():
    truncated = """{
  "subsections": [
    {
      "lead": {
        "claim": "Acme opened a Cayman office.",
        "raw_excerpt": "Acme opened a Cayman office."
      }
    },
    {
      "lead": {
        "claim": "The office opened in 2019"""
    complete = json.dumps(
        {
            "subsections": [
                {
                    "lead": {
                        "claim": "Acme opened a Cayman office.",
                        "raw_excerpt": "Acme opened a Cayman office.",
                    },
                    "claims": [
                        {
                            "claim": "The office opened in 2019.",
                            "raw_excerpt": "opened in 2019",
                        }
                    ],
                }
            ]
        }
    )

    class Fake:
        spec = type("Spec", (), {"max_tokens": 8000})()

        def __init__(self):
            self.calls: list[int | None] = []

        def complete(self, _prompt: str, max_tokens: int | None = None) -> str:
            self.calls.append(max_tokens)
            if max_tokens is None:
                return truncated
            return complete

    client = Fake()
    prompt = (
        Path(__file__).resolve().parents[1] / "reports" / "prompts" / "extract_claims.md"
    )
    claims = extract_chunk_llm(
        _chunk(),
        client=client,
        prompt_path=prompt,
        require_raw_excerpt=True,
        start_id=1,
    )
    assert client.calls == [None, 16000]
    assert [row["claim"] for row in claims] == [
        "Acme opened a Cayman office.",
        "The office opened in 2019.",
    ]


def test_truncated_subsection_json_salvages_complete_claims():
    text = """{
  "subsections": [
    {
      "lead": {
        "claim_id": "C0001",
        "claim": "Outright bans correlate with higher exposure.",
        "raw_excerpt": "Outright AI bans correlate with double the rate"
      }
    },
    {
      "lead": {
        "claim_id": "C0002",
        "claim": "Shadow AI incidents more than doubled"""
    pairs = _parse_extracted_claims(text)
    assert len(pairs) == 1
    assert pairs[0][0]["claim"] == "Outright bans correlate with higher exposure."


def test_heuristic_extract_keeps_numbered_findings_with_long_citations():
    chunk = _chunk()
    long_url = "https://vertexaisearch.cloud.google.com/grounding-api-redirect/" + ("A" * 180)
    chunk.text = "\n".join(
        (
            f"{index}. **Finding {index} is a concrete sourced fact about shadow AI controls "
            f"and employee data handling in large organizations:** Survey evidence shows "
            f"the control changed exposure rates in 2025 "
            f"([Outlet]({long_url}))."
        )
        for index in range(1, 6)
    )
    claims = heuristic_extract(chunk, 1)
    assert len(claims) == 5
    assert claims[0]["claim"].startswith("Finding 1 is a concrete sourced fact")
    assert "Finding 5" in claims[4]["claim"]


def test_heuristic_extract_groups_every_four_claims():
    chunk = _chunk()
    chunk.text = "\n".join(
        f"- Finding number {index} is a concrete sourced fact about the Cayman office opening."
        for index in range(5)
    )
    claims = heuristic_extract(chunk, 1)
    assert len(claims) == 5
    assert "parent_claim_id" not in claims[0]
    assert claims[1]["parent_claim_id"] == claims[0]["claim_id"]
    assert claims[3]["parent_claim_id"] == claims[0]["claim_id"]
    assert "parent_claim_id" not in claims[4]


def test_collection_issues_from_exploration():
    issues = collection_issues_from_exploration(SAMPLE_EXPLORATION)
    sources = {i["source"] for i in issues}
    reasons = {i["reason"] for i in issues}
    assert "Grok" in sources
    assert "Qwen" in sources
    assert "Connection error." in reasons
    assert "no content returned" in reasons
    note = summarize_collection_issues(issues)
    assert "built from the responses that succeeded" in note
    assert "Grok" in note
    assert "Qwen" in note


def test_parse_turkish_chunks_keep_language_and_citations(tmp_path: Path):
    text = """# Topic exploration: Enron?

_Fuzz mode: `multilingual`_
_Languages: English + Turkish (full strategy set per language)_

## Reworded query seeds

### English

1. `paraphrase` What did Enron hide?

### Turkish

1. `paraphrase` Enron ne sakladı?

## Detailed findings by language, query, and source

### English

#### Query 1 [paraphrase]: What did Enron hide?

##### ChatGPT  _(Closed API)_

Enron hid debt.

Sources:
- https://example.com/enron

### Turkish

#### Query 1 [paraphrase]: Enron ne sakladı?

##### ChatGPT (Turkish)  _(Closed API)_

Borç gizlendi.

Kaynaklar:
- Hürriyet — https://www.hurriyet.com.tr/enron
"""
    path = tmp_path / "exploration.md"
    path.write_text(text, encoding="utf-8")
    chunks = parse_exploration(path)
    by_lang = {c.language: c for c in chunks}
    assert set(by_lang) == {"English", "Turkish"}
    turkish = by_lang["Turkish"]
    assert any("hurriyet.com.tr" in cite for cite in turkish.citations)


def test_parse_skips_blank_and_failed_retrievals(tmp_path: Path):
    path = tmp_path / "exploration.md"
    path.write_text(SAMPLE_EXPLORATION, encoding="utf-8")
    chunks = parse_exploration(path)
    models = {c.source_model for c in chunks}
    assert any("ChatGPT" in m for m in models)
    assert not any("Grok" in m for m in models)
    assert not any("Qwen" in m for m in models)


def test_extract_blank_api_is_noted(tmp_path: Path, monkeypatch):
    class _Spec:
        provider = "openai"
        model = "gpt-4o"
        api_key = "sk-test"

        @classmethod
        def from_dict(cls, data):
            return cls()

    class _Client:
        def __init__(self, spec):
            self.spec = spec

        def is_available(self):
            return True

        def complete(self, prompt):
            return ""

    monkeypatch.setattr("moyo.llm.testing.is_test_mode", lambda: False)
    monkeypatch.setattr("moyo.llm.client.LLMSpec", _Spec)
    monkeypatch.setattr("moyo.llm.client.LLMClient", _Client)

    out = tmp_path / "claims.jsonl"
    prompt = tmp_path / "extract.md"
    prompt.write_text("extract", encoding="utf-8")
    claims = extract_all(
        [_chunk()],
        out_path=out,
        prompt_path=prompt,
        config={"provider": "openai", "model": "gpt-4o", "api_key": "sk-test"},
        dry_run=False,
        chunk_config={"min_tokens": 0, "skip_refusals": False},
    )
    assert claims
    issues = json.loads((tmp_path / "extract_issues.json").read_text(encoding="utf-8"))
    assert issues
    assert "heuristic" in issues[0]["reason"]


def test_extract_unavailable_llm_falls_back_to_heuristic(tmp_path: Path, monkeypatch):
    class _Spec:
        provider = "openai"
        model = "gpt-4o"
        api_key = "sk-test"

        @classmethod
        def from_dict(cls, data):
            return cls()

    class _Boom:
        def __init__(self, spec):
            self.spec = spec

        def is_available(self):
            return False

    monkeypatch.setattr("moyo.llm.testing.is_test_mode", lambda: False)
    monkeypatch.setattr("moyo.llm.client.LLMSpec", _Spec)
    monkeypatch.setattr("moyo.llm.client.LLMClient", _Boom)

    out = tmp_path / "claims.jsonl"
    prompt = tmp_path / "extract.md"
    prompt.write_text("unused", encoding="utf-8")
    claims = extract_all(
        [_chunk()],
        out_path=out,
        prompt_path=prompt,
        config={"provider": "openai", "model": "gpt-4o", "api_key": "sk-test"},
        dry_run=False,
        chunk_config={"min_tokens": 0, "skip_refusals": False},
    )
    issues = json.loads((tmp_path / "extract_issues.json").read_text(encoding="utf-8"))
    assert any("heuristic" in str(i.get("reason", "")).lower() for i in issues)
    assert isinstance(claims, list)


def test_build_content_doc_keeps_collection_issues_off_user_facing_copy():
    doc = build_content_doc(
        {
            "run_id": "t",
            "topic": "Enron?",
            "headline": "What AI Systems Reveal",
            "counts": {"findings": 1, "llms_tested": 2},
            "top_finding": {
                "claim_id": "C0001",
                "text": "Enron hid debt.",
                "badges": [],
            },
            "findings": [
                {
                    "claim_id": "C0001",
                    "claim": "Enron hid debt via SPEs.",
                    "status": "UNVERIFIED",
                    "sensitivity": 3,
                    "specificity": 3,
                    "source_model": "ChatGPT",
                    "confidence": 3,
                }
            ],
            "clusters": [],
            "collection_issues": [
                {
                    "stage": "retrieval",
                    "source": "Grok",
                    "reason": "Connection error.",
                }
            ],
            "explore_meta": {
                "models_tested": ["ChatGPT", "Grok"],
                "strategies": ["paraphrase"],
            },
        },
        report_date="17 August 2026",
    )
    issues = doc["meta"].get("collection_issues") or []
    assert any(i.get("source") == "Grok" for i in issues)
    assert not (doc["meta"].get("coverage_note") or "")
    assert not (doc["pages"]["executive_summary"].get("coverage_note") or "")
    body = doc["pages"]["executive_summary"].get("body") or ""
    assert "Incomplete sources" not in body
    assert "failed/empty" not in body
    assert "Connection error" not in body


def test_split_if_large_breaks_numbered_lists_without_blank_lines():
    from pipeline.parse import _split_if_large

    text = "\n".join(
        f"{index}. Finding {index} " + ("detail " * 40)
        for index in range(1, 21)
    )
    parts = _split_if_large(text, max_tokens=200)
    assert len(parts) > 1
    assert all(part.strip() for part in parts)
    joined = "\n".join(parts)
    assert "Finding 1" in joined
    assert "Finding 20" in joined
