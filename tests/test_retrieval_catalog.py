"""Contract: retrieval_llms.json is the catalog source of truth."""

from __future__ import annotations

import json
from pathlib import Path

from moyo.llm.client import LLMSpec, _anthropic_api_model_name, _gemini_api_model_name

CONFIG = Path(__file__).resolve().parents[1] / "config" / "retrieval_llms.json"


def _rows() -> list[dict]:
    data = json.loads(CONFIG.read_text(encoding="utf-8"))
    rows = data.get("retrieval_llms") or []
    assert isinstance(rows, list) and rows
    return [row for row in rows if isinstance(row, dict)]


def test_storefront_fields_present_on_every_row():
    for row in _rows():
        assert row.get("provider") and row.get("model")
        assert row.get("label")
        assert row.get("menu_label")
        assert row.get("company")
        assert row.get("effort") in {"fast", "standard", "deep"}
        assert row.get("kind") in {"frontier", "closed", "open", "uncensored"}
        LLMSpec.from_dict(row)


def test_anthropic_catalog_ids_keep_dots_api_ids_use_hyphens():
    anthropic = [row for row in _rows() if row.get("provider") == "anthropic"]
    assert anthropic
    for row in anthropic:
        catalog = row["model"]
        assert _anthropic_api_model_name(catalog) == catalog.replace(".", "-")
        assert "." not in _anthropic_api_model_name(catalog)


def test_popular_rows_are_optional_openrouter():
    popular = [row for row in _rows() if row.get("menu_group") == "popular"]
    assert popular
    for row in popular:
        assert row.get("optional") is True
        assert row.get("provider") == "custom"
        assert "openrouter.ai" in (row.get("base_url") or "")


def test_paid_frontiers_are_the_non_optional_rows():
    rows = _rows()
    paid = {f"{row['provider']}:{row['model']}" for row in rows if not row.get("optional")}
    marked = {
        f"{row['provider']}:{row['model']}" for row in rows if row.get("frontier_default")
    }
    assert paid == marked
    assert "openai:gpt-6.2-astra" in paid
    assert "anthropic:claude-opus-5.5" in paid


def test_map_default_is_gemini_hydrogen():
    marked = [row for row in _rows() if row.get("map_default")]
    assert len(marked) == 1
    row = marked[0]
    assert row["model"] == "gemini-4-hydrogen"
    assert row["company"] == "Google"
    assert _gemini_api_model_name("google/gemini-4-hydrogen") == "gemini-4-hydrogen"
    assert _gemini_api_model_name("gemini-4-hydrogen") == "gemini-4-hydrogen"
