"""Companion MoyoMaps: disagreement + bad-citation analysis and report wiring."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from graphics.knowledge_charts import bad_citations_svg, contest_heatmap_svg
from graphics.map_tree import MapTree
from pipeline.companion_maps import (
    apply_companion_maps,
    bad_citations_by_model,
    build_companion_analysis,
    companion_digest,
    contest_matrix,
    contested_claims,
    map_tree_layout,
    model_agreement,
    no_independent_checker,
    provider_for,
)
from pipeline.knowledge_content import build_exhibits, knowledge_content

FIXTURE = Path(__file__).parent / "fixtures" / "companion_maps.json"


def _claim(cid, text, models, parent="root", origin="scan"):
    return {"id": cid, "parentId": parent, "depth": 1, "claim": text, "title": None,
            "citations": [], "sourceModels": models, "significance": "medium", "origin": origin}


GPT = "ChatGPT (OpenAI gpt-4o)"
CLAUDE = "Claude (Anthropic Sonnet)"
GROK = "Grok (xAI grok-4.5)"


def _small_raw():
    a = [
        _claim("a1", "Holmes founded Theranos in 2003 after leaving Stanford", [GPT, CLAUDE]),
        _claim("a2", "The Edison device ran only a handful of assays", [GPT]),
    ]
    b = [
        _claim("b1", "Holmes founded Theranos in 2003 after leaving Stanford", [GPT, CLAUDE]),
        _claim("b2", "Walgreens invested 140 million dollars in the partnership", [CLAUDE]),
    ]
    return {
        "version": 1,
        "maps": [
            {
                "kind": "model", "label": "ChatGPT view", "model": GPT, "provider": "openai",
                "mapId": "m1", "href": "https://moyomap.com/m1", "status": "ready", "claims": a,
                "citationChecks": [
                    {"nodeId": "a2", "url": "https://x.test/a", "status": "citation_discrepancy", "support": "insufficient",
                     "checkerModel": "Claude Opus", "checkerProvider": "anthropic", "independence": "cross_provider",
                     "generatedByModels": [GPT], "source": "map"},
                    # Same-provider / no-checker rows must never count.
                    {"nodeId": "a2", "url": "https://x.test/b", "status": "source_inaccessible", "support": None,
                     "checkerModel": None, "checkerProvider": None, "independence": "none",
                     "generatedByModels": [GPT], "source": "map"},
                    # Seeded from the scan: counted once via report_data, not here.
                    {"nodeId": "a1", "url": "https://x.test/c", "status": "support_verified", "support": "supports",
                     "checkerModel": "Grok", "checkerProvider": "xai", "independence": "cross_provider",
                     "generatedByModels": [GPT, CLAUDE], "source": "scan"},
                ],
                "secondOpinions": [
                    {"runId": "r1", "reviewerModel": "Grok 4.5", "reviewerProvider": "xai", "status": "ready",
                     "findings": [
                         {"nodeId": "a1", "verdict": "agree", "confidence": "high", "reason": "ok"},
                         {"nodeId": "a2", "verdict": "contest", "confidence": "high", "reason": "It ran more.",
                          "correction": "About a dozen assays.", "citations": ["https://doj.test"]},
                     ]},
                    # A reviewer from the stating provider: excluded everywhere.
                    {"runId": "r2", "reviewerModel": "GPT-5.2", "reviewerProvider": "openai", "status": "ready",
                     "findings": [{"nodeId": "a2", "verdict": "contest", "confidence": "high", "reason": "self"}]},
                ],
                "noIndependentChecker": [],
            },
            {
                "kind": "model", "label": "Claude view", "model": CLAUDE, "provider": "anthropic",
                "mapId": "m2", "href": "https://moyomap.com/m2", "status": "ready", "claims": b,
                "citationChecks": [],
                "secondOpinions": [
                    {"runId": "r3", "reviewerModel": "Grok 4.5", "reviewerProvider": "xai", "status": "ready",
                     "findings": [
                         # Same claim, same reviewer as on map 1: counted once.
                         {"nodeId": "b1", "verdict": "agree", "confidence": "high", "reason": "ok"},
                         {"nodeId": "b2", "verdict": "unsure", "confidence": "low", "reason": "?"},
                     ]},
                ],
                "noIndependentChecker": ["b1"],
            },
        ],
        "errors": [],
    }


def _report_data():
    return {
        "topic": "Theranos",
        "findings": [{"claim_id": "C1", "claim": "Holmes founded Theranos in 2003 after leaving Stanford",
                      "knowledge_mode": "recalled", "source_models": [GPT, CLAUDE]}],
        "citation_check": {
            "checked": 3,
            "checks": [
                {"claim_id": "C1", "claim": "Holmes founded Theranos in 2003 after leaving Stanford",
                 "url": "https://x.test/c", "models": [GPT, CLAUDE], "outcome": "supported",
                 "checker_model": "Grok", "checker_provider": "xai", "independence": "cross_provider"},
                {"claim_id": "C2", "claim": "Other", "url": "https://x.test/d", "models": [GROK],
                 "outcome": "fabricated", "checker_model": "GPT", "checker_provider": "openai",
                 "independence": "cross_provider"},
                {"claim_id": "C3", "claim": "Everyone said it", "url": "https://x.test/e", "models": [GPT, CLAUDE, GROK],
                 "outcome": "unsupported", "independence": "none"},
            ],
        },
        "model_contrast": {"differences": [
            {"claim": "The Edison device ran only a handful of assays", "models": ["ChatGPT"], "status": "CONTESTED"},
            {"claim": "An unrelated outlier claim about lab permits", "models": ["Grok"], "status": "OUTLIER"},
            {"claim": "A model-specific lead", "models": ["Grok"], "status": "MODEL-SPECIFIC"},
        ]},
    }


def test_provider_for_labels_and_ids():
    assert provider_for(GPT) == "openai"
    assert provider_for("gpt-5.2") == "openai"
    assert provider_for(CLAUDE) == "anthropic"
    assert provider_for("Gemini (Google gemini-3.1)") == "google"
    assert provider_for("grok-4.5") == "xai"
    assert provider_for("Some local model") == "other"


def test_map_tree_layout_sections_from_parent_ids():
    row = {"label": "Theme", "claims": [
        _claim("t", "Fraud", []), _claim("c1", "x", [GPT], parent="t"),
        _claim("c2", "y", [GPT], parent="missing"), _claim("c3", "z", [GPT]),
    ]}
    layout = map_tree_layout(row)
    kinds = {n["id"]: (n["kind"], n["parent"]) for n in layout["nodes"]}
    assert kinds["t"] == ("section", "root")
    assert kinds["c1"] == ("claim", "t")
    assert kinds["c2"] == ("claim", "root")  # unknown parent hangs off the root
    assert kinds["c3"] == ("claim", "root")
    findings = [{"claim_id": c, "claim": c} for c in ("c1", "c2", "c3")]
    themes = MapTree(layout, findings).themes()
    assert themes[0][1] == "Fraud" and themes[0][2] == ["c1"]


def test_model_agreement_matches_claims_across_model_maps():
    agreement = model_agreement(_small_raw()["maps"], {})
    assert agreement["models"] == ["ChatGPT", "Claude"]
    assert agreement["shared"] == [[2, 1], [1, 2]]
    assert agreement["share"][0][1] == pytest.approx(1 / 3, abs=1e-3)


def test_contest_matrix_dedupes_and_excludes_same_provider():
    contest = contest_matrix(_small_raw()["maps"], {})
    assert [r["model"] for r in contest["reviewers"]] == ["Grok 4.5"]
    by = {r["model"]: r for r in contest["by_stated_model"]}
    # a1 (GPT+Claude, agree), a2 (GPT, contest); b1 duplicates a1 for the same reviewer.
    assert by["ChatGPT"] == {"model": "ChatGPT", "reviewed": 2, "contested": 1, "rate": 0.5}
    assert by["Claude"]["reviewed"] == 1 and by["Claude"]["contested"] == 0
    # GPT-5.2 reviewing a GPT claim is never counted.
    assert contest["same_provider_excluded"] == 1


def test_contested_claims_merge_scan_disagreements():
    rows = contested_claims(_small_raw()["maps"], _report_data()["model_contrast"], {})
    top = rows[0]
    assert top["claim"].startswith("The Edison device")
    assert [d["model"] for d in top["disputed_by"]] == ["Grok 4.5"]  # not GPT-5.2
    assert top["disputed_by"][0]["correction"] == "About a dozen assays."
    assert top["scan_disagreement"]  # matched the CONTESTED scan row
    assert any(r["claim"].startswith("An unrelated outlier") and not r["disputed_by"] for r in rows)
    assert not any("model-specific lead" in r["claim"] for r in rows)


def test_bad_citations_count_only_cross_provider_and_dedupe_scan_seeds():
    rows, excluded = bad_citations_by_model(_report_data(), _small_raw()["maps"], {})
    by = {r["model"]: r for r in rows}
    assert by["ChatGPT"]["supported"] == 1  # scan row; the seeded map copy is skipped
    assert by["ChatGPT"]["wrong"] == 1  # map discrepancy
    assert by["ChatGPT"]["dead"] == 0  # the independence:none row is excluded
    assert by["Grok"]["dead"] == 1 and by["Grok"]["bad_rate"] == 1.0
    assert "Anthropic" in by["ChatGPT"]["checkers"] and "xAI" in by["ChatGPT"]["checkers"]
    assert excluded == 2  # one scan row + one map row lacked an independent checker


def test_no_independent_checker_counts_distinct_claims():
    assert no_independent_checker(_report_data(), _small_raw()["maps"]) == 2
    legacy = {"citation_check": {"checks": [], "no_independent_checker": 3}}
    assert no_independent_checker(legacy, []) == 3


def test_analysis_takeaway_and_digest():
    report_data = _report_data()
    analysis = build_companion_analysis(_small_raw(), report_data)
    assert analysis["takeaway"].startswith("Reviewers from other providers disputed 1 of the 2 ChatGPT claims")
    report_data["companion_maps"] = analysis
    digest = companion_digest(report_data)
    assert digest["disagreements"][0]["disputed_by"][0]["provider"] == "xAI"
    assert digest["no_independent_checker"] == 2
    # Knowledge mode carried from the scan into the map exhibit rows.
    rows = {r["claim_id"]: r for r in analysis["maps"][0]["findings"]}
    assert rows["a1"]["knowledge_mode"] == "recalled"
    assert rows["a2"]["citation_checks"][0]["outcome"] == "unsupported"


def test_apply_is_noop_without_file(tmp_path):
    report_data = {"companion_maps": {"stale": True}}
    assert apply_companion_maps(report_data, tmp_path) is None
    assert "companion_maps" not in report_data
    (tmp_path / "companion_maps.json").write_text("not json", encoding="utf-8")
    assert apply_companion_maps(report_data, tmp_path) is None


def test_fixture_matches_contract_and_renders(tmp_path):
    shutil.copy(FIXTURE, tmp_path / "companion_maps.json")
    raw = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert raw["version"] == 1
    for row in raw["maps"]:
        assert row["kind"] in {"model", "theme"}
        assert {"mapId", "href", "claims", "citationChecks", "secondOpinions", "noIndependentChecker"} <= set(row)
        for check in row["citationChecks"]:
            assert check["independence"] in {"cross_provider", "none", "legacy"}
            assert check["checkerProvider"] not in {provider_for(m) for m in check["generatedByModels"]}
    report_data = {"topic": "Theranos", "findings": []}
    analysis = apply_companion_maps(report_data, tmp_path)
    assert len(analysis["maps"]) == 5
    heat = contest_heatmap_svg(analysis["contest"])
    bars = bad_citations_svg(analysis["bad_citations"])
    assert heat.startswith("<svg") and "of" in heat
    assert bars.startswith("<svg") and "checked by" in bars


def test_charts_handle_empty():
    assert "No second opinions" in contest_heatmap_svg({})
    assert "another provider" in bad_citations_svg([])


def test_exhibits_and_content_only_with_companion_maps():
    report_data = _report_data()
    report_data["graphics"] = {"model_contest": "a", "bad_citations": "b", "citation_accuracy": "c"}
    plain = build_exhibits(report_data)
    assert [e["key"] for e in plain] == ["citation_accuracy"]
    assert knowledge_content(report_data)["disagreement"] is None

    report_data["companion_maps"] = build_companion_analysis(_small_raw(), report_data)
    report_data["companion_map_exhibits"] = [
        {"key": "map_companion_1", "title": "Companion map: ChatGPT view", "caption": "", "asset": "x",
         "href": "https://moyomap.com/m1"}
    ]
    keys = [e["key"] for e in build_exhibits(report_data)]
    assert keys == ["citation_accuracy", "model_contest", "bad_citations", "map_companion_1"]
    content = knowledge_content(report_data)
    dg = content["disagreement"]
    assert dg["title"] == "Where the Models Disagree and Cite Badly"
    assert dg["maps"][0]["exhibit"]["label"] == "Exhibit 4"
    assert dg["no_independent_checker"] == 2
    problems = {p["url"]: p for p in content["fact_check"]["problems"]}
    assert problems["https://x.test/d"]["checked_by"] == "OpenAI"
    assert problems["https://x.test/e"]["checked_by"] == "no independent checker"
    assert "different provider" in content["fact_check"]["method"]
