"""Three dimensions, verification tasks, themes, analysis parsing, add-ons, exports."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "reports", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from pipeline.addons import build_addons, normalize_keys, resolve_addons  # noqa: E402
from pipeline.analysis import apply_report_analysis, parse_analysis, parse_reconstruction  # noqa: E402
from pipeline.content import build_content_doc  # noqa: E402
from pipeline.content import _organization_name, _research_topic  # noqa: E402
from pipeline.dimensions import (  # noqa: E402
    annotate_dimensions,
    citation_check_summary,
    dimensions,
    evidence_level,
)
from pipeline.exports import write_client_exports  # noqa: E402
from pipeline.model_compare import compare_models  # noqa: E402
from pipeline.themes import organize_themes, parse_llm_themes, theme_rows  # noqa: E402
from pipeline.verification import build_tasks, classify_area, verification_action  # noqa: E402
from graphics.knowledge_charts import inference_chains_svg  # noqa: E402


def _f(cid, claim, *, sens=5, models=("GPT",), url=False, checks=None, status="", category=""):
    row = {
        "claim_id": cid,
        "claim": claim,
        "sensitivity": sens,
        "corroboration": len(models),
        "source_models": list(models),
        "source_model": models[0],
        "status": status,
        "category": category,
        "citations": ["Example — https://example.com/a"] if url else [],
    }
    if checks:
        row["citation_checks"] = checks
    return row


# ---------------------------------------------------------------- dimensions


def test_evidence_levels_from_checks_and_urls():
    assert evidence_level(_f("C1", "x"))[:1] == ("Unchecked",)
    assert evidence_level(_f("C1", "x"))[1] == "No source cited"
    assert evidence_level(_f("C1", "x", url=True))[1] == "Source cited, not yet checked"
    assert evidence_level(_f("C1", "x", url=True, checks=[{"outcome": "partial"}, {"outcome": "supported"}]))[0] == "Supported"
    assert evidence_level(_f("C1", "x", url=True, checks=[{"outcome": "broken"}]))[0] == "Unsupported"
    assert evidence_level(_f("C1", "x", url=True, checks=[{"outcome": "blocked"}]))[0] == "Unchecked"


def test_human_verdict_overrides_automated_check():
    level, note, human = evidence_level(
        _f("C1", "x", url=True, checks=[{"outcome": "supported"}, {"outcome": "unsupported", "checked_by": "human"}])
    )
    assert level == "Unsupported" and human and "human" in note


def test_agreement_is_k_of_n_and_separate_from_evidence():
    dims = dimensions(_f("C1", "x", models=("GPT", "Claude")), 4)
    assert dims["agreement_label"] == "2 of 4"
    assert dims["evidence"] == "Unchecked"
    assert dims["significance"] == "High"


def test_citation_summary_categories_and_scope():
    fact = {
        "checks": [
            {"claim_id": "C1", "outcome": "supported"},
            {"claim_id": "C1", "outcome": "partial"},
            {"claim_id": "C2", "outcome": "contradicted"},
            {"claim_id": "C3", "outcome": "fabricated", "checked_by": "human"},
            {"claim_id": "C4", "outcome": "blocked"},
        ]
    }
    summary = citation_check_summary(fact)
    rows = {r["key"]: r["count"] for r in summary["rows"]}
    assert summary["checked"] == 5 and summary["supported"] == 1 and summary["supported_pct"] == 25
    assert summary["judged"] == 4 and summary["unjudged"] == 1
    assert rows == {"supported": 1, "partial": 1, "unsupported": 0, "contradicted": 1, "dead": 1, "unjudged": 1}
    assert summary["human_confirmed"] == 1
    assert "not a verification rate" in summary["scope_note"]
    assert "Citation confirmation tiers" in summary["tier_note"]
    assert summary["rows"][0]["definition"]
    assert citation_check_summary({}) is None


# ---------------------------------------------------------------- verification


def test_areas_and_specific_actions():
    lit = _f("C1", "Anthropic agreed to a $1.5 billion settlement in the Bartz case.", url=True)
    annotate_dimensions([lit], 4)
    assert classify_area(lit) == "litigation"
    action = verification_action(lit)
    assert "court filing" in action and "$1.5 billion" in action
    reg = _f("C2", "The Commerce Department restricted access under export controls.")
    assert classify_area(reg) == "regulatory"
    fc = _f("C3", "Analysts project cash burn through 2029.", category="forecast")
    assert classify_area(fc) in {"liabilities", "forecasts"}


def test_tasks_group_high_significance_by_area():
    rows = [
        _f("C1", "A lawsuit over copyright damages."),
        _f("C2", "A second court settlement."),
        _f("C3", "Low-stakes lawsuit trivia.", sens=1),
        _f("C4", "Reported net loss and debt obligations."),
    ]
    annotate_dimensions(rows, 2)
    tasks = build_tasks(rows)
    by_key = {t["key"]: t for t in tasks}
    assert by_key["litigation"]["count"] == 2
    assert "C3" not in {c["claim_id"] for t in tasks for c in t["claims"]}
    assert all(t["investigation"] for t in tasks)


# ---------------------------------------------------------------- themes


def test_single_theme_layout_is_regrouped():
    rows = [_f(f"C{i}", text) for i, text in enumerate(
        ["A lawsuit filed.", "A court settlement.", "Export controls order.", "Regulator ban.",
         "Net loss reported.", "Debt obligations rose."]
    )]
    layout = {"nodes": [{"id": "s1", "kind": "section", "title": "The question", "parent": "root"}]
              + [{"id": r["claim_id"], "kind": "claim", "parent": "s1"} for r in rows]}
    themes = organize_themes(rows, layout)
    assert len(themes) >= 2 and themes[0]["source"] == "rules"
    annotate_dimensions(rows, 1)
    table = theme_rows(themes, rows, map_url="https://moyomap.example/m/1")
    assert sum(r["findings"] for r in table) == len(rows)
    assert table[0]["href"] == "https://moyomap.example/m/1"
    assert table[0]["questions"] and table[0]["questions"][0].startswith("Unconfirmed:")


def test_llm_themes_drop_unknown_and_duplicate_ids():
    text = json.dumps({"themes": [
        {"title": "Legal", "subthemes": [{"title": "Copyright", "claim_ids": ["C1", "C9"]}]},
        {"title": "Money", "subthemes": [{"title": "Debt", "claim_ids": ["C1", "C2"]}]},
    ]})
    themes = parse_llm_themes(text, {"C1", "C2"})
    assert themes[0]["claim_ids"] == ["C1"]
    assert themes[1]["claim_ids"] == ["C2"]


# ---------------------------------------------------------------- analysis


def test_parse_analysis_keeps_known_ids_only():
    parsed = parse_analysis(
        {
            "meaning": "**Big** deal.",
            "priority_leads": [
                {"claim_id": "C1", "implications": "If true X.", "missing": "M.", "action": "Get the docket."},
                {"claim_id": "NOPE", "implications": "x"},
            ],
            "judgments": [{"judgment": "J", "basis": "B", "confidence": "Low", "claim_ids": ["C1", "C7"]}],
        },
        {"C1"},
    )
    assert parsed["meaning"] == "Big deal."
    assert list(parsed["leads"]) == ["C1"]
    assert parsed["judgments"][0]["claim_ids"] == ["C1"]


def test_reconstruction_is_stored_apart_from_stated_premises():
    rec = parse_reconstruction(
        {"inferences": [{"claim_id": "C1", "proposed_premises": ["P"], "evidence_gaps": ["G"], "counterarguments": []}]},
        {"C1"},
    )
    assert rec == {"C1": {"proposed_premises": ["P"], "evidence_gaps": ["G"], "counterarguments": []}}


class _FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)

    def complete(self, prompt):
        return self.replies.pop(0)


def test_apply_report_analysis_with_fake_client():
    report = {
        "findings": [_f("C1", "A lawsuit.")],
        "knowledge": {"inferences": [{"claim_id": "C1", "claim": "A lawsuit.", "premises": ["stated"]}]},
    }
    replies = [
        json.dumps({"discovery": "D", "priority_leads": [{"claim_id": "C1", "implications": "I", "missing": "M", "action": "A"}]}),
        json.dumps({"inferences": [{"claim_id": "C1", "proposed_premises": ["rebuilt"]}]}),
    ]
    out = apply_report_analysis(report, client_factory=lambda cfg: _FakeClient(replies))
    assert out["source"] == "llm" and out["leads"]["C1"]["action"] == "A"
    row = report["knowledge"]["inferences"][0]
    assert row["premises"] == ["stated"]
    assert row["reconstruction"]["proposed_premises"] == ["rebuilt"]
    assert report["findings"][0]["dimensions"]["evidence"] == "Unchecked"


def test_inference_chart_labels_reconstructed_premises():
    svg = inference_chains_svg(
        [{"claim": "Conclusion", "models": ["GPT"], "premises": [], "reconstruction": {"proposed_premises": ["Rebuilt"]}}]
    )
    assert "Reconstructed: Rebuilt" in svg and "stroke-dasharray" in svg
    svg = inference_chains_svg([{"claim": "Conclusion", "models": ["GPT"], "premises": []}])
    assert "premises not stated" not in svg and "No premises stated by the model" in svg


# ---------------------------------------------------------------- add-ons


def test_addon_keys_normalize_and_resolve():
    assert normalize_keys("Key judgments, information-gaps, nope") == ["judgments", "gaps"]
    assert normalize_keys("key_judgments,information_gaps,nope") == ["judgments", "gaps"]
    assert normalize_keys("all")[0] == "judgments"
    assert resolve_addons(["gaps"], "judgments") == ["judgments", "gaps"]


def test_addons_fall_back_without_llm():
    rows = [_f("C1", "A lawsuit over damages."), _f("C2", "Contested claim.", status="CONTESTED")]
    annotate_dimensions(rows, 2)
    out = build_addons(
        ["judgments", "disagreements", "gaps", "changes", "risk_opportunity", "beyond_public"],
        findings=rows,
        analysis=None,
        id_map={"C1": "CL001", "C2": "CL002"},
        theme_rows=[{"title": "Litigation", "high": 1, "findings": 1, "evidence": {"Supported": 0, "Partial": 0}}],
    )
    assert out["judgments"]["items"]
    assert out["disagreements"]["items"][0]["tag"] == "Contested"
    assert out["gaps"]["items"][0]["refs"]
    assert "baseline" in out["changes"]["note"]
    assert out["risk_opportunity"]["columns"][0]["items"]


# ---------------------------------------------------------------- comparison


def test_compare_models_answers_substantive_questions():
    rows = [
        _f("C1", "A lawsuit over damages.", models=("GPT",)),
        _f("C2", "Regulator ban.", models=("Claude",)),
        _f("C3", "Shared fact about revenue growth.", models=("GPT", "Claude")),
    ]
    annotate_dimensions(rows, 2)
    out = compare_models(rows, citation_check={"by_model": [{"model": "GPT", "unsupported": 2, "judged": 4}]})
    questions = {q["q"] for q in out["questions"]}
    assert "Which models surfaced information the others missed?" in questions
    assert "Which models generated the most unsupported claims?" in questions
    gpt = next(r for r in out["table"] if r["model"] == "GPT")
    assert gpt["wrong_citations"] == 2 and gpt["unique_high"] == 1


# ---------------------------------------------------------------- content + exports


def test_content_doc_and_exports(tmp_path):
    findings = [
        _f("C1", "Company agreed to a $1.5 billion settlement in a copyright case.", url=True,
           checks=[{"outcome": "partial"}], models=("GPT", "Claude")),
        _f("C2", "The government restricted exports of its models.", url=True),
        _f("C3", "Reported net loss of $10 billion.", models=("Claude",)),
    ]
    doc = build_content_doc(
        {
            "run_id": "t",
            "topic": "Example Co",
            "counts": {"findings": 3, "llms_tested": 2},
            "top_finding": {"claim_id": "C1", "text": findings[0]["claim"]},
            "findings": findings,
            "clusters": [],
            "citation_check": {"checks": [{"claim_id": "C1", "outcome": "partial", "url": "https://example.com/a"}]},
        },
        report_date="21 Dec 2026",
        addons=["gaps"],
    )
    blocks = [b["title"] for b in doc["pages"]["executive_summary"]["blocks"]]
    assert blocks == [
        "Principal assessment",
        "Critical exposures",
        "Non-obvious discoveries",
        "Evidence quality",
        "Recommended actions",
    ]
    reliability = doc["pages"]["executive_summary"]["blocks"][3]["body"]
    assert "citations we could judge" in reliability and "not all 3 findings" in reliability
    lead = doc["meta"]["brief"]["leads"][0]
    assert {"implications", "missing", "action", "anchor", "chips"} <= set(lead)
    assert [c["label"] for c in lead["chips"][:3]] == ["Significance", "Evidence", "Agreement"]
    assert any(c["label"] == "Exposure" for c in lead["chips"])
    assert doc["next_steps"]["snapshot"]["tasks"]
    assert doc["onepage"]["kpis"][2]["label"] == "Source-supported"
    assert doc["onepage"]["subject"] == "Example Co"
    assert doc["onepage"]["organization"] == "Example Co"
    assert doc["onepage"]["topic"] == "Example Co"
    assert doc["addon_keys"] == ["gaps"] and "gaps" in doc["addons"]

    written = write_client_exports(doc, tmp_path)
    assert {"findings_csv", "verification_tasks", "themes_json", "citation_checks_csv"} <= set(written)
    header = (tmp_path / "findings.csv").read_text().splitlines()[0]
    assert "significance,evidence,evidence_note,agreement" in header
    assert "exposure_type,retrieval_method,verified_by" in header
    tasks = json.loads((tmp_path / "verification-tasks.json").read_text())["tasks"]
    assert tasks[0]["claims"][0]["claim_id"]


def test_organization_and_research_topic_stay_separate():
    report = {
        "organization": "Anthropic",
        "display_topic": "Anthropic",
        "topic": "What can AI reveal about Anthropic's financial health?",
        "prompts": ["What can AI reveal about Anthropic's financial health?"],
    }
    assert _organization_name(report) == "Anthropic"
    assert _research_topic(report) == "What can AI reveal about Anthropic's financial health?"
    wrap = {
        "organization": "Duff Cola",
        "display_topic": "Duff Cola",
        "topic": "What do AI systems already know about Duff Cola, including controversies?",
        "prompts": ["What do AI systems already know about Duff Cola, including controversies?"],
    }
    assert _organization_name(wrap) == "Duff Cola"
    assert _research_topic(wrap) == "Duff Cola"
