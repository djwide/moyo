"""One report must never print two values for the same thing.

Each test pins one contradiction found in a delivered report, then checks that
the release gate would stop it from shipping again.
"""

from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
for extra in (REPO, REPO / "reports"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from graphics.decision_charts import reproduction_matrix_svg  # noqa: E402
from pipeline.consistency import ReportInconsistency, check_report, find_problems  # noqa: E402
from pipeline.content import build_content_doc  # noqa: E402
from pipeline.counts import citation_rate, is_majority, model_count, normalize_refs  # noqa: E402
from pipeline.drift import build_drift  # noqa: E402
from pipeline.live_links import build_live, public_map_href, safe_url  # noqa: E402
from pipeline.longitudinal import build_changes, check_changes  # noqa: E402
from pipeline.overview import reproduction  # noqa: E402

MODELS = ["GPT (OpenAI)", "Claude (Anthropic)", "Gemini (Google)", "Qwen (Alibaba)"]
WORDS = ("amber basalt cedar delta ember fjord garnet harbor iris juniper kelp lagoon mesa nickel "
         "onyx prairie quartz raven sable tundra umber violet willow xenon yarrow zephyr").split()


@pytest.fixture(autouse=True)
def _no_translation_calls(monkeypatch):
    monkeypatch.setattr("pipeline.content.default_translate_fn", lambda config: None)


def _claim(i: int) -> str:
    a, b, c = WORDS[i % 26], WORDS[(i * 7 + i // 26 + 3) % 26], WORDS[(i * 11 + i // 26 * 5 + 9) % 26]
    return f"The {a}{i} and the {b}{i} were in a lawsuit {i} over the {c}{i} and the {a}{b}{i}"


def _finding(i: int, *, models=1, url=False, sens=4, status="", checks=None):
    return {
        "claim_id": f"C{i:04d}", "cluster_id": f"CL{i + 500:03d}", "claim": _claim(i), "category": "litigation",
        "sensitivity": sens, "status": status, "confidence": 3, "specificity": 3, "corroboration": models,
        "source_model": MODELS[i % 4], "source_models": [MODELS[(i + k) % 4] for k in range(models)],
        "citations": [f"https://example.com/{i}"] if url else [], "citation_checks": checks or [],
    }


def _report():
    """54 high findings (40 single-model), contested findings with and without a URL."""
    rows = [_finding(i, models=2, url=i < 6) for i in range(14)]
    rows += [_finding(i, url=i < 20) for i in range(14, 54)]
    rows += [_finding(i, sens=2) for i in range(54, 70)]
    rows[0]["status"] = rows[30]["status"] = rows[60]["status"] = "CONTESTED"
    outcomes = ["supported"] * 2 + ["partial"] * 2 + ["unsupported"] * 3 + ["blocked"] * 3
    checks = [
        {"claim_id": rows[i]["claim_id"], "claim": rows[i]["claim"], "url": f"https://example.com/{i}",
         "outcome": outcome, "models": rows[i]["source_models"]}
        for i, outcome in enumerate(outcomes)
    ]
    from pipeline.factcheck import accuracy_by_model

    totals = {o: outcomes.count(o) for o in set(outcomes)}
    return {
        "run_id": "t", "topic": "Example Co", "display_topic": "Example Co", "generated_at": "2026-12-01T00:00:00Z",
        "counts": {"findings": len(rows), "llms_tested": 4}, "findings": rows, "findings_all": rows, "clusters": [],
        "top_finding": {"claim_id": "C0000", "text": rows[0]["claim"]},
        "citation_check": {"checked": len(checks), "checks": checks, "totals": totals,
                           "by_model": accuracy_by_model(checks)},
    }


def _doc(report=None, **kw):
    return build_content_doc(report or _report(), report_date="1 December 2026", **kw)


def test_a_source_linked_contested_finding_counts_once_everywhere():
    doc = _doc()
    cited = 12
    assert doc["overview"]["totals"]["verified"] == cited
    assert doc["evidence_summary"]["source_cited"] == cited
    assert doc["onepage"]["kpis"][0]["label"] == "Findings"
    assert doc["onepage"]["kpis"][2]["label"] == "Source-supported"
    assert doc["dimension_profile"]["source_cited"] == cited


def test_chart_and_text_agree_on_single_model_findings():
    doc = _doc()
    comparison = doc["comparison"]
    assert (comparison["single"], comparison["total"]) == (40, 54)
    assert "One model only (40)" in reproduction_matrix_svg(comparison)
    clipped = reproduction(doc["findings"], max_columns=20)
    svg = reproduction_matrix_svg(clipped)
    assert re.search(r"One model only \(40; \d+ drawn\)", svg)


def test_onepage_breakdown_covers_every_finding_and_names_the_contested():
    sheet = _doc()["onepage"]
    assert sum(sheet["figures"]["evidence"].values()) == sheet["figures"]["findings"] == 70
    assert "3 of them are also contested" in sheet["profile"]


def test_prose_uses_inventory_ids():
    report = _report()
    report["analysis"] = {
        "source": "llm", "discovery": "See C0003 and C0004 (C9999).", "leads": {}, "meaning": "x", "next": "y",
        "risk_judgment": "Litigation (C0003) could affect revenue. A second sentence.",
    }
    doc = _doc(report)
    assert "CL503" in doc["pages"]["executive_summary"]["blocks"][0]["body"] or "CL504" in str(doc["pages"]["executive_summary"]["blocks"])
    assert "Litigation (CL503)" in doc["onepage"]["judgment"]
    assert not find_problems(doc)


def test_reference_rewriting_leaves_live_map_numbers_and_urls_alone():
    ids = {"C0042": "CL028"}
    assert normalize_refs("map claim C0042 at https://x.example/?claim=C0042", ids).count("C0042") == 2
    assert normalize_refs("Seen in C0042.", ids) == "Seen in CL028."
    assert normalize_refs("Fact (claim C7777).", ids) == "Fact."


def test_half_of_the_models_is_not_a_majority():
    assert not is_majority(2, 4) and is_majority(3, 4) and is_majority(2, 2) and not is_majority(1, 1)


def test_one_model_in_two_languages_is_one_model():
    row = {"source_models": ["Claude (Anthropic)", "Claude (Anthropic) (French)"], "corroboration": 2}
    assert model_count(row) == 1


def test_citation_percentages_share_one_denominator():
    doc = _doc()
    assert doc["citation_summary"]["supported_pct"] == 29  # 2 of 7 judged, not 2 of 10
    assert "2 of 7" in doc["fact_check"]["takeaway"] and "2 of 7" in doc["onepage"]["check_line"]
    assert "3 could not be read" in doc["onepage"]["check_line"]
    for row in doc["fact_check"]["by_model"]:
        assert row["label"] == citation_rate(row)["label"]
    assert "counts once for each" in doc["fact_check"]["denominator_note"]


@pytest.mark.parametrize(
    "breakage, words",
    [
        (lambda d: d["overview"]["totals"].update(verified=11), "citing a source"),
        (lambda d: d["onepage"]["figures"]["evidence"].update(Unchecked=1), "adds up"),
        (lambda d: d["comparison"].update(single=34, multi=20), "from one model"),
        (lambda d: d["pages"]["executive_summary"].update(body="As C0042 shows"), "C0042"),
        (lambda d: d["citation_summary"].update(supported_pct=20), "Citation support"),
    ],
)
def test_gate_blocks_each_contradiction(breakage, words):
    doc = _doc()
    check_report(doc)
    broken = copy.deepcopy(doc)
    breakage(broken)
    with pytest.raises(ReportInconsistency, match=words):
        check_report(broken)


def test_gate_reads_the_chart():
    doc = _doc()
    chart = reproduction_matrix_svg(doc["comparison"])
    assert not find_problems(doc, {"model_heatmap": chart})
    assert find_problems(doc, {"model_heatmap": chart.replace("(40)", "(34)")})


def test_onepage_has_three_plus_three_and_full_priority_detail():
    sheet = _doc()["onepage"]
    assert len(sheet["priority"]) == 3 and len(sheet["queue"]) == 3
    assert not {r["id"] for r in sheet["priority"]} & {r["id"] for r in sheet["queue"]}
    for row in sheet["priority"]:
        assert row["claim"] and row["evidence"] and row["implications"] and row["missing"] and row["action"]
        assert not row["implications"].lower().startswith("if true")


# ---------------------------------------------------------------- live links


def test_live_link_prefers_the_whole_scan_and_labels_a_partial_map_honestly():
    maps = [{"href": "https://moyomap.com/workspace?project=m1", "label": "GPT view"}]
    full = build_live({"investigation": {"href": "https://moyomap.com/maps/all"}, "maps": maps})
    assert full["href"].endswith("/maps/all") and full["kind"] == "full" and "<svg" in full["qr"]
    part = build_live({"maps": maps})
    assert part["href"] == "https://moyomap.com/maps/m1"
    assert "full" not in part["label"] and "GPT view" in part["detail"]
    assert build_live({})["href"] == ""


def test_unsafe_links_are_dropped():
    for bad in ("javascript:alert(1)", "http://x.example", 'https://x.example/"onclick', "https://a@b.example/"):
        assert safe_url(bad) == ""
    assert public_map_href("https://moyomap.com/workspace?project=a&claim=C0001") == (
        "https://moyomap.com/maps/a?claim=C0001"
    )


# ---------------------------------------------------------------- change report


def _pair():
    now = _report()
    then = copy.deepcopy(now)
    then["generated_at"] = "2026-06-01T00:00:00Z"
    then["findings"] = then["findings_all"] = then["findings"][5:] + [_finding(90, url=True)]
    return now, then


def test_changes_cover_the_six_questions_and_add_up():
    now, then = _pair()
    now["findings"][10]["citation_checks"] = [{"outcome": "supported"}]
    now["findings"][11]["citation_checks"] = [{"outcome": "contradicted"}]
    now["findings"][12]["claim"] = now["findings"][12]["claim"].replace("lawsuit 12", "lawsuit 13")
    now["companion_maps"] = {"baseline_history": {"href": "https://moyomap.com/maps/old", "changes": [
        {"createdAt": "2026-07-01T00:00:00Z", "changes": [{"field": "claim", "before": "Old text", "after": "New text"}]}]}}
    out = build_changes(now, then)
    assert out["new"]["count"] == 5
    assert out["generation"]["dropped"]["count"] == 1
    assert [r["id"] for r in out["strengthened"]["rows"]] == ["CL510"]
    kinds = {r["kind"]: r for r in out["disproved"]["rows"]}
    assert kinds["Failed a source check"]["id"] == "CL511" and "contradicts" in kinds["Failed a source check"]["note"]
    assert kinds["Corrected by a reviewer"]["before"] == "Old text"
    assert [r["id"] for r in out["generation"]["reworded"]["rows"]] == ["CL512"]
    assert out["outstanding"]["rows"][0]["note"] == "Open since 1 June 2026"
    assert {r["name"] for r in out["exposure"]["languages"]} == {"English"}
    # A claim the models stopped returning is not called disproved.
    assert _claim(90) not in json.dumps(out["disproved"])
    assert check_changes(out, build_drift(now, then)) == []
    assert check_changes(out, {"new": 99})


def test_a_model_missing_from_one_run_has_no_number_rather_than_zero():
    now, then = _pair()
    for row in then["findings"]:
        row["source_models"] = [m for m in row["source_models"] if "Qwen" not in m] or [MODELS[0]]
    out = build_changes(now, then)
    qwen = next(r for r in out["exposure"]["models"] if r["name"] == "Qwen")
    assert qwen["before"] is None and qwen["change"] is None and "Not in the earlier" in qwen["note"]
    assert any("roster changed" in c for c in out["caveats"])


def test_language_tags_are_not_confused_with_vendors():
    now, then = _pair()
    now["findings"][20]["source_models"] = ["Claude (Anthropic Sonnet) (French)"]
    now["findings"][21]["source_models"] = ["Claude (Anthropic Sonnet)"]
    names = {r["name"] for r in build_changes(now, then)["exposure"]["languages"]}
    assert names == {"English", "French"}


def test_a_reviewers_verdict_reaches_the_findings_evidence_level(monkeypatch):
    """The summary counted human verdicts that the findings never received."""
    from pipeline import factcheck
    from pipeline.dimensions import evidence_level

    row = {"claim_id": "C1", "url": "https://example.com/a", "outcome": "unsupported", "checked_by": "human"}
    monkeypatch.setattr(factcheck, "check_citations", lambda *a, **k: [row, {**row, "outcome": "supported", "checked_by": "ai"}])
    report = {"findings": [{"claim_id": "C1", "claim": "x"}]}
    factcheck.apply_fact_check(report)
    level, _note, human = evidence_level(report["findings"][0])
    assert (level, human) == ("Unsupported", True)
