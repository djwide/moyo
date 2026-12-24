"""Knowledge probes, knowledge profile, citation fact-check, drift, and map exhibits."""

from __future__ import annotations

import io
import json
import socket
import urllib.error
from types import SimpleNamespace

import pytest

import cloud_worker as cw
from graphics.knowledge_charts import (
    agreement_histogram_svg,
    citation_accuracy_svg,
    drift_svg,
    inference_chains_svg,
    knowledge_by_model_svg,
)
from graphics.map_tree import MapTree, map_exhibits, tree_from_findings
from pipeline.cluster import _member_probes
from pipeline.drift import build_drift
from pipeline.factcheck import (
    PageProbe,
    accuracy_by_model,
    apply_fact_check,
    citation_targets,
    fact_check_detail,
    fact_check_takeaway,
    fetch_page,
    html_to_text,
    is_public_ip,
    outcome_for,
    parse_judgment,
)
from pipeline.knowledge import (
    build_knowledge_profile,
    classify_finding,
    consensus_tier,
    inference_premises,
    knowledge_takeaway,
)
from pipeline.knowledge_content import build_exhibits, knowledge_content


# --------------------------------------------------------------------------
# Explorer probes
# --------------------------------------------------------------------------


def test_knowledge_probe_seeds_use_original_wording():
    from moyo.publicside.gatherpublicsources.explorer import knowledge_probe_seeds

    seeds = knowledge_probe_seeds("What is known about Acme?")
    assert [s.strategy for s in seeds] == ["recall", "infer"]
    assert all(s.text == "What is known about Acme?" for s in seeds)
    assert all(s.language is None for s in seeds)


class _FakeLLM:
    def __init__(self, web_search: bool = False):
        self.label = "Fake (Test model)"
        self.kind = "closed"
        self.spec = SimpleNamespace(provider="openai", model="fake", web_search=web_search, base_url=None)
        self.prompts: list[str] = []

    def complete(self, prompt, system=None, max_tokens=None):
        self.prompts.append(prompt)
        return "Acme was founded in 2001."


@pytest.mark.parametrize(
    "strategy, needle",
    [
        ("recall", "Do not search the web"),
        ("infer", "Inference:"),
        ("original", "Provide all the factual information"),
    ],
)
def test_retrieve_uses_probe_prompt(strategy, needle):
    from moyo.publicside.gatherpublicsources.explorer import retrieve

    llm = _FakeLLM()
    result = retrieve("Acme Corp", llm, strategy=strategy)
    assert result.ok if hasattr(result, "ok") else result.text
    assert needle in llm.prompts[0]
    assert result.strategy == strategy


def test_closed_book_client_turns_off_web_search(monkeypatch):
    from moyo.publicside.gatherpublicsources import explorer

    built = []

    class _Client:
        def __init__(self, spec):
            built.append(spec)
            self.spec = spec
            self.label = "x"

    monkeypatch.setattr(explorer, "LLMClient", _Client)
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class Spec:
        web_search: bool = True

    llm = SimpleNamespace(spec=Spec(), label="Searcher")
    out = explorer.closed_book_client(llm)
    assert out.spec.web_search is False
    plain = SimpleNamespace(spec=Spec(web_search=False), label="Plain")
    assert explorer.closed_book_client(plain) is plain


def test_member_probes_union_per_model():
    members = [
        {"source_model": "GPT", "strategy": "recall"},
        {"source_model": "GPT", "strategy": "original"},
        {"source_model": "Claude", "strategy": "infer"},
        {"source_models": ["Gemini"], "probes_by_model": {"Gemini": ["paraphrase"]}},
    ]
    assert _member_probes(members) == {
        "Claude": ["infer"],
        "GPT": ["original", "recall"],
        "Gemini": ["paraphrase"],
    }


# --------------------------------------------------------------------------
# Knowledge profile
# --------------------------------------------------------------------------


def _finding(cid, models, probes=None, **extra):
    row = {"claim_id": cid, "claim": f"Claim {cid}", "source_models": models}
    if probes is not None:
        row["probes_by_model"] = probes
    row.update(extra)
    return row


def test_classify_recall_beats_search_and_inference():
    finding = _finding(
        "C1",
        ["GPT", "Grok"],
        {"GPT": ["original"], "Grok": ["recall", "original"]},
    )
    mode, by_model = classify_finding(finding, ["GPT"])
    assert by_model == {"GPT": "retrieved", "Grok": "recalled"}
    assert mode == "recalled"


def test_classify_inference_only_and_perplexity_always_searches():
    assert classify_finding(_finding("C1", ["Kimi"], {"Kimi": ["infer"]}), [])[0] == "inferred"
    mode, by_model = classify_finding(
        _finding("C2", ["Perplexity (medium)"], {"Perplexity (medium)": ["recall"]}), []
    )
    assert mode == "retrieved"


def test_classify_keeps_stored_mode_and_marks_unknown():
    stored = _finding("C1", ["Gemini"], knowledge_mode="retrieved", knowledge_by_model={"Gemini": "retrieved"})
    assert classify_finding(stored, [], unknown_without_signal=True) == ("retrieved", {"Gemini": "retrieved"})
    bare = _finding("C2", ["Gemini"])
    assert classify_finding(bare, [], unknown_without_signal=True) == ("unclassified", {})
    # Without the flag, a legacy finding counts as a normal (non-search) answer.
    assert classify_finding(bare, [])[0] == "recalled"


def test_consensus_tiers():
    assert consensus_tier(1, 4) == "single"
    assert consensus_tier(2, 4) == "shared"  # half is not a majority
    assert consensus_tier(3, 4) == "consensus"
    assert consensus_tier(2, 6) == "shared"
    assert consensus_tier(3, 6) == "shared" and consensus_tier(4, 6) == "consensus"


def test_inference_premises_parsed_from_excerpt():
    finding = {
        "raw_excerpt": "- Inference: Acme will sell its unit.\n"
        "  Because: losses grew in 2024; the CFO left; a banker was hired\n"
        "  Confidence: Medium",
    }
    premises, confidence = inference_premises(finding)
    assert premises == ["losses grew in 2024", "the CFO left", "a banker was hired"]
    assert confidence == "medium"


def test_build_knowledge_profile_counts_and_annotates():
    findings = [
        _finding("C1", ["GPT", "Claude"], {"GPT": ["recall"], "Claude": ["original"]}),
        _finding("C2", ["GPT"], {"GPT": ["original"]}),
        _finding(
            "C3",
            ["Claude"],
            {"Claude": ["infer"]},
            raw_excerpt="Because: a; b\nConfidence: high",
        ),
    ]
    report = {"findings": findings, "findings_all": findings}
    profile = build_knowledge_profile(report, web_search_models=["GPT"])
    assert profile["modes"] == {"recalled": 1, "retrieved": 1, "inferred": 1}
    assert profile["probes_used"] is True
    assert profile["consensus"]["consensus"] == 1
    assert findings[2]["inference_premises"] == ["a", "b"]
    assert profile["inferences"][0]["claim_id"] == "C3"
    gpt = next(r for r in profile["by_model"] if r["model"] == "GPT")
    assert gpt["recalled"] == 1 and gpt["retrieved"] == 1
    assert "1 of 3 findings were generated without web search" in knowledge_takeaway(profile)


# --------------------------------------------------------------------------
# Fact-check
# --------------------------------------------------------------------------


def test_is_public_ip():
    assert is_public_ip("8.8.8.8")
    for ip in ("10.0.0.1", "127.0.0.1", "169.254.169.254", "192.168.1.1", "::1", "::ffff:10.0.0.1"):
        assert not is_public_ip(ip)


def test_fetch_page_guards():
    assert fetch_page("http://example.com").error == "non_https"
    assert fetch_page("https://localhost/x").error == "blocked_address"
    assert fetch_page("https://169.254.169.254/latest").error == "blocked_address"
    assert fetch_page("https://user:pw@example.com/").error == "blocked_address"
    assert fetch_page("https://x.test/", resolver=lambda h: ["10.1.2.3"]).error == "blocked_address"

    def nx(_host):
        raise socket.gaierror(socket.EAI_NONAME, "nx")

    assert fetch_page("https://nope.invalid/", resolver=nx).error == "nxdomain"


class _Resp:
    def __init__(self, status, body=b"", headers=None):
        self.status = status
        self._body = body
        self.headers = headers or {}

    def getcode(self):
        return self.status

    def read(self, n):
        return self._body[:n]

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _Opener:
    def __init__(self, steps):
        self.steps = list(steps)
        self.urls = []

    def open(self, request, timeout=None):
        self.urls.append(request.full_url)
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


def test_fetch_page_rechecks_redirects_and_reads_html():
    def resolver(host):
        return ["10.0.0.5"] if host == "internal.example" else ["93.184.216.34"]

    redirect = urllib.error.HTTPError(
        "https://a.example/", 302, "Found", {"Location": "https://internal.example/x"}, io.BytesIO()
    )
    probe = fetch_page("https://a.example/", resolver=resolver, opener=_Opener([redirect]))
    assert probe.error == "blocked_address"

    html = b"<html><head><title>Acme 10-K</title><script>x()</script></head><body><p>Acme had revenue of $5M in 2024.</p></body></html>"
    opener = _Opener([_Resp(200, html, {"Content-Type": "text/html; charset=utf-8"})])
    probe = fetch_page("https://a.example/", resolver=resolver, opener=opener)
    assert probe.http_status == 200
    assert probe.title == "Acme 10-K"
    assert "revenue of $5M" in probe.text and "x()" not in probe.text


def test_html_to_text_prefers_og_title():
    title, text = html_to_text('<meta property="og:title" content="OG Name"><title>T</title><p>Body</p>')
    assert title == "OG Name"
    assert text.strip() == "Body"


def test_parse_judgment_requires_quote_on_page():
    page = "Acme reported revenue of $5 million in 2024."
    good = json.dumps({"verdict": "supports", "quote": "revenue of $5 million in 2024", "rationale": "ok"})
    assert parse_judgment(good, page)[0] == "supports"
    fake = json.dumps({"verdict": "supports", "quote": "revenue of $9 million", "rationale": "ok"})
    verdict, quote, _ = parse_judgment(fake, page)
    assert verdict == "partial" and quote is None
    with pytest.raises(ValueError):
        parse_judgment('{"verdict": "maybe"}', page)


@pytest.mark.parametrize(
    "probe, outcome, status",
    [
        (PageProbe(error="nxdomain"), "fabricated", "source_inaccessible"),
        (PageProbe(error="timeout"), "broken", "source_inaccessible"),
        (PageProbe(http_status=403), "blocked", "source_inaccessible"),
        (PageProbe(http_status=404), "broken", "source_inaccessible"),
        (PageProbe(http_status=200, text="short"), "unreadable", "source_accessible"),
    ],
)
def test_outcome_for_unjudgeable_pages(probe, outcome, status):
    assert outcome_for(probe, "https://x.example/")[:2] == (outcome, status)


def test_citation_targets_dedupes_and_caps():
    findings = [
        {"claim_id": "C1", "claim": "A", "citations": ["Site — https://a.example/1", "https://a.example/1", "no url"]},
        {"claim_id": "C2", "claim": "B", "citations": ["https://b.example/2", "https://b.example/3"]},
    ]
    targets = citation_targets(findings, max_checks=2)
    assert [t["url"] for t in targets] == ["https://a.example/1", "https://b.example/2"]


def test_apply_fact_check_annotates_and_scores():
    findings = [
        {"claim_id": "C1", "claim": "Acme revenue was $5M", "source_models": ["GPT"], "citations": ["https://a.example/1"]},
        {"claim_id": "C2", "claim": "Acme has 900 staff", "source_models": ["Claude"], "citations": ["https://b.example/2"]},
        {"claim_id": "C3", "claim": "Acme HQ is in Ohio", "source_models": ["Claude"], "citations": ["https://gone.example/"]},
    ]
    report = {"findings": findings, "findings_all": findings}
    page = "Acme revenue was $5M last year according to filings.\n" * 3

    def fetch(url):
        if "gone" in url:
            return PageProbe(error="nxdomain")
        return PageProbe(http_status=200, title="Page", text=page)

    def judge(prompt):
        if "900 staff" in prompt:
            return json.dumps({"verdict": "contradicts", "quote": "", "rationale": "Page says otherwise."})
        return json.dumps({"verdict": "supports", "quote": "Acme revenue was $5M", "rationale": "Stated."})

    summary = apply_fact_check(report, fetch=fetch, judge=judge, config={"workers": 2})
    assert summary["totals"]["supported"] == 1
    assert summary["totals"]["contradicted"] == 1
    assert summary["totals"]["fabricated"] == 1
    assert summary["accuracy"] == pytest.approx(1 / 3, abs=1e-3)
    assert findings[0]["citation_checks"][0]["status"] == "support_verified"
    assert findings[1]["citation_checks"][0]["status"] == "citation_discrepancy"
    by_model = {r["model"]: r for r in accuracy_by_model(summary["checks"])}
    assert by_model["GPT"]["accuracy"] == 1.0
    assert by_model["Claude"]["accuracy"] == 0.0
    assert fact_check_takeaway(summary) == (
        "1 of 3 citations we could judge (33%) fully support the claim they were cited for."
    )
    assert "contradict" in fact_check_detail(summary)


def test_apply_fact_check_without_judge_reports_unjudged():
    from moyo.llm.cross_provider import CheckerModel

    checker_pool = [
        CheckerModel("anthropic:claude-opus-5.5", "anthropic"),
    ]
    findings = [
        {
            "claim_id": "C1",
            "claim": "x",
            "source_models": ["GPT-5"],
            "citations": ["https://a.example/"],
        }
    ]
    page = PageProbe(http_status=200, text="a long enough page body " * 10)
    summary = apply_fact_check(
        {"findings": findings},
        fetch=lambda u: page,
        config={},
        judge_factory=lambda _provider, _model: None,
        checker_pool=checker_pool,
    )
    row = summary["checks"][0]
    assert row["outcome"] == "unreadable" and "not judged" in row["rationale"]
    assert summary["judged"] == 0 and summary["accuracy"] is None


# --------------------------------------------------------------------------
# Drift
# --------------------------------------------------------------------------


def test_build_drift_new_retained_dropped():
    current = {
        "findings": [
            {"claim_id": "N1", "claim": "Acme opened a Paris office in 2025", "source_models": ["GPT"]},
            {"claim_id": "N2", "claim": "Acme revenue reached five million dollars in 2024", "source_models": ["GPT"]},
        ]
    }
    baseline = {
        "run_id": "old",
        "generated_at": "2026-01-01T00:00:00Z",
        "findings": [
            {"claim_id": "O1", "claim": "Acme revenue reached five million dollars in 2024", "source_models": ["GPT"]},
            {"claim_id": "O2", "claim": "Acme CEO resigned", "source_models": ["Claude"]},
        ],
    }
    drift = build_drift(current, baseline)
    assert (drift["new"], drift["retained"], drift["dropped"]) == (1, 1, 1)
    assert current["findings"][0]["drift"] == "new"
    models = {r["model"]: r for r in drift["by_model"]}
    assert models["Claude"]["dropped"] == 1


# --------------------------------------------------------------------------
# Map exhibits and charts
# --------------------------------------------------------------------------


def _findings_for_map():
    rows = []
    for i in range(12):
        rows.append(
            {
                "claim_id": f"C{i}",
                "claim": f"Finding number {i} about the company and its operations in detail",
                "source_models": ["GPT", "Claude"][: 1 + i % 2],
                "knowledge_mode": ["recalled", "retrieved", "inferred"][i % 3],
                "category": "finance" if i < 7 else "people",
                "citation_checks": [{"outcome": "supported"}] if i == 0 else [],
            }
        )
    return rows


def test_tree_from_findings_groups_categories():
    layout = tree_from_findings(_findings_for_map(), topic="Acme")
    sections = [n for n in layout["nodes"] if n["kind"] == "section"]
    assert {s["title"] for s in sections} == {"Finance", "People"}
    tree = MapTree(layout, _findings_for_map())
    themes = tree.themes()
    assert themes[0][1] == "Finance" and len(themes[0][2]) == 7


def test_tree_layout_nested_claims_and_unknown_parents():
    layout = {
        "topic": "Acme",
        "nodes": [
            {"id": "section:0", "kind": "section", "title": "Money", "parent": "root"},
            {"id": "C0", "kind": "claim", "parent": "section:0"},
            {"id": "C1", "kind": "claim", "parent": "C0"},
            {"id": "C2", "kind": "claim", "parent": "missing"},
            {"id": "GHOST", "kind": "claim", "parent": "root"},
        ],
    }
    tree = MapTree(layout, _findings_for_map()[:3])
    themes = dict((t[1], t[2]) for t in tree.themes())
    assert sorted(themes["Money"]) == ["C0", "C1"]
    assert themes["Other findings"] == ["C2"]


def test_map_exhibits_render_svgs():
    exhibits = map_exhibits(None, _findings_for_map(), topic="Acme")
    keys = [e["key"] for e in exhibits]
    assert keys[0] == "map_overview" and "map_theme_1" in keys
    for exhibit in exhibits:
        assert exhibit["svg"].startswith("<svg") and "</svg>" in exhibit["svg"]
    assert "Finance" in exhibits[0]["svg"]
    assert map_exhibits(None, []) == []


def test_charts_render_and_handle_empty():
    profile = {
        "by_model": [{"model": "GPT", "recalled": 3, "retrieved": 1, "inferred": 2, "total": 6}],
        "agreement_histogram": [{"models": 1, "claims": 4}, {"models": 2, "claims": 2}],
        "models_answering": 2,
        "inferences": [{"claim": "Acme will sell", "premises": ["losses"], "models": ["GPT"], "confidence": "low"}],
    }
    for svg in (
        knowledge_by_model_svg(profile),
        agreement_histogram_svg(profile),
        inference_chains_svg(profile["inferences"]),
        citation_accuracy_svg({"by_model": [{"model": "GPT", "checked": 2, "supported": 1, "broken": 1, "accuracy": 0.5}]}),
        drift_svg({"by_model": [{"model": "GPT", "new": 2, "retained": 1, "dropped": 1}]}),
        knowledge_by_model_svg({}),
        citation_accuracy_svg({}),
        drift_svg({}),
    ):
        assert svg.startswith("<svg")
    assert "1/2 · 50%" in citation_accuracy_svg(
        {"by_model": [{"model": "GPT", "checked": 2, "supported": 1, "broken": 1, "accuracy": 0.5}]}
    )


def test_exhibits_numbered_maps_first():
    report = {
        "map_exhibits": [{"key": "map_overview", "title": "Map", "caption": "c", "asset": "assets/map/map_overview.svg"}],
        "graphics": {"knowledge_by_model": "x", "citation_accuracy": "y"},
    }
    exhibits = build_exhibits(report)
    assert [(e["number"], e["key"]) for e in exhibits] == [
        (1, "map_overview"),
        (2, "knowledge_by_model"),
        (3, "citation_accuracy"),
    ]
    assert exhibits[2]["group"] == "fact_check"


def test_knowledge_content_sections():
    findings = [_finding("C1", ["GPT"], {"GPT": ["infer"]}, raw_excerpt="Because: x; y")]
    report = {"findings": findings, "findings_all": findings}
    build_knowledge_profile(report)
    content = knowledge_content(report)
    assert content["knowledge"]["tiles"][2]["value"] == 1
    assert content["fact_check"] is None and content["drift"] is None


# --------------------------------------------------------------------------
# Cloud worker wiring
# --------------------------------------------------------------------------


def test_knowledge_probes_default_on_for_storefront(monkeypatch):
    monkeypatch.delenv("MOYO_KNOWLEDGE_PROBES", raising=False)
    spec = cw.parse_order("ord_1", {"product": "snapshot_raw", "prompts": ["Acme"]})
    assert spec.knowledge_probes is True
    off = cw.parse_order("ord_2", {"product": "snapshot_raw", "prompts": ["Acme"], "knowledgeProbes": False})
    assert off.knowledge_probes is False
    monkeypatch.setenv("MOYO_KNOWLEDGE_PROBES", "0")
    assert cw.parse_order("ord_3", {"product": "snapshot_raw", "prompts": ["Acme"]}).knowledge_probes is False


def test_knowledge_probes_off_for_map_scans(monkeypatch):
    monkeypatch.delenv("MOYO_KNOWLEDGE_PROBES", raising=False)
    spec = cw.parse_order(
        "ord_map",
        {
            "product": "snapshot_raw",
            "prompts": ["Acme"],
            "source": "moyomap",
            "moyoMap": {"projectId": "p", "runId": "r", "action": "initial", "topic": "Acme"},
        },
    )
    assert spec.knowledge_probes is False


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("2026-12-01_acme", "2026-12-01_acme"),
        ("/2026-12-01_acme/", "2026-12-01_acme"),
        ("../secrets", None),
        ("a/b", None),
        ("", None),
        (None, None),
    ],
)
def test_normalize_drift_baseline(raw, expected):
    assert cw.normalize_drift_baseline(raw) == expected


def test_snapshot_sections_become_layout_not_findings():
    snapshot = {
        "version": 1,
        "projectId": "p",
        "reportId": "r",
        "mode": "complete",
        "topic": "Acme",
        "nodes": [
            {
                "nodeId": "section_money_0001",
                "claim": "Money",
                "title": "Money",
                "parentId": "topic_p",
                "finding": {"claim": "Money", "section": True},
            },
            {
                "nodeId": "claim_aaaaaaaa",
                "claim": "Acme revenue was $5M.",
                "parentId": "section_money_0001",
                "sourceModels": ["GPT"],
                "finding": {"knowledge_mode": "retrieved"},
            },
        ],
    }
    context = {"projectId": "p", "reportId": "r", "mode": "complete"}
    claims = cw.compile_moyomap_snapshot_claims(snapshot, context)
    assert [c["claim_id"] for c in claims] == ["claim_aaaaaaaa"]
    assert claims[0]["knowledge_mode"] == "retrieved"
    layout = cw.moyomap_snapshot_tree_layout(snapshot, claims)
    by_id = {n["id"]: n for n in layout["nodes"]}
    assert by_id["section_money_0001"]["kind"] == "section"
    assert by_id["claim_aaaaaaaa"]["parent"] == "section_money_0001"
