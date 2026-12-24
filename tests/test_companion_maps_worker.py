"""Companion maps on the worker side: cross-provider picker, provider-aware
fact-check, MoyoMap API client, slice selection, and the companion step.
No network: the API client talks to a local fake server."""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
for extra in (REPO, REPO / "reports"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from moyo.llm.cross_provider import (  # noqa: E402
    CheckerModel,
    checker_pool,
    claim_providers,
    normalize_source_label,
    pick_cross_provider_checker,
    provider_for_model,
)
from moyo.moyomap_client import MoyoMapApiError, MoyoMapClient, idempotency_key  # noqa: E402
from moyo import companion_build as cb  # noqa: E402

POOL = [
    CheckerModel("openai:gpt-6.2-astra", "openai"),
    CheckerModel("anthropic:claude-opus-5.5", "anthropic"),
    CheckerModel("custom:gemini-4-hydrogen", "google"),
    CheckerModel("custom:grok-4.7", "xai"),
]


# --------------------------------------------------------------------------
# Picker
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name, provider",
    [
        ("ChatGPT (OpenAI gpt-4o)", "openai"),
        ("openai:gpt-6.2-astra", "openai"),
        ("Claude (Anthropic Opus 5) (Spanish)", "anthropic"),
        ("custom:gemini-4-hydrogen", "google"),
        ("Gemma 4 31B (Google, open)", "google"),
        ("Grok (xAI grok-4.5)", "xai"),
        ("DeepSeek V4 Pro", "deepseek"),
        ("Venice Uncensored (Dolphin Mistral 24B)", "mistral"),
        ("Llama 4 Maverick", "meta"),
        ("custom:meta/muse-spark-open", "meta"),
        ("Qwen (Alibaba qwen-plus)", "other"),
        ("", "other"),
    ],
)
def test_provider_for_model(name, provider):
    assert provider_for_model(name) == provider


def test_language_suffix_is_dropped():
    assert normalize_source_label("Claude (Anthropic Opus 5) (Spanish)") == "Claude (Anthropic Opus 5)"
    assert normalize_source_label("Llama 4 Maverick") == "Llama 4 Maverick"


def test_pool_from_env_keeps_one_checker_per_provider():
    pool = checker_pool("openai:gpt-6.2-astra, openai:gpt-6.2-sol ,anthropic:claude-opus-5.5")
    assert [(p.model, p.provider) for p in pool] == [
        ("openai:gpt-6.2-astra", "openai"),
        ("anthropic:claude-opus-5.5", "anthropic"),
    ]
    assert {p.provider for p in checker_pool("")} == {"openai", "anthropic", "google", "xai"}


def test_picker_excludes_every_source_provider():
    picked = pick_cross_provider_checker(
        ["ChatGPT (OpenAI gpt-4o)", "Gemini (Google gemini-3.1)"], POOL, n=4, seed="C1"
    )
    assert {p.provider for p in picked} == {"anthropic", "xai"}


def test_picker_returns_nothing_when_all_providers_stated_the_claim():
    models = ["GPT-5", "Claude Opus", "Gemini 3", "Grok 4"]
    assert pick_cross_provider_checker(models, POOL, n=2, seed="C1") == []


def test_picker_unknown_source_excludes_nothing():
    assert claim_providers(["Qwen (Alibaba qwen-plus)"]) == set()
    assert len(pick_cross_provider_checker(["Qwen (Alibaba qwen-plus)"], POOL, n=4, seed="x")) == 4


def test_picker_is_deterministic_and_respects_load():
    first = pick_cross_provider_checker(["GPT-5"], POOL, n=3, seed="claim-7")
    again = pick_cross_provider_checker(["GPT-5"], POOL, n=3, seed="claim-7")
    assert first == again
    busy = {first[0].provider: 5}
    shifted = pick_cross_provider_checker(["GPT-5"], POOL, n=1, seed="claim-7", load=busy)
    assert shifted[0].provider != first[0].provider


# --------------------------------------------------------------------------
# Fact-check: never judged by the claim's own provider
# --------------------------------------------------------------------------


def test_fact_check_uses_cross_provider_judges():
    from pipeline.factcheck import PageProbe, accuracy_by_model, apply_fact_check

    findings = [
        {"claim_id": "C1", "claim": "Acme revenue was $5M", "source_models": ["ChatGPT (OpenAI gpt-4o)"],
         "citations": ["https://a.example/1"]},
        {"claim_id": "C2", "claim": "Acme revenue was $5M too", "source_models": ["Claude (Anthropic Sonnet)"],
         "citations": ["https://a.example/2"]},
        {"claim_id": "C3", "claim": "Acme revenue was $5M again",
         "source_models": ["Gemini (Google gemini-3.1)", "Grok (xAI grok-4.5)"],
         "citations": ["https://a.example/3"]},
        {"claim_id": "C4", "claim": "Everyone agrees on Acme",
         "source_models": ["GPT-5", "Claude Opus", "Gemini 3", "Grok 4"],
         "citations": ["https://a.example/4"]},
    ]
    report = {"findings": findings, "findings_all": findings}
    page = PageProbe(http_status=200, title="P", text="Acme revenue was $5M last year per filings.\n" * 4)
    calls: list[tuple[str, str]] = []

    def factory(provider, model):
        def judge(prompt):
            calls.append((provider, model))
            return json.dumps({"verdict": "supports", "quote": "Acme revenue was $5M", "rationale": "ok"})
        return judge

    summary = apply_fact_check(
        report, fetch=lambda url: page, judge_factory=factory, checker_pool=POOL, config={"workers": 2}
    )
    rows = {r["claim_id"]: r for r in summary["checks"]}
    for cid, row in rows.items():
        stated = claim_providers(next(f["source_models"] for f in findings if f["claim_id"] == cid))
        if row["checker_provider"]:
            assert row["checker_provider"] not in stated
            assert row["independence"] == "cross_provider"
    assert rows["C3"]["checker_provider"] in {"openai", "anthropic"}
    assert rows["C4"]["independence"] == "none"
    assert rows["C4"]["checker_model"] is None
    assert "not judged" in rows["C4"]["rationale"]
    assert summary["no_independent_checker"] == 1
    assert all(p != "none" for p, _ in calls)
    # The unjudged row never feeds a model's score.
    by_model = {r["model"]: r for r in accuracy_by_model(summary["checks"])}
    assert "GPT-5" not in by_model and "Claude Opus" not in by_model
    assert findings[0]["citation_checks"][0]["checker_provider"] == rows["C1"]["checker_provider"]


def test_fact_check_skips_unavailable_checker_and_tries_next_provider():
    from pipeline.factcheck import PageProbe, check_citations

    findings = [{"claim_id": "C1", "claim": "x claim", "source_models": ["GPT-5"],
                 "citations": ["https://a.example/"]}]
    page = PageProbe(http_status=200, text="x claim is stated on this page " * 10)
    seen = []

    def factory(provider, model):
        seen.append(provider)
        if len(seen) == 1:
            return None  # first choice has no key
        return lambda prompt: json.dumps({"verdict": "partial", "quote": "", "rationale": "some"})

    rows = check_citations(findings, fetch=lambda u: page, judge_factory=factory, checker_pool=POOL)
    assert len(seen) == 2 and "openai" not in seen
    assert rows[0]["checker_provider"] == seen[1]
    assert rows[0]["outcome"] == "partial"


# --------------------------------------------------------------------------
# API client against a fake server
# --------------------------------------------------------------------------


class _FakeApi(BaseHTTPRequestHandler):
    requests: list[dict] = []
    fail_next: list[int] = []

    def log_message(self, *args):  # quiet
        pass

    def _reply(self, status, payload, headers=None):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _handle(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"null") if length else None
        type(self).requests.append(
            {"method": self.command, "path": self.path, "body": body,
             "auth": self.headers.get("Authorization"), "idem": self.headers.get("Idempotency-Key")}
        )
        if type(self).fail_next:
            self._reply(type(self).fail_next.pop(0), {"error": "busy", "code": "busy"}, {"Retry-After": "0"})
            return
        if self.path.endswith("/maps/from-scan"):
            if body["slice"].get("model") == "empty":
                self._reply(422, {"error": "Nothing to map.", "code": "empty_slice"})
                return
            self._reply(201, {"map": {"id": "map_1", "status": "ready", "claims": []}, "replayed": False})
            return
        if "/jobs/" in self.path:
            self._reply(200, {"job": {"id": self.path.rsplit("/", 1)[1], "status": "complete"}})
            return
        self._reply(404, {"error": "nope", "code": "not_found"})

    do_GET = _handle
    do_POST = _handle


@pytest.fixture()
def fake_api():
    _FakeApi.requests = []
    _FakeApi.fail_next = []
    server = HTTPServer(("127.0.0.1", 0), _FakeApi)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()


def test_client_sends_bearer_and_idempotency_key(fake_api):
    client = MoyoMapClient("k_test", base_url=fake_api, sleep=lambda s: None)
    out = client.create_map_from_scan("ord_1", {"kind": "model", "model": "GPT-5"}, n="model-gpt-5-abc")
    assert out["map"]["id"] == "map_1"
    req = _FakeApi.requests[-1]
    assert req["path"] == "/api/maps/v1/maps/from-scan"
    assert req["auth"] == "Bearer k_test"
    assert req["idem"] == "ord_1:map:model-gpt-5-abc"
    assert req["body"] == {"orderId": "ord_1", "slice": {"kind": "model", "model": "GPT-5"}}


def test_client_retries_429_and_5xx(fake_api):
    _FakeApi.fail_next = [429, 503]
    sleeps: list[float] = []
    client = MoyoMapClient("k", base_url=fake_api, sleep=sleeps.append)
    assert client.get_job("job_9")["job"]["status"] == "complete"
    assert len(sleeps) == 2
    assert len(_FakeApi.requests) == 3


def test_client_raises_api_error_with_code(fake_api):
    client = MoyoMapClient("k", base_url=fake_api, sleep=lambda s: None)
    with pytest.raises(MoyoMapApiError) as err:
        client.create_map_from_scan("ord_1", {"kind": "model", "model": "empty"}, n=1)
    assert err.value.status == 422 and err.value.code == "empty_slice"
    assert len(_FakeApi.requests) == 1  # 4xx is not retried


def test_idempotency_key_is_api_safe():
    key = idempotency_key("ord_1", "expand", "map/1 node#2")
    assert key == "ord_1:expand:map-1-node-2"
    assert len(idempotency_key("o" * 200, "map", 1)) == 128


def test_client_from_env_needs_key(monkeypatch):
    monkeypatch.delenv("MOYOMAP_REPORTS_API_KEY", raising=False)
    assert MoyoMapClient.from_env() is None
    monkeypatch.setenv("MOYOMAP_REPORTS_API_KEY", "k")
    monkeypatch.setenv("MOYOMAP_API_BASE", "https://staging.example/")
    assert MoyoMapClient.from_env().base_url == "https://staging.example"


# --------------------------------------------------------------------------
# Slice selection from fixtures
# --------------------------------------------------------------------------


def _fixture_scan():
    findings = []
    plan = (
        [("ChatGPT (OpenAI gpt-4o)",)] * 8
        + [("ChatGPT (OpenAI gpt-5)",)] * 2
        + [("Claude (Anthropic Opus 5)",), ("Claude (Anthropic Opus 5) (Spanish)",)] * 3
        + [("Grok (xAI grok-4.5)",)] * 5
        + [("Gemini (Google gemini-3.1)",)] * 4
        + [("Qwen (Alibaba qwen-plus)",)] * 6
    )
    for i, models in enumerate(plan):
        findings.append({"claim_id": f"C{i}", "claim": f"Claim number {i}", "source_models": list(models),
                         "citations": []})
    layout = {
        "version": 1, "root": "root",
        "nodes": [
            {"id": "section:0", "kind": "section", "title": "Litigation", "parent": "root", "depth": 1},
            {"id": "section:1", "kind": "section", "title": "Finance", "parent": "root", "depth": 1},
            {"id": "section:2", "kind": "section", "title": "Tiny", "parent": "root", "depth": 1},
            *[{"id": f"C{i}", "kind": "claim", "parent": "section:0", "depth": 2} for i in range(0, 6)],
            {"id": "C6", "kind": "claim", "parent": "C0", "depth": 3},
            *[{"id": f"C{i}", "kind": "claim", "parent": "section:1", "depth": 2} for i in range(10, 14)],
            {"id": "C20", "kind": "claim", "parent": "section:2", "depth": 2},
            {"id": "C21", "kind": "claim", "parent": "root", "depth": 1},
        ],
    }
    return {"findings_all": findings, "findings": findings[:5]}, layout


def test_model_slices_one_per_provider_ranked_by_claims():
    report, _ = _fixture_scan()
    slices = cb.select_model_slices(report)
    assert [(s["model"], s["provider"], s["claimCount"]) for s in slices] == [
        ("ChatGPT (OpenAI gpt-4o)", "openai", 8),
        ("Claude (Anthropic Opus 5)", "anthropic", 6),
        ("Qwen (Alibaba qwen-plus)", "other", 6),
    ]
    # Gemini (4 claims) is under the minimum; the second OpenAI model is a duplicate vendor.
    assert all("gemini" not in s["model"].lower() for s in cb.select_model_slices(report, max_maps=9))


def test_theme_slices_take_largest_sections_with_nested_claims():
    _, layout = _fixture_scan()
    themes = cb.select_theme_slices(layout)
    assert [(t["sectionId"], t["title"], t["claimCount"]) for t in themes] == [
        ("section:0", "Litigation", 7),
        ("section:1", "Finance", 4),
    ]
    assert "C6" in themes[0]["claimIds"]


def test_top_theme_claims_follow_scan_rank():
    report, layout = _fixture_scan()
    ids = cb.section_claim_ids(layout)["section:1"]
    assert cb.top_theme_claims(report, ids, k=2) == ["Claim number 10", "Claim number 11"]


def test_skip_reasons(monkeypatch):
    monkeypatch.delenv("MOYO_COMPANION_MAPS", raising=False)
    kw = dict(has_client=True, map_pipeline=False, prompt_count=1)
    assert cb.companion_skip_reason(None, **kw) is None
    assert cb.companion_skip_reason(False, **kw) == "order has companionMaps: false"
    assert "API_KEY" in cb.companion_skip_reason(None, **{**kw, "has_client": False})
    assert cb.companion_skip_reason(None, **{**kw, "prompt_count": 2}).startswith("multi-prompt")
    monkeypatch.setenv("MOYO_COMPANION_MAPS", "0")
    assert cb.companion_skip_reason(None, **kw) == "MOYO_COMPANION_MAPS=0"


# --------------------------------------------------------------------------
# Companion build with a fake client
# --------------------------------------------------------------------------


class FakeClient:
    base_url = "https://moyomap.example"

    def __init__(self, report, *, stuck_jobs=()):
        self.report = report
        self.calls: list[tuple] = []
        self.maps: dict[str, dict] = {}
        self.stuck = set(stuck_jobs)
        self.job_n = 0

    def _job(self):
        self.job_n += 1
        return {"job": {"id": f"job{self.job_n}", "status": "queued"}}

    def create_map_from_scan(self, order_id, slice_, *, n, title=None):
        self.calls.append(("create", slice_, n, title))
        map_id = "full" if slice_["kind"] == "full" else f"map{len([m for m in self.maps if m != 'full']) + 1}"
        rows = self.report["findings_all"]
        if slice_["kind"] == "full":
            keep = rows
        elif slice_["kind"] == "model":
            keep = [r for r in rows if any(normalize_source_label(m) == slice_["model"] for m in r["source_models"])]
        else:
            keep = rows[:3]
        self.maps[map_id] = {
            "id": map_id,
            "claims": [
                {"id": f"{map_id}-n{i}", "parentId": "root", "depth": 1, "claim": r["claim"], "title": None,
                 "citations": [], "sourceModels": r["source_models"], "significance": "medium",
                 "number": f"C{i + 1:04d}", "href": f"/maps/{map_id}?claim=C{i + 1:04d}"}
                for i, r in enumerate(keep)
            ],
        }
        return {"map": self.maps[map_id], "replayed": False}

    def get_map(self, map_id):
        return self.maps[map_id]

    def expand(self, map_id, body, *, order_id, n):
        self.calls.append(("expand", map_id, body, n))
        self.maps[map_id]["claims"].append(
            {"id": f"{map_id}-x{len(self.calls)}", "parentId": body["nodeIds"][0], "depth": 2,
             "claim": f"New research {len(self.calls)}", "title": None, "citations": [],
             "sourceModels": ["Grok (xAI grok-4.7)"], "significance": "low"}
        )
        return self._job()

    def start_citation_checks(self, map_id, *, order_id, n, judge_support="cross_provider"):
        self.calls.append(("cite", map_id))
        return self._job()

    def start_second_opinions(self, map_id, *, order_id, n, per_claim=2, claim_ids=None):
        self.calls.append(("opinion", map_id, per_claim))
        return self._job()

    def start_compare(self, map_id, other_ids, *, order_id, n, models=None):
        self.calls.append(("compare", map_id, other_ids, models))
        return {"job": {**self._job()["job"], "compareId": "cmp1"}}

    def get_compare(self, compare_id):
        return {"id": compare_id, "status": "ready", "href": f"/compare/content/{compare_id}",
                "bottomLine": "They differ.", "agreement": [], "disagreement": [], "emphasis": [], "maps": []}

    def get_job(self, job_id):
        return {"job": {"id": job_id, "status": "running" if job_id in self.stuck else "complete"}}

    def citation_checks(self, map_id):
        first = self.maps[map_id]["claims"][0]["id"]
        return {"run": None, "checks": [
            {"nodeId": first, "url": "https://a.example", "status": "support_verified", "support": "supports",
             "checkerModel": "anthropic:claude-opus-5.5", "checkerProvider": "anthropic",
             "independence": "cross_provider", "generatedByModels": ["GPT-5"], "source": "scan"},
            {"nodeId": "zz", "url": "https://b.example", "status": "unverified", "support": None,
             "checkerModel": None, "checkerProvider": None, "independence": "none",
             "generatedByModels": [], "source": "map"},
        ]}

    def second_opinions(self, map_id):
        first = self.maps[map_id]["claims"][0]["id"]
        return {"runs": [{"id": "so1", "model": "custom:grok-4.7", "modelLabel": "Grok", "provider": "xai",
                          "status": "ready", "findings": {first: {"verdict": "contest", "confidence": "high",
                                                                  "reason": "Wrong year", "correction": "2019"}}}],
                "noIndependentReviewer": ["yy"]}


def _builder(client, clock_step=0.0, **kw):
    t = {"now": 0.0}

    def clock():
        t["now"] += clock_step
        return t["now"]

    return cb.CompanionBuilder(client, order_id="ord_1", topic="Acme", clock=clock, sleep=lambda s: None,
                               progress=lambda m: None, **kw)


def test_builder_writes_contract_shape():
    report, layout = _fixture_scan()
    client = FakeClient(report)
    payload = _builder(client).build(report, layout)
    assert payload["version"] == 1 and payload["orderId"] == "ord_1" and payload["topic"] == "Acme"
    assert {e["provider"] for e in payload["checkerPool"]} >= {"openai", "anthropic"}
    kinds = [m["kind"] for m in payload["maps"]]
    assert kinds == ["model", "model", "model", "theme", "theme"]
    model_map = payload["maps"][0]
    assert set(model_map) == {
        "kind", "label", "model", "provider", "theme", "sectionId", "mapId", "href", "status", "expansion",
        "claims", "citationChecks", "secondOpinions", "noIndependentChecker",
    }
    assert model_map["href"] == "https://moyomap.example/maps/map1"
    assert model_map["status"] == "ready" and model_map["expansion"] is None
    assert all(c["origin"] == "scan" for c in model_map["claims"])
    assert model_map["secondOpinions"][0]["findings"][0]["verdict"] == "contest"
    assert model_map["secondOpinions"][0]["reviewerProvider"] == "xai"
    assert model_map["noIndependentChecker"] == ["yy", "zz"]
    theme = payload["maps"][3]
    assert theme["theme"] == "Litigation" and theme["sectionId"] == "section:0"
    assert theme["expansion"]["requested"] == 3 and theme["expansion"]["completed"] == 3
    assert any(c["origin"] == "expansion" for c in theme["claims"])
    # Expansions only on theme maps; checks on every map, two reviewers per claim.
    assert all(call[1] in {"map4", "map5"} for call in client.calls if call[0] == "expand")
    assert sum(1 for call in client.calls if call[0] == "cite") == 5
    assert all(call[2] == 2 for call in client.calls if call[0] == "opinion")
    assert all(call[2]["action"] == cb.EXPAND_ACTION for call in client.calls if call[0] == "expand")
    # One whole-scan map: no deep dive, checks, or second opinions on it.
    full = payload["investigation"]
    assert full["href"] == "https://moyomap.example/maps/full"
    assert len(full["claims"]) == len(report["findings_all"])
    assert full["claims"][0]["href"] == "https://moyomap.example/maps/full?claim=C0001"
    assert not any("full" in call[1:2] for call in client.calls if call[0] != "create")
    # One comparison of the three model maps.
    assert [c for c in client.calls if c[0] == "compare"][0][1:3] == ("map1", ["map2", "map3"])
    assert payload["comparison"]["href"] == "https://moyomap.example/compare/content/cmp1"
    order_rows = cb.order_companion_maps(payload)
    assert order_rows[-1]["kind"] == "full"
    assert order_rows[0] == {"kind": "model", "label": "ChatGPT (OpenAI gpt-4o) view", "mapId": "map1",
                             "href": "https://moyomap.example/maps/map1",
                             "model": "ChatGPT (OpenAI gpt-4o)", "provider": "openai"}


def test_builder_survives_an_api_without_the_new_endpoints():
    report, layout = _fixture_scan()

    class OldApi(FakeClient):
        def create_map_from_scan(self, order_id, slice_, **kw):
            if slice_["kind"] == "full":
                raise MoyoMapApiError(400, "invalid_slice", "unknown slice")
            return super().create_map_from_scan(order_id, slice_, **kw)

        def start_compare(self, *a, **k):
            raise MoyoMapApiError(402, "credits", "no credits")

    payload = _builder(OldApi(report)).build(report, layout)
    assert payload["investigation"] is None and payload["comparison"] is None
    assert len(payload["maps"]) == 5 and len(payload["errors"]) == 2


def test_baseline_map_history_reads_edits_since_the_earlier_report():
    class History:
        base_url = "https://moyomap.example"

        def map_history(self, map_id, *, since=None):
            return {"changes": [{"id": "e1"}], "truncated": False, "asked": (map_id, since)}

    baseline = {"generated_at": "2026-06-01T00:00:00Z", "companion_maps": {"investigation": {"map_id": "m9"}}}
    out = cb.baseline_map_history(History(), baseline)
    assert out["mapId"] == "m9" and out["changes"] == [{"id": "e1"}] and out["since"].startswith("2026-06")
    assert cb.baseline_map_history(History(), {}) is None


def test_builder_marks_partial_when_budget_runs_out():
    report, layout = _fixture_scan()
    client = FakeClient(report, stuck_jobs={"job2"})  # job1 is the comparison; first theme expansion never finishes
    payload = _builder(client, clock_step=100.0, phase_b_budget=250, phase_c_budget=250).build(report, layout)
    theme = payload["maps"][3]
    assert theme["status"] == "partial"
    assert theme["expansion"]["timedOut"] is True and theme["expansion"]["completed"] == 2
    assert any("budget" in e for e in payload["errors"])


def test_idempotency_n_changes_with_the_scan():
    report, layout = _fixture_scan()
    a, b = FakeClient(report), FakeClient(report)
    _builder(a).build(report, layout)
    changed = json.loads(json.dumps(report))
    changed["findings_all"][0]["claim"] = "A different claim"
    _builder(b).build(changed, layout)
    key_a = [c[2] for c in a.calls if c[0] == "create"][1]
    key_b = [c[2] for c in b.calls if c[0] == "create"][1]
    assert key_a != key_b and key_a.startswith("model-")


# --------------------------------------------------------------------------
# run_companion_step (cloud_worker wiring)
# --------------------------------------------------------------------------


class _Bucket:
    name = "bucket"

    def __init__(self):
        self.uploaded: list[str] = []

    def blob(self, path):
        bucket = self

        class _Blob:
            def upload_from_filename(self, filename, content_type=None):
                bucket.uploaded.append(path)

        return _Blob()


def _run_dir(tmp_path):
    report, layout = _fixture_scan()
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "report_data.json").write_text(json.dumps(report))
    (run_dir / "tree_layout.json").write_text(json.dumps(layout))
    (run_dir / "claims.jsonl").write_text("")
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("factcheck:\n  enabled: false\nmap_exhibits:\n  organize: false\n")
    return report, run_dir, cfg


def _spec(**kw):
    import cloud_worker

    return cloud_worker.OrderSpec(order_id="ord_1", prompts=["Acme Corp"], storage_folder="20260101-acme", **kw)


def test_companion_step_skips_cleanly_without_key(tmp_path, monkeypatch):
    import cloud_worker

    monkeypatch.delenv("MOYOMAP_REPORTS_API_KEY", raising=False)
    _, run_dir, cfg = _run_dir(tmp_path)
    marks, stages, notes = [], [], []
    out = cloud_worker.run_companion_step(
        _spec(), run_dir=run_dir, cfg_path=cfg, prompt="Acme Corp",
        ctx=cloud_worker.CompanionContext(bucket=_Bucket(), mark=marks.append),
        progress=notes.append, set_stage=stages.append,
    )
    assert out is None and marks == [] and stages == []
    assert not (run_dir / "companion_maps.json").exists()
    assert any("MOYOMAP_REPORTS_API_KEY" in n for n in notes)


def test_companion_step_respects_order_opt_out(tmp_path):
    import cloud_worker

    _, run_dir, cfg = _run_dir(tmp_path)
    out = cloud_worker.run_companion_step(
        _spec(companion_maps=False), run_dir=run_dir, cfg_path=cfg, prompt="Acme",
        ctx=cloud_worker.CompanionContext(bucket=_Bucket(), mark=lambda f: None),
        progress=lambda m: None, set_stage=lambda s: None, client=object(),
    )
    assert out is None


def test_companion_step_builds_uploads_and_marks(tmp_path, monkeypatch):
    import cloud_worker

    monkeypatch.delenv("MOYO_COMPANION_MAPS", raising=False)
    report, run_dir, cfg = _run_dir(tmp_path)
    bucket, marks, stages = _Bucket(), [], []
    client = FakeClient(report)
    spec = _spec(display_topic="Acme")
    out = cloud_worker.run_companion_step(
        spec, run_dir=run_dir, cfg_path=cfg, prompt="Acme Corp",
        ctx=cloud_worker.CompanionContext(bucket=bucket, mark=marks.append),
        progress=lambda m: None, set_stage=stages.append, client=client,
        builder_factory=lambda c, **kw: cb.CompanionBuilder(c, sleep=lambda s: None, **kw),
    )
    assert out == run_dir / "companion_maps.json"
    payload = json.loads(out.read_text())
    assert len(payload["maps"]) == 5
    assert stages == ["building_maps"]
    prefix = spec.reports_prefix()
    assert sorted(bucket.uploaded) == [
        f"{prefix}/claims.jsonl",
        f"{prefix}/report_data.json",
        f"{prefix}/tree_layout.json",
    ]
    assert marks and len(marks[0]["companionMaps"]) == 6
    # A rebuild reuses the file and calls nothing.
    again = FakeClient(report)
    assert cloud_worker.run_companion_step(
        _spec(), run_dir=run_dir, cfg_path=cfg, prompt="Acme",
        ctx=cloud_worker.CompanionContext(bucket=bucket, mark=marks.append),
        progress=lambda m: None, set_stage=stages.append, client=again,
    ) == out
    assert again.calls == []


def test_companion_step_never_raises(tmp_path):
    import cloud_worker

    _, run_dir, cfg = _run_dir(tmp_path)

    class Boom(FakeClient):
        def create_map_from_scan(self, *a, **k):
            raise RuntimeError("network down")

    out = cloud_worker.run_companion_step(
        _spec(), run_dir=run_dir, cfg_path=cfg, prompt="Acme",
        ctx=cloud_worker.CompanionContext(bucket=_Bucket(), mark=lambda f: None),
        progress=lambda m: None, set_stage=lambda s: None, client=Boom({"findings_all": []}),
    )
    assert out is None


def test_companion_order_flag_parsing():
    import cloud_worker

    assert cloud_worker.normalize_companion_maps_flag(None) is None
    assert cloud_worker.normalize_companion_maps_flag(False) is False
    assert cloud_worker.normalize_companion_maps_flag([{"mapId": "m"}]) is True
    assert "companion_maps.json" in cloud_worker.REBUILD_STAGE_FILES


# --------------------------------------------------------------------------
# Pool: reserved slot for report children
# --------------------------------------------------------------------------


def test_pool_gate_reserves_last_slot_for_report_children():
    import pool_worker

    lookups = []

    def priority_of(order_id):
        lookups.append(order_id)
        return "report_child" if order_id.startswith("child") else ""

    gate = pool_worker.SlotGate(3, 1, priority_of=priority_of)
    assert gate.try_acquire("a", map_run=False) and gate.try_acquire("b", map_run=False)
    assert lookups == []  # classified callers skip the lookup
    assert not gate.try_acquire("c", map_run=False)
    assert gate.try_acquire("child-1")
    assert not gate.try_acquire("child-2", map_run=True)  # full
    gate.release(map_run=True)
    assert gate.try_acquire("x", "report_child")  # hint from the message skips the lookup
    assert lookups == ["child-1"]


def test_pool_nacks_ordinary_order_at_reserved_slot():
    import pool_worker

    class Msg:
        data = json.dumps({"orderId": "ord_late"}).encode()
        acked = nacked = False

        def ack(self):
            self.acked = True

        def nack(self):
            self.nacked = True

    gate = pool_worker.SlotGate(2, 1, priority_of=lambda oid: "")
    assert gate.try_acquire("busy", map_run=False)
    msg, paused, ran = Msg(), [], []
    pool_worker.handle_message(msg, run=lambda oid: ran.append(oid) or 0,
                               claim=lambda oid: pool_worker.OrderClaim("run"), gate=gate, pause=paused.append,
                               kind_of=lambda *_args: pool_worker.SCAN_KIND,
                               maps_waiting=lambda *_args: False)
    assert msg.nacked and not ran and paused
    assert gate.running == 1


def test_expansion_models_one_per_provider_max_three():
    from moyo.companion_build import expansion_models

    picked = expansion_models(
        [
            "openai:gpt-5.5",
            "openai:gpt-5.5-mini",
            "anthropic:claude-opus-5.5",
            "google:gemini-4-pro",
            "xai:grok-4.7",
        ]
    )
    assert picked == ["openai:gpt-5.5", "anthropic:claude-opus-5.5", "google:gemini-4-pro"]
    assert expansion_models([]) == []
