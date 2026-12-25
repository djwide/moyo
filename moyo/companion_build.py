"""Companion MoyoMaps for a storefront report, built from the scan's own results.

Runs inline in the report worker after ``score`` and before ``synthesize``:

* **Phase A, build maps** (no new scan, no LLM): slice the scan's
  ``report_data.json`` / ``tree_layout.json`` into per-model maps and top-theme
  maps through ``POST /maps/from-scan``.
* **Phase B, theme deep dives** (new API calls): ``expand`` the strongest
  claims of each theme map; bounded by a 20-minute budget.
* **Phase C, checks** (new API calls): cross-provider citation checks and
  second opinions on every map; bounded by a 15-minute budget.

Two more things are built for links and comparison displays: one map of the
whole scan (``investigation``, the "full interactive investigation" link) and
one saved comparison of the model maps (``comparison``). Either can be missing.

The result is ``companion_maps.json`` in the run dir (schema in the shared
contract), read by ``reports/pipeline/companion_maps.py``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from moyo.llm.cross_provider import checker_pool, normalize_source_label, provider_for_model
from moyo.moyomap_client import MoyoMapApiError

logger = logging.getLogger(__name__)

COMPANION_FILE = "companion_maps.json"
KILL_SWITCH_ENV = "MOYO_COMPANION_MAPS"

# Expansion action for "deep dive under this claim". Kept in one place in case
# the website settles on a different action name.
EXPAND_ACTION = "investigate"

PHASE_B_BUDGET_SECONDS = 20 * 60
PHASE_C_BUDGET_SECONDS = 15 * 60
COMPARE_BUDGET_SECONDS = 5 * 60
POLL_INTERVAL_SECONDS = 5.0

MAX_MODEL_MAPS = 3
MIN_MODEL_CLAIMS = 5
MAX_THEME_MAPS = 2
EXPAND_PER_THEME = 3
SECOND_OPINIONS_PER_CLAIM = 1

TERMINAL = {"complete", "failed"}


# --------------------------------------------------------------------------
# Gating
# --------------------------------------------------------------------------


def companion_skip_reason(order_flag: Any, *, has_client: bool, map_pipeline: bool, prompt_count: int) -> str | None:
    """Why the companion step does not run, or ``None`` when it should."""
    if map_pipeline:
        return "map pipeline order"
    if order_flag is False:
        return "order has companionMaps: false"
    if (os.environ.get(KILL_SWITCH_ENV) or "").strip().lower() in {"0", "false", "no", "off"}:
        return f"{KILL_SWITCH_ENV}=0"
    if not has_client:
        return "MOYOMAP_REPORTS_API_KEY is not set"
    if prompt_count != 1:
        return "multi-prompt order (companion maps need one scan per order)"
    return None


# --------------------------------------------------------------------------
# Slice selection (pure)
# --------------------------------------------------------------------------


def _findings(report_data: dict[str, Any]) -> list[dict[str, Any]]:
    rows = report_data.get("findings_all") or report_data.get("findings") or []
    return [row for row in rows if isinstance(row, dict)]


def _finding_models(row: dict[str, Any]) -> list[str]:
    models = row.get("source_models") or row.get("sourceModels")
    if isinstance(models, list) and models:
        return [str(m) for m in models if str(m).strip()]
    one = str(row.get("source_model") or "").strip()
    return [one] if one else []


def claim_fingerprint(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).strip()


def select_model_slices(
    report_data: dict[str, Any],
    *,
    max_maps: int = MAX_MODEL_MAPS,
    min_claims: int = MIN_MODEL_CLAIMS,
) -> list[dict[str, Any]]:
    """Up to ``max_maps`` models, one per provider, ranked by claims stated."""
    counts: dict[str, int] = {}
    for row in _findings(report_data):
        for label in {normalize_source_label(m) for m in _finding_models(row)}:
            if label:
                counts[label] = counts.get(label, 0) + 1
    best_by_vendor: dict[str, tuple[str, int]] = {}
    for label, count in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        provider = provider_for_model(label)
        vendor_key = provider if provider != "other" else f"other:{label}"
        if vendor_key not in best_by_vendor:
            best_by_vendor[vendor_key] = (label, count)
    ranked = sorted(best_by_vendor.values(), key=lambda lc: (-lc[1], lc[0]))
    out: list[dict[str, Any]] = []
    for label, count in ranked:
        if count < min_claims:
            continue
        out.append(
            {
                "kind": "model",
                "model": label,
                "provider": provider_for_model(label),
                "claimCount": count,
                "label": f"{label} view",
            }
        )
        if len(out) >= max_maps:
            break
    return out


def _layout_nodes(tree_layout: dict[str, Any]) -> list[dict[str, Any]]:
    nodes = tree_layout.get("nodes") if isinstance(tree_layout, dict) else None
    return [n for n in nodes or [] if isinstance(n, dict)]


def section_claim_ids(tree_layout: dict[str, Any]) -> dict[str, list[str]]:
    """Top-level section id → every claim id placed under it (any depth)."""
    nodes = _layout_nodes(tree_layout)
    root = str(tree_layout.get("root") or "root") if isinstance(tree_layout, dict) else "root"
    parent = {str(n.get("id")): str(n.get("parent") or root) for n in nodes if n.get("id")}
    sections = [
        str(n["id"])
        for n in nodes
        if n.get("kind") == "section" and n.get("id") and str(n.get("parent") or root) == root
    ]
    section_set = set(sections)
    out: dict[str, list[str]] = {sid: [] for sid in sections}
    for node in nodes:
        if node.get("kind") == "section" or not node.get("id"):
            continue
        cur, seen = str(node["id"]), set()
        while cur in parent and cur not in seen:
            seen.add(cur)
            cur = parent[cur]
            if cur in section_set:
                out[cur].append(str(node["id"]))
                break
    return out


def select_theme_slices(tree_layout: dict[str, Any], *, max_maps: int = MAX_THEME_MAPS) -> list[dict[str, Any]]:
    """Largest top-level sections of the scan's claim tree."""
    titles = {
        str(n["id"]): str(n.get("title") or "").strip()
        for n in _layout_nodes(tree_layout)
        if n.get("kind") == "section" and n.get("id")
    }
    claims = section_claim_ids(tree_layout)
    ranked = sorted(
        ((sid, ids) for sid, ids in claims.items() if ids and titles.get(sid)),
        key=lambda item: (-len(item[1]), item[0]),
    )
    return [
        {
            "kind": "theme",
            "sectionId": sid,
            "title": titles[sid],
            "theme": titles[sid],
            "claimIds": ids,
            "claimCount": len(ids),
            "label": f"Theme: {titles[sid]}",
        }
        for sid, ids in ranked[:max_maps]
    ]


def top_theme_claims(
    report_data: dict[str, Any], claim_ids: Iterable[str], *, k: int = EXPAND_PER_THEME
) -> list[str]:
    """Claim texts of the ``k`` best-ranked scan claims in a theme (scan rank order)."""
    wanted = {str(c) for c in claim_ids}
    out = []
    for row in _findings(report_data):
        if str(row.get("claim_id") or "") in wanted and str(row.get("claim") or "").strip():
            out.append(str(row["claim"]))
            if len(out) >= k:
                break
    return out


MAX_EXPAND_MODELS = 3


def expansion_models(retrieval_models: list[str], *, limit: int = MAX_EXPAND_MODELS) -> list[str]:
    """At most one retrieval model per provider (max ``limit``), keeping scan order.

    Theme deep dives otherwise run on every model stored on the map, which can be
    all frontiers; this keeps each expansion to a few distinct vendors.
    """
    from moyo.llm.cross_provider import provider_for_model

    picked: list[str] = []
    seen: set[str] = set()
    for model in retrieval_models:
        model = str(model or "").strip()
        if not model:
            continue
        provider = provider_for_model(model)
        key = model if provider == "other" else provider
        if key in seen:
            continue
        seen.add(key)
        picked.append(model)
        if len(picked) >= limit:
            break
    return picked


def report_fingerprint(report_data: dict[str, Any]) -> str:
    """Short hash of the scan's claims; part of every idempotency key."""
    rows = [(str(r.get("claim_id") or ""), str(r.get("claim") or "")) for r in _findings(report_data)]
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode("utf-8")).hexdigest()[:10]


# --------------------------------------------------------------------------
# Build (phases A–C)
# --------------------------------------------------------------------------


@dataclass
class _MapState:
    slice: dict[str, Any]
    map_id: str
    href: str
    expansion: dict[str, Any] | None = None
    jobs: list[str] = field(default_factory=list)
    job_failed: bool = False
    timed_out: bool = False


def _job_of(payload: dict[str, Any]) -> dict[str, Any]:
    job = payload.get("job") if isinstance(payload, dict) else None
    return job if isinstance(job, dict) else {}


def map_href(base_url: str, map_id: str) -> str:
    """Page for a link-shared map. Companion maps open without signing in."""
    return f"{base_url.rstrip('/')}/maps/{map_id}"


def absolute_href(base_url: str, href: Any) -> str:
    """Site paths from the API as full links; other values are dropped."""
    text = str(href or "").strip()
    if text.startswith("/") and not text.startswith("//"):
        return f"{base_url.rstrip('/')}{text}"
    return text if text.startswith("https://") else ""


def claim_link(base_url: str, map_url: str, claim: dict[str, Any]) -> tuple[str, str]:
    """``(number, href)`` of one live claim. Older API replies carry neither."""
    number = str(claim.get("number") or "")
    href = absolute_href(base_url, claim.get("href"))
    if not href and number and map_url:
        href = f"{map_url}{'&' if '?' in map_url else '?'}claim={number}"
    return number, href


class CompanionBuilder:
    def __init__(
        self,
        client: Any,
        *,
        order_id: str,
        topic: str,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        progress: Callable[[str], None] | None = None,
        phase_b_budget: float = PHASE_B_BUDGET_SECONDS,
        phase_c_budget: float = PHASE_C_BUDGET_SECONDS,
        compare_budget: float = COMPARE_BUDGET_SECONDS,
        poll_interval: float = POLL_INTERVAL_SECONDS,
        retrieval_models: list[str] | None = None,
    ):
        self.client = client
        self.order_id = order_id
        self.topic = topic
        self.clock = clock
        self.sleep = sleep
        self.progress = progress or (lambda msg: logger.info(msg))
        self.phase_b_budget = phase_b_budget
        self.phase_c_budget = phase_c_budget
        self.compare_budget = compare_budget
        self.poll_interval = poll_interval
        self.errors: list[str] = []
        self.expand_models = expansion_models(list(retrieval_models or []))

    # -------------------------------------------------------------- helpers

    def _error(self, msg: str) -> None:
        logger.warning("companion maps: %s", msg)
        self.errors.append(msg)

    def _poll(self, job_ids: list[str], budget: float) -> tuple[dict[str, str], bool]:
        """Poll jobs until all are terminal or the budget runs out.

        Returns ``(status by job id, timed_out)``. Each GET also advances
        second-opinion / citation-check steps on the website.
        """
        status = {jid: "queued" for jid in job_ids if jid}
        deadline = self.clock() + budget
        while True:
            for jid in [j for j, s in status.items() if s not in TERMINAL]:
                try:
                    status[jid] = str(_job_of(self.client.get_job(jid)).get("status") or status[jid])
                except MoyoMapApiError as exc:
                    if exc.status in {404, 403}:
                        status[jid] = "failed"
                    self._error(f"job {jid}: {exc.code}")
            if all(s in TERMINAL for s in status.values()):
                return status, False
            if self.clock() >= deadline:
                return status, True
            self.sleep(self.poll_interval)

    # -------------------------------------------------------------- phase A

    def build_maps(self, slices: list[dict[str, Any]], fingerprint: str) -> list[_MapState]:
        states: list[_MapState] = []
        for s in slices:
            if s["kind"] == "model":
                body = {"kind": "model", "model": s["model"]}
                key = f"model-{claim_fingerprint(s['model']).replace(' ', '-')[:40]}"
            else:
                body = {"kind": "theme", "sectionId": s["sectionId"], "title": s["title"]}
                key = f"theme-{s['sectionId']}"
            title = f"{self.topic}: {s['label']}" if self.topic else s["label"]
            try:
                payload = self.client.create_map_from_scan(
                    self.order_id, body, n=f"{key}-{fingerprint}", title=title[:180]
                )
            except MoyoMapApiError as exc:
                if exc.code == "empty_slice":
                    logger.info("companion maps: %s is empty; skipped", s["label"])
                else:
                    self._error(f"create {s['label']}: {exc.code} {exc.message}")
                continue
            map_obj = payload.get("map") if isinstance(payload, dict) else None
            map_id = str((map_obj or {}).get("id") or "")
            if not map_id:
                self._error(f"create {s['label']}: response had no map id")
                continue
            href = (
                absolute_href(self.client.base_url, payload.get("href") or map_obj.get("href"))
                or map_href(self.client.base_url, map_id)
            )
            states.append(_MapState(slice=s, map_id=map_id, href=href))
            self.progress(f"companion map ready: {s['label']} ({map_id})")
        return states

    # ------------------------------------------- whole investigation, compare

    def build_investigation(self, fingerprint: str) -> dict[str, Any] | None:
        """One map with every finding: the report's main live link.

        It gets no deep dives or second opinions, so it costs no model calls.
        """
        try:
            payload = self.client.create_map_from_scan(
                self.order_id,
                {"kind": "full"},
                n=f"full-{fingerprint}",
                title=(self.topic or "Full investigation")[:180],
            )
            map_obj = payload.get("map") or {}
            map_id = str(map_obj.get("id") or "")
            if not map_id:
                self._error("create full investigation: response had no map id")
                return None
            claims = map_obj.get("claims") or (self.client.get_map(map_id) or {}).get("claims") or []
        except MoyoMapApiError as exc:
            self._error(f"create full investigation: {exc.code} {exc.message}")
            return None
        base = self.client.base_url
        href = absolute_href(base, map_obj.get("href")) or map_href(base, map_id)
        rows = []
        for claim in claims:
            if not isinstance(claim, dict) or not claim.get("claim"):
                continue
            number, link = claim_link(base, href, claim)
            rows.append({"id": claim.get("id"), "claim": claim["claim"], "number": number, "href": link})
        self.progress(f"companion map ready: full investigation ({map_id})")
        return {"mapId": map_id, "href": href, "claims": rows}

    def start_comparison(self, states: list[_MapState], fingerprint: str) -> tuple[str, str] | None:
        """Start one comparison of the model maps. Returns ``(job id, compare id)``."""
        models = [st for st in states if st.slice["kind"] == "model"]
        if len(models) < 2:
            return None
        try:
            job = _job_of(
                self.client.start_compare(
                    models[0].map_id,
                    [st.map_id for st in models[1:]],
                    order_id=self.order_id,
                    n=f"models-{fingerprint}",
                    models=[st.slice["model"] for st in models],
                )
            )
        except MoyoMapApiError as exc:
            self._error(f"compare model maps: {exc.code} {exc.message}")
            return None
        compare_id = str(job.get("compareId") or "")
        return (str(job.get("id") or ""), compare_id) if compare_id else None

    def finish_comparison(self, started: tuple[str, str] | None) -> dict[str, Any] | None:
        if not started:
            return None
        job_id, compare_id = started
        if job_id:
            self._poll([job_id], self.compare_budget)
        try:
            compare = self.client.get_compare(compare_id) or {}
        except MoyoMapApiError as exc:
            self._error(f"read comparison: {exc.code}")
            return None
        if compare.get("status") != "ready":
            self._error(f"comparison of the model maps is {compare.get('status') or 'missing'}; left out")
            return None
        return {**compare, "href": absolute_href(self.client.base_url, compare.get("href"))}

    # -------------------------------------------------------------- phase B

    def expand_themes(self, states: list[_MapState], report_data: dict[str, Any], fingerprint: str) -> None:
        jobs_by_map: dict[str, list[str]] = {}
        for st in states:
            if st.slice["kind"] != "theme":
                continue
            texts = {claim_fingerprint(t) for t in top_theme_claims(report_data, st.slice.get("claimIds") or [])}
            try:
                claims = (self.client.get_map(st.map_id) or {}).get("claims") or []
            except MoyoMapApiError as exc:
                self._error(f"read {st.slice['label']}: {exc.code}")
                claims = []
            node_ids = [str(c["id"]) for c in claims if claim_fingerprint(c.get("claim", "")) in texts][
                :EXPAND_PER_THEME
            ]
            st.expansion = {"requested": len(node_ids), "completed": 0, "timedOut": False}
            for node_id in node_ids:
                try:
                    payload = self.client.expand(
                        st.map_id,
                        {
                            "action": EXPAND_ACTION,
                            "nodeIds": [node_id],
                            **(
                                {"scanScope": {"retrievalModels": self.expand_models, "retrievalWebSearchModels": []}}
                                if self.expand_models
                                else {}
                            ),
                        },
                        order_id=self.order_id,
                        n=f"{st.map_id}-{node_id}-{fingerprint}",
                    )
                except MoyoMapApiError as exc:
                    self._error(f"expand {st.slice['label']}: {exc.code} {exc.message}")
                    continue
                jid = str(_job_of(payload).get("id") or "")
                if jid:
                    jobs_by_map.setdefault(st.map_id, []).append(jid)
        all_jobs = [j for jobs in jobs_by_map.values() for j in jobs]
        if not all_jobs:
            return
        self.progress(f"companion maps: {len(all_jobs)} theme expansion(s) running")
        status, timed_out = self._poll(all_jobs, self.phase_b_budget)
        for st in states:
            jobs = jobs_by_map.get(st.map_id) or []
            if st.expansion is None or not jobs:
                continue
            st.expansion["completed"] = sum(1 for j in jobs if status.get(j) == "complete")
            st.expansion["timedOut"] = bool(timed_out and any(status.get(j) not in TERMINAL for j in jobs))
            if st.expansion["timedOut"] or any(status.get(j) == "failed" for j in jobs):
                st.timed_out = st.timed_out or st.expansion["timedOut"]
                st.job_failed = st.job_failed or any(status.get(j) == "failed" for j in jobs)
        if timed_out:
            self._error("theme expansion budget ran out; theme maps keep their scan claims")

    # -------------------------------------------------------------- phase C

    def run_checks(self, states: list[_MapState], fingerprint: str) -> None:
        jobs: dict[str, list[str]] = {}
        for st in states:
            for kind, start in (
                ("citation-checks", lambda s=st: self.client.start_citation_checks(
                    s.map_id, order_id=self.order_id, n=f"{s.map_id}-{fingerprint}")),
                ("second-opinions", lambda s=st: self.client.start_second_opinions(
                    s.map_id, order_id=self.order_id, n=f"{s.map_id}-{fingerprint}",
                    per_claim=SECOND_OPINIONS_PER_CLAIM)),
            ):
                try:
                    jid = str(_job_of(start()).get("id") or "")
                except MoyoMapApiError as exc:
                    self._error(f"{kind} {st.slice['label']}: {exc.code} {exc.message}")
                    st.job_failed = True
                    continue
                if jid:
                    jobs.setdefault(st.map_id, []).append(jid)
        all_jobs = [j for js in jobs.values() for j in js]
        if not all_jobs:
            return
        self.progress(f"companion maps: {len(all_jobs)} check job(s) running")
        status, timed_out = self._poll(all_jobs, self.phase_c_budget)
        for st in states:
            mine = jobs.get(st.map_id) or []
            if any(status.get(j) == "failed" for j in mine):
                st.job_failed = True
            if timed_out and any(status.get(j) not in TERMINAL for j in mine):
                st.timed_out = True
        if timed_out:
            self._error("check budget ran out; partial check results are used")

    # -------------------------------------------------------------- collect

    def collect(self, st: _MapState, scan_fingerprints: set[str]) -> dict[str, Any]:
        s = st.slice
        entry: dict[str, Any] = {
            "kind": s["kind"],
            "label": s["label"],
            "model": s.get("model"),
            "provider": s.get("provider"),
            "theme": s.get("theme"),
            "sectionId": s.get("sectionId"),
            "mapId": st.map_id,
            "href": st.href,
            "status": "partial" if (st.timed_out or st.job_failed) else "ready",
            "expansion": st.expansion,
            "claims": [],
            "citationChecks": [],
            "secondOpinions": [],
            "noIndependentChecker": [],
        }
        try:
            detail = self.client.get_map(st.map_id) or {}
            entry["claims"] = [
                {
                    "id": c.get("id"),
                    "parentId": c.get("parentId"),
                    "depth": c.get("depth"),
                    "claim": c.get("claim"),
                    "title": c.get("title"),
                    "citations": list(c.get("citations") or []),
                    "sourceModels": list(c.get("sourceModels") or []),
                    "significance": c.get("significance"),
                    "origin": "scan" if claim_fingerprint(c.get("claim", "")) in scan_fingerprints else "expansion",
                    "number": claim_link(self.client.base_url, st.href, c)[0],
                    "href": claim_link(self.client.base_url, st.href, c)[1],
                }
                for c in detail.get("claims") or []
                if isinstance(c, dict)
            ]
        except MoyoMapApiError as exc:
            self._error(f"read {s['label']}: {exc.code}")
            entry["status"] = "partial"
        none_ids: set[str] = set()
        try:
            checks = self.client.citation_checks(st.map_id) or {}
            for c in checks.get("checks") or []:
                if not isinstance(c, dict):
                    continue
                entry["citationChecks"].append(
                    {
                        "nodeId": c.get("nodeId"),
                        "url": c.get("url"),
                        "status": c.get("status"),
                        "support": c.get("support"),
                        "checkerModel": c.get("checkerModel"),
                        "checkerProvider": c.get("checkerProvider"),
                        "independence": c.get("independence"),
                        "generatedByModels": list(c.get("generatedByModels") or []),
                        "source": c.get("source"),
                    }
                )
                if c.get("independence") == "none" and c.get("nodeId"):
                    none_ids.add(str(c["nodeId"]))
        except MoyoMapApiError as exc:
            self._error(f"citation checks {s['label']}: {exc.code}")
            entry["status"] = "partial"
        try:
            opinions = self.client.second_opinions(st.map_id) or {}
            for run in opinions.get("runs") or []:
                if not isinstance(run, dict):
                    continue
                findings = run.get("findings") or {}
                if isinstance(findings, dict):
                    rows = [{"nodeId": node_id, **(f or {})} for node_id, f in findings.items()]
                else:
                    rows = [f for f in findings if isinstance(f, dict)]
                model = str(run.get("model") or "")
                entry["secondOpinions"].append(
                    {
                        "runId": run.get("id"),
                        "reviewerModel": model,
                        "reviewerProvider": run.get("provider") or provider_for_model(model),
                        "status": run.get("status"),
                        "findings": [
                            {
                                "nodeId": f.get("nodeId"),
                                "verdict": f.get("verdict"),
                                "confidence": f.get("confidence"),
                                "reason": f.get("reason"),
                                "correction": f.get("correction"),
                                "citations": list(f.get("citations") or []),
                            }
                            for f in rows
                        ],
                    }
                )
            none_ids.update(str(n) for n in opinions.get("noIndependentReviewer") or [] if n)
        except MoyoMapApiError as exc:
            self._error(f"second opinions {s['label']}: {exc.code}")
            entry["status"] = "partial"
        entry["noIndependentChecker"] = sorted(none_ids)
        return entry

    # -------------------------------------------------------------- run

    def build(self, report_data: dict[str, Any], tree_layout: dict[str, Any]) -> dict[str, Any]:
        fingerprint = report_fingerprint(report_data)
        slices = select_model_slices(report_data) + select_theme_slices(tree_layout)
        self.progress(f"companion maps: {len(slices)} slice(s) from the scan")
        investigation = self.build_investigation(fingerprint)
        states = self.build_maps(slices, fingerprint)
        started = self.start_comparison(states, fingerprint)
        if states:
            self.expand_themes(states, report_data, fingerprint)
            self.run_checks(states, fingerprint)
        scan_fps = {claim_fingerprint(r.get("claim", "")) for r in _findings(report_data)}
        maps = [self.collect(st, scan_fps) for st in states]
        comparison = self.finish_comparison(started)
        return {
            "version": 1,
            "orderId": self.order_id,
            "topic": self.topic,
            "checkerPool": [entry.as_dict() for entry in checker_pool()],
            "maps": maps,
            "investigation": investigation,
            "comparison": comparison,
            "errors": list(self.errors),
        }


def order_companion_maps(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Compact ``companionMaps`` list for the order document."""
    out = []
    for m in payload.get("maps") or []:
        row = {"kind": m["kind"], "label": m["label"], "mapId": m["mapId"], "href": m["href"]}
        for key in ("model", "provider", "theme", "sectionId"):
            if m.get(key):
                row[key] = m[key]
        out.append(row)
    full = payload.get("investigation")
    if full:
        out.append(
            {"kind": "full", "label": "Full investigation", "mapId": full["mapId"], "href": full["href"]}
        )
    return out


def baseline_map_history(client: Any, baseline: dict[str, Any]) -> dict[str, Any] | None:
    """Edits made since the baseline report on that report's whole-scan map."""
    full = (baseline.get("companion_maps") or {}).get("investigation") or {}
    map_id = str(full.get("map_id") or full.get("mapId") or "")
    if not map_id:
        return None
    since = str(baseline.get("generated_at") or "") or None
    try:
        reply = client.map_history(map_id, since=since) or {}
    except MoyoMapApiError as exc:
        logger.warning("baseline map history: %s %s", exc.code, exc.message)
        return None
    return {
        "mapId": map_id,
        "href": full.get("href") or map_href(client.base_url, map_id),
        "since": since,
        "changes": list(reply.get("changes") or []),
        "truncated": bool(reply.get("truncated")),
    }


def write_companion_maps(run_dir: Path, payload: dict[str, Any]) -> Path:
    path = run_dir / COMPANION_FILE
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
