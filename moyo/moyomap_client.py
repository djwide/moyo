"""Small HTTP client for the MoyoMap integration API (``/api/maps/v1``).

Used by the report worker to build companion maps from a scan's own results
and to run cross-provider checks on them. Contract:
``~/.claude/plans/companion-maps-contract.md`` (website ``server/integrations``).

Auth is ``Authorization: Bearer $MOYOMAP_REPORTS_API_KEY``. Every POST sends an
``Idempotency-Key`` of the form ``"{orderId}:{kind}:{n}"`` so a retried worker
replays instead of creating a second map or job.
"""

from __future__ import annotations

import json
import logging
import os
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable

logger = logging.getLogger(__name__)

API_KEY_ENV = "MOYOMAP_REPORTS_API_KEY"
API_BASE_ENV = "MOYOMAP_API_BASE"
DEFAULT_API_BASE = "https://moyomap.com"
API_PREFIX = "/api/maps/v1"
USER_AGENT = "MoyoReportWorker/1.0"

RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
_KEY_UNSAFE = re.compile(r"[^A-Za-z0-9._:-]")


class MoyoMapApiError(RuntimeError):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(f"MoyoMap API {status} {code}: {message}")
        self.status = status
        self.code = code
        self.message = message


def idempotency_key(order_id: str, kind: str, n: int | str) -> str:
    """``"{orderId}:{kind}:{n}"``, clipped to the API's 8–128 safe characters."""
    raw = f"{order_id}:{kind}:{n}"
    key = _KEY_UNSAFE.sub("-", raw)[:128]
    return key if len(key) >= 8 else key.ljust(8, "0")


class MoyoMapClient:
    def __init__(
        self,
        api_key: str,
        *,
        base_url: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 4,
        backoff: float = 1.5,
        sleep: Callable[[float], None] = time.sleep,
        opener: Callable[..., Any] | None = None,
    ):
        if not api_key:
            raise ValueError("MoyoMap API key is required")
        self.api_key = api_key
        self.base_url = (base_url or DEFAULT_API_BASE).rstrip("/")
        self.timeout = timeout
        self.max_retries = max(0, max_retries)
        self.backoff = backoff
        self._sleep = sleep
        self._open = opener or urllib.request.urlopen

    @classmethod
    def from_env(cls, **kwargs: Any) -> "MoyoMapClient | None":
        """Client from env, or ``None`` when ``MOYOMAP_REPORTS_API_KEY`` is unset."""
        key = (os.environ.get(API_KEY_ENV) or "").strip()
        if not key:
            return None
        base = (os.environ.get(API_BASE_ENV) or "").strip() or DEFAULT_API_BASE
        return cls(key, base_url=base, **kwargs)

    # ------------------------------------------------------------------ core

    def _url(self, path: str) -> str:
        return f"{self.base_url}{API_PREFIX}/{path.lstrip('/')}"

    def request(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        *,
        idem_key: str | None = None,
    ) -> dict[str, Any]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        }
        if data is not None:
            headers["Content-Type"] = "application/json"
        if idem_key:
            headers["Idempotency-Key"] = idem_key
        attempt = 0
        while True:
            req = urllib.request.Request(self._url(path), data=data, method=method, headers=headers)
            status = 0
            retry_after: float | None = None
            try:
                with self._open(req, timeout=self.timeout) as resp:
                    raw = resp.read()
                    return json.loads(raw.decode("utf-8")) if raw else {}
            except urllib.error.HTTPError as exc:
                status = exc.code
                payload = _read_error(exc)
                if status not in RETRY_STATUSES or attempt >= self.max_retries:
                    raise MoyoMapApiError(
                        status,
                        str(payload.get("code") or "http_error"),
                        str(payload.get("error") or exc.reason or ""),
                    ) from None
                retry_after = _retry_after(exc.headers.get("Retry-After") if exc.headers else None)
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                if attempt >= self.max_retries:
                    raise MoyoMapApiError(0, "network_error", str(exc)) from None
            attempt += 1
            delay = retry_after if retry_after is not None else self.backoff * (2 ** (attempt - 1))
            delay = min(60.0, delay) + random.uniform(0, 0.25)
            logger.info("MoyoMap API %s %s retry %s in %.1fs (status %s)", method, path, attempt, delay, status)
            self._sleep(delay)

    # ------------------------------------------------------------- endpoints

    def create_map_from_scan(
        self, order_id: str, slice_: dict[str, Any], *, n: int | str, title: str | None = None
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"orderId": order_id, "slice": slice_}
        if title:
            body["title"] = title
        return self.request("POST", "maps/from-scan", body, idem_key=idempotency_key(order_id, "map", n))

    def expand(self, map_id: str, body: dict[str, Any], *, order_id: str, n: int | str) -> dict[str, Any]:
        return self.request(
            "POST", f"maps/{_seg(map_id)}/expand", body, idem_key=idempotency_key(order_id, "expand", n)
        )

    def start_citation_checks(
        self, map_id: str, *, order_id: str, n: int | str, judge_support: str | bool = "cross_provider"
    ) -> dict[str, Any]:
        body = {"judgeSupport": judge_support, "skipChecked": True}
        return self.request(
            "POST", f"maps/{_seg(map_id)}/citation-checks", body, idem_key=idempotency_key(order_id, "cite", n)
        )

    def citation_checks(self, map_id: str) -> dict[str, Any]:
        return self.request("GET", f"maps/{_seg(map_id)}/citation-checks")

    def start_second_opinions(
        self,
        map_id: str,
        *,
        order_id: str,
        n: int | str,
        per_claim: int = 2,
        claim_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"reviewers": "cross_provider", "perClaim": per_claim}
        if claim_ids:
            body["claimIds"] = claim_ids
        return self.request(
            "POST", f"maps/{_seg(map_id)}/second-opinions", body, idem_key=idempotency_key(order_id, "opinion", n)
        )

    def second_opinions(self, map_id: str) -> dict[str, Any]:
        return self.request("GET", f"maps/{_seg(map_id)}/second-opinions")

    def start_compare(
        self, map_id: str, other_ids: list[str], *, order_id: str, n: int | str, models: list[str] | None = None
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"maps": list(other_ids), "kind": "model" if models else "content"}
        if models:
            body["models"] = list(models)
        return self.request(
            "POST", f"maps/{_seg(map_id)}/compare", body, idem_key=idempotency_key(order_id, "compare", n)
        )

    def get_compare(self, compare_id: str) -> dict[str, Any]:
        return self.request("GET", f"compares/{_seg(compare_id)}")

    def map_history(self, map_id: str, *, since: str | None = None) -> dict[str, Any]:
        query = f"?since={urllib.parse.quote(since, safe='')}" if since else ""
        return self.request("GET", f"maps/{_seg(map_id)}/history{query}")

    def get_map(self, map_id: str) -> dict[str, Any]:
        return self.request("GET", f"maps/{_seg(map_id)}")

    def get_job(self, job_id: str) -> dict[str, Any]:
        return self.request("GET", f"jobs/{_seg(job_id)}")


def _seg(value: str) -> str:
    return urllib.parse.quote(str(value), safe="")


def _read_error(exc: urllib.error.HTTPError) -> dict[str, Any]:
    try:
        raw = exc.read()
        payload = json.loads(raw.decode("utf-8")) if raw else {}
        return payload if isinstance(payload, dict) else {}
    except Exception:
        return {}


def _retry_after(value: str | None) -> float | None:
    try:
        return max(0.0, float(value)) if value else None
    except ValueError:
        return None
