"""Unit tests for the long-running Pub/Sub worker (no network)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

import pool_worker


@pytest.fixture(autouse=True)
def _offline_pool_lookups(monkeypatch):
    monkeypatch.setattr(pool_worker, "order_kind", lambda *_args: pool_worker.SCAN_KIND)
    monkeypatch.setattr(pool_worker, "queued_map_waiting", lambda *_args: False)


class _Message:
    def __init__(self, data: bytes):
        self.data = data
        self.acked = False
        self.nacked = False

    def ack(self) -> None:
        self.acked = True

    def nack(self) -> None:
        self.nacked = True


def test_order_id_from_payload_accepts_camel_and_snake_case():
    assert pool_worker.order_id_from_payload(b'{"orderId": "ord_1"}') == "ord_1"
    assert pool_worker.order_id_from_payload(b'{"order_id": "ord_2"}') == "ord_2"


def test_order_id_from_payload_rejects_empty_body():
    with pytest.raises(json.JSONDecodeError):
        pool_worker.order_id_from_payload(b"")
    with pytest.raises(ValueError):
        pool_worker.order_id_from_payload(b"{}")


def _claim_run(_order_id: str) -> pool_worker.OrderClaim:
    return pool_worker.OrderClaim("run")


def test_handle_message_acks_after_run_order():
    message = _Message(json.dumps({"orderId": "ord_9"}).encode())
    seen: list[str] = []
    pool_worker.handle_message(
        message,
        run=lambda order_id: seen.append(order_id) or 0,
        claim=_claim_run,
    )
    assert seen == ["ord_9"]
    assert message.acked
    assert not message.nacked


def test_handle_message_acks_recorded_failure():
    message = _Message(json.dumps({"orderId": "ord_fail"}).encode())
    pool_worker.handle_message(message, run=lambda _order_id: 1, claim=_claim_run)
    assert message.acked
    assert not message.nacked


def test_handle_message_nacks_when_run_order_raises():
    message = _Message(json.dumps({"orderId": "ord_boom"}).encode())

    def _boom(_order_id: str) -> int:
        raise RuntimeError("worker crashed")

    pool_worker.handle_message(message, run=_boom, claim=_claim_run)
    assert message.nacked
    assert not message.acked


def test_handle_message_acks_delivered_without_running():
    message = _Message(json.dumps({"orderId": "ord_done"}).encode())

    def _claim(_order_id: str) -> pool_worker.OrderClaim:
        return pool_worker.OrderClaim("ack", "delivered")

    def _run(_order_id: str) -> int:
        raise AssertionError("delivered order should not run")

    pool_worker.handle_message(message, run=_run, claim=_claim)
    assert message.acked
    assert not message.nacked


def test_handle_message_nacks_while_another_worker_owns_it():
    message = _Message(json.dumps({"orderId": "ord_busy"}).encode())

    def _claim(_order_id: str) -> pool_worker.OrderClaim:
        return pool_worker.OrderClaim("nack", "processing", 1)

    def _run(_order_id: str) -> int:
        raise AssertionError("in-progress order should not run")

    paused: list[float] = []
    pool_worker.handle_message(
        message, run=_run, claim=_claim, pause=paused.append
    )
    assert message.nacked
    assert not message.acked
    assert paused


def test_handle_message_nacks_invalid_payload():
    message = _Message(b"not-json")
    pool_worker.handle_message(message, run=lambda _order_id: 0, claim=_claim_run)
    assert message.nacked
    assert not message.acked


def test_main_requires_subscription(monkeypatch):
    monkeypatch.delenv("SUBSCRIPTION_ID", raising=False)
    monkeypatch.setenv("PROJECT_ID", "senteguard-website")
    monkeypatch.setattr(pool_worker, "ensure_env_loaded", lambda: None)
    assert pool_worker.main() == 2


def test_main_accepts_google_cloud_project(monkeypatch):
    monkeypatch.delenv("PROJECT_ID", raising=False)
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "senteguard-website")
    monkeypatch.delenv("SUBSCRIPTION_ID", raising=False)
    monkeypatch.setattr(pool_worker, "ensure_env_loaded", lambda: None)
    assert pool_worker.project_id() == "senteguard-website"
    assert pool_worker.main() == 2


def test_order_is_map_run_for_map_pipeline_and_report_children():
    assert pool_worker.order_is_map_run({"source": "moyomap", "generationMode": "full"})
    assert pool_worker.order_is_map_run({"generationMode": "moyomap_extract"})
    assert pool_worker.order_is_map_run({"generationMode": "moyomap_organize"})
    assert pool_worker.order_is_map_run({"source": "admin"}, "report_child")
    assert pool_worker.order_is_map_run({"poolPriority": "report_child", "source": "admin"})
    assert not pool_worker.order_is_map_run({"source": "admin", "generationMode": "full"})
    assert not pool_worker.order_is_map_run({"source": "free_exposure"})
    assert not pool_worker.order_is_map_run({"source": "moyomap", "generationMode": "moyomap_report"})


def test_map_run_takes_reserved_slot_ahead_of_scan():
    gate = pool_worker.SlotGate(4, 1, scan_max=3)
    assert gate.try_acquire("scan-1", map_run=False)
    assert gate.try_acquire("scan-2", map_run=False)
    assert gate.try_acquire("scan-3", map_run=False)
    assert not gate.try_acquire("scan-4", map_run=False)
    assert gate.try_acquire("map-1", map_run=True)
    assert gate.running == 4
    assert gate.running_scans == 3


def test_queued_order_expires_after_pubsub_retention():
    now = datetime(2026, 12, 21, tzinfo=timezone.utc)
    fresh = {"queuedAt": now - timedelta(hours=2), "reportStatus": "queued"}
    stale = {"queuedAt": "2026-09-26T22:02:22.812Z", "reportStatus": "queued"}
    assert not pool_worker.queued_order_is_expired(fresh, now=now)
    assert pool_worker.queued_order_is_expired(stale, now=now)
    assert not pool_worker.queued_order_is_expired({"reportStatus": "queued"}, now=now)


def test_scan_nacks_while_map_is_queued():
    message = _Message(json.dumps({"orderId": "ord_scan"}).encode())
    ran: list[str] = []
    paused: list[float] = []
    pool_worker.handle_message(
        message,
        run=lambda order_id: ran.append(order_id) or 0,
        claim=_claim_run,
        gate=pool_worker.SlotGate(4, 1, scan_max=3),
        pause=paused.append,
        kind_of=lambda *_args: pool_worker.SCAN_KIND,
        maps_waiting=lambda *_args: True,
    )
    assert message.nacked
    assert not message.acked
    assert not ran
    assert paused


def test_scan_runs_when_no_map_is_waiting():
    message = _Message(json.dumps({"orderId": "ord_scan"}).encode())
    ran: list[str] = []
    pool_worker.handle_message(
        message,
        run=lambda order_id: ran.append(order_id) or 0,
        claim=_claim_run,
        gate=pool_worker.SlotGate(4, 1, scan_max=3),
        kind_of=lambda *_args: pool_worker.SCAN_KIND,
        maps_waiting=lambda *_args: False,
    )
    assert ran == ["ord_scan"]
    assert message.acked
    assert not message.nacked


def test_requeue_interrupted_order_skips_without_firebase(monkeypatch):
    monkeypatch.setenv("MOYO_CLOUD_SKIP_FIREBASE", "1")
    assert pool_worker.requeue_interrupted_order("ord_dead") is False


def test_interrupt_inflight_orders_requeues_tracked_children(monkeypatch):
    class _Proc:
        def __init__(self):
            self.terminated = False
            self.returncode = None

        def poll(self):
            return self.returncode

        def terminate(self):
            self.terminated = True
            self.returncode = -15

        def wait(self, timeout=None):
            self.returncode = -15
            return self.returncode

        def kill(self):
            self.returncode = -9

    proc = _Proc()
    pool_worker._INFLIGHT_CHILDREN["ord_live"] = proc
    requeued: list[str] = []
    monkeypatch.setattr(
        pool_worker,
        "requeue_interrupted_order",
        lambda order_id: requeued.append(order_id) or True,
    )
    try:
        assert pool_worker.interrupt_inflight_orders(wait_seconds=0.1) == ["ord_live"]
    finally:
        pool_worker._INFLIGHT_CHILDREN.clear()
    assert proc.terminated
    assert requeued == ["ord_live"]
    assert "ord_live" not in pool_worker._INFLIGHT_CHILDREN


def test_fourth_scan_nacks_while_three_scans_run():
    gate = pool_worker.SlotGate(4, 1, scan_max=3)
    assert gate.try_acquire("scan-1", map_run=False)
    assert gate.try_acquire("scan-2", map_run=False)
    assert gate.try_acquire("scan-3", map_run=False)
    message = _Message(json.dumps({"orderId": "ord_scan_4"}).encode())
    ran: list[str] = []
    pool_worker.handle_message(
        message,
        run=lambda order_id: ran.append(order_id) or 0,
        claim=_claim_run,
        gate=gate,
        pause=lambda _seconds: None,
        kind_of=lambda *_args: pool_worker.SCAN_KIND,
        maps_waiting=lambda *_args: False,
    )
    assert message.nacked
    assert not ran
    assert gate.running_scans == 3
    map_message = _Message(json.dumps({"orderId": "ord_map"}).encode())
    pool_worker.handle_message(
        map_message,
        run=lambda order_id: ran.append(order_id) or 0,
        claim=_claim_run,
        gate=gate,
        kind_of=lambda *_args: pool_worker.MAP_KIND,
        maps_waiting=lambda *_args: True,
    )
    assert ran == ["ord_map"]
    assert map_message.acked
