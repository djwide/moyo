"""Long-running Pub/Sub entrypoint for the Moyo image.

Cloud Run Jobs stay one-shot::

    python cloud_worker.py

That reads ``ORDER_ID``, calls :func:`cloud_worker.run_order`, and exits.
A Worker Pool uses the same image with a different command::

    python pool_worker.py

The process stays up, pulls orders, and calls ``run_order(order_id)`` for
each message. The report code itself does not change.

Environment:
    PROJECT_ID or GOOGLE_CLOUD_PROJECT
    SUBSCRIPTION_ID

Message body is JSON, ``{"orderId": "ord_..."}`` (``order_id`` is also
accepted). Before work starts, the order is claimed in a transaction
(``queued`` → ``processing``). An order that is already ``delivered`` — or
otherwise finished — is acknowledged and not run again. A finished
``run_order`` call is also acknowledged, including a recorded failure.
An exception before that — bad payload, or a crash that escaped
``run_order`` — is nacked so Pub/Sub can redeliver it. Give the
subscription a dead-letter topic so a poison message does not retry forever.

Up to ``MOYO_POOL_MAX_MESSAGES`` orders (default 4) run at once. MoyoMap
map-pipeline runs take any free slot. Storefront Moyo Scans normally launch
as Cloud Run jobs; a leftover scan message still waits while a map run is
queued, and scans never occupy more than ``MOYO_POOL_SCAN_MAX_SLOTS``
(default 3) slots. A queued order older than the Pub/Sub retention window
is marked failed and does not hold scans. The last
``MOYO_POOL_CHILD_RESERVED_SLOTS`` (default 1)
of those slots stay available for map work, including orders with
``poolPriority == "report_child"``: map expansions started by a report
build that is waiting on them. Without the reservation, a few reports each
waiting on their own companion-map expansions could fill every slot. Pub/Sub
has no priority order, so a scan that cannot start is nacked after a short
pause and redelivered later. ``run_order``
keeps per-order files, process-wide clients, and BYOK keys in ``os.environ``,
so each claimed order runs in its own child process (``cloud_worker.py`` with
``ORDER_ID`` and ``MOYO_ORDER_ALREADY_CLAIMED=1``). A structured scan queues one
order per map; running them side by side keeps a compare from waiting on N
back-to-back scans.
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cloud_worker import (
    REBUILD_MODES,
    OrderClaim,
    _CLAIM_IN_PROGRESS_STATUSES,
    _init_firebase_app,
    _orders_collection_candidates,
    _skip_firebase,
    claim_queued_order,
    ensure_env_loaded,
    normalize_generation_mode,
    run_order,
    utc_now,
)

logger = logging.getLogger("moyo.pool_worker")

_SHUTTING_DOWN = threading.Event()
_INFLIGHT_LOCK = threading.Lock()
_INFLIGHT_CHILDREN: dict[str, subprocess.Popen] = {}

# Report jobs are allowed to run for two hours. Keep the lease longer so
# Pub/Sub does not redeliver an order that is still in progress.
DEFAULT_MAX_LEASE_SECONDS = 3 * 60 * 60
# 4 CPU / 8 GiB instance; scans mostly wait on provider HTTP calls.
DEFAULT_MAX_MESSAGES = 4
DEFAULT_CHILD_RESERVED_SLOTS = 1
DEFAULT_SCAN_MAX_SLOTS = 3
DEFAULT_RESERVED_BACKOFF_SECONDS = 20.0
REPORT_CHILD_PRIORITY = "report_child"
MAP_KIND = "map"
SCAN_KIND = "scan"
QUEUED_MAP_SCAN_LIMIT = 50
# Matches moyo-work-pull message retention. After this, Pub/Sub has dropped
# the message, so a still-queued document cannot start and must not block scans.
QUEUED_WORK_MAX_AGE = timedelta(days=7)
EXPIRED_QUEUE_ERROR = "Queued work expired before a worker claimed it."


def _order_data(order_id: str) -> dict[str, Any]:
    try:
        from cloud_worker import _load_order_data

        data, _ref = _load_order_data(order_id)
    except Exception as exc:
        logger.warning("could not read order %s: %s", order_id, exc)
        return {}
    return data or {}


def order_pool_priority(order_id: str) -> str:
    """``poolPriority`` on the order document (empty when unknown)."""
    return str(_order_data(order_id).get("poolPriority") or "").strip()


def priority_from_payload(data: bytes) -> str:
    try:
        payload = json.loads(data.decode("utf-8"))
    except Exception:
        return ""
    if isinstance(payload, dict):
        return str(payload.get("poolPriority") or payload.get("pool_priority") or "").strip()
    return ""


def order_is_map_run(data: dict[str, Any] | None, priority_hint: str = "") -> bool:
    """True for interactive MoyoMap pipeline work, including report children."""
    if (priority_hint or "").strip() == REPORT_CHILD_PRIORITY:
        return True
    row = data or {}
    if str(row.get("poolPriority") or "").strip() == REPORT_CHILD_PRIORITY:
        return True
    mode = normalize_generation_mode(row.get("generationMode") or row.get("generation_mode"))
    if mode in {"moyomap_extract", "moyomap_organize"}:
        return True
    if mode in {"moyomap_report", "exposure_preview"}:
        return False
    if mode in REBUILD_MODES:
        return False
    return str(row.get("source") or "").strip() == "moyomap"


def order_kind(order_id: str, priority_hint: str = "") -> str:
    """``map`` for MoyoMap runs, otherwise ``scan``."""
    if (priority_hint or "").strip() == REPORT_CHILD_PRIORITY:
        return MAP_KIND
    return MAP_KIND if order_is_map_run(_order_data(order_id), priority_hint) else SCAN_KIND


def _as_utc(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    if isinstance(value, str) and value.strip():
        try:
            parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    return None


def queue_time(data: dict[str, Any] | None) -> datetime | None:
    """When this order entered the queue. Falls back to the last update."""
    row = data or {}
    for key in ("queuedAt", "updatedAt", "createdAt"):
        stamp = _as_utc(row.get(key))
        if stamp is not None:
            return stamp
    return None


def queued_order_is_expired(data: dict[str, Any] | None, *, now: datetime | None = None) -> bool:
    """True when a queued order is older than the Pub/Sub retention window."""
    stamp = queue_time(data)
    if stamp is None:
        return False
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    return current - stamp > QUEUED_WORK_MAX_AGE


def _abandon_expired_queued_order(db: Any, collection: str, order_id: str, data: dict[str, Any]) -> None:
    """Mark one abandoned queued order failed so it leaves the queue."""
    if str(data.get("reportStatus") or "").strip().lower() != "queued":
        return
    if not queued_order_is_expired(data):
        return
    now = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    try:
        ref = db.collection(collection).document(order_id)
        fresh = ref.get()
        current = fresh.to_dict() if fresh.exists else None
        if not current or str(current.get("reportStatus") or "").strip().lower() != "queued":
            return
        if not queued_order_is_expired(current):
            return
        ref.update(
            {
                "reportStatus": "failed",
                "error": EXPIRED_QUEUE_ERROR,
                "completedAt": now,
                "generationFinishedAt": now,
                "updatedAt": now,
            }
        )
        logger.info("expired queued order %s", order_id)
    except Exception as exc:
        logger.warning("could not expire queued order %s: %s", order_id, exc)


def queued_map_waiting(exclude_order_id: str = "") -> bool:
    """True when another queued MoyoMap map-pipeline order can still start."""
    try:
        from cloud_worker import (
            _init_firebase_app,
            _orders_collection_candidates,
            _skip_firebase,
        )

        if _skip_firebase():
            return False
        from firebase_admin import firestore

        _init_firebase_app()
        db = firestore.client()
        seen: set[str] = set()
        for collection in _orders_collection_candidates():
            try:
                snapshots = (
                    db.collection(collection)
                    .where("reportStatus", "==", "queued")
                    .limit(QUEUED_MAP_SCAN_LIMIT)
                    .stream()
                )
            except Exception as exc:
                logger.warning("queued map lookup failed for %s: %s", collection, exc)
                continue
            for snap in snapshots:
                if snap.id in seen or snap.id == exclude_order_id:
                    continue
                seen.add(snap.id)
                data = snap.to_dict() or {}
                if queued_order_is_expired(data):
                    _abandon_expired_queued_order(db, collection, snap.id, data)
                    continue
                if order_is_map_run(data):
                    return True
        return False
    except Exception as exc:
        logger.warning("queued map lookup failed: %s", exc)
        return False


class SlotGate:
    """Counts running orders and keeps map work ahead of scans."""

    def __init__(
        self,
        max_slots: int,
        reserved: int,
        *,
        scan_max: int = DEFAULT_SCAN_MAX_SLOTS,
        priority_of: Callable[[str], str] = order_pool_priority,
    ):
        self.max_slots = max(1, max_slots)
        self.reserved = max(0, min(reserved, self.max_slots - 1))
        self.scan_max = max(0, min(scan_max, self.max_slots - self.reserved))
        self.priority_of = priority_of
        self.running = 0
        self.running_scans = 0
        self._lock = threading.Lock()

    def _is_map_run(self, order_id: str, priority_hint: str, map_run: bool | None) -> bool:
        if map_run is not None:
            return map_run
        if (priority_hint or "").strip() == REPORT_CHILD_PRIORITY:
            return True
        if self.priority_of is order_pool_priority:
            return order_kind(order_id, priority_hint) == MAP_KIND
        priority = priority_hint or self.priority_of(order_id)
        return priority == REPORT_CHILD_PRIORITY

    def try_acquire(
        self,
        order_id: str,
        priority_hint: str = "",
        map_run: bool | None = None,
    ) -> bool:
        is_map = self._is_map_run(order_id, priority_hint, map_run)
        with self._lock:
            if self.running >= self.max_slots:
                return False
            if is_map:
                self.running += 1
                return True
            if self.running_scans >= self.scan_max:
                return False
            if self.running >= self.max_slots - self.reserved:
                return False
            self.running += 1
            self.running_scans += 1
            return True

    def release(self, map_run: bool = False) -> None:
        with self._lock:
            self.running = max(0, self.running - 1)
            if not map_run:
                self.running_scans = max(0, self.running_scans - 1)


_DEFAULT_GATE: SlotGate | None = None


def default_gate() -> SlotGate:
    global _DEFAULT_GATE
    if _DEFAULT_GATE is None:
        _DEFAULT_GATE = SlotGate(
            pool_max_messages(),
            pool_child_reserved_slots(),
            scan_max=pool_scan_max_slots(),
        )
    return _DEFAULT_GATE


def pool_child_reserved_slots() -> int:
    raw = (os.environ.get("MOYO_POOL_CHILD_RESERVED_SLOTS") or "").strip()
    try:
        return max(0, int(raw)) if raw else DEFAULT_CHILD_RESERVED_SLOTS
    except ValueError:
        return DEFAULT_CHILD_RESERVED_SLOTS


def pool_scan_max_slots() -> int:
    raw = (os.environ.get("MOYO_POOL_SCAN_MAX_SLOTS") or "").strip()
    try:
        return max(0, int(raw)) if raw else DEFAULT_SCAN_MAX_SLOTS
    except ValueError:
        return DEFAULT_SCAN_MAX_SLOTS


def reserved_backoff_seconds() -> float:
    raw = (os.environ.get("MOYO_POOL_RESERVED_BACKOFF_SECONDS") or "").strip()
    try:
        return max(0.0, float(raw)) if raw else DEFAULT_RESERVED_BACKOFF_SECONDS
    except ValueError:
        return DEFAULT_RESERVED_BACKOFF_SECONDS


def project_id() -> str:
    return (
        os.environ.get("PROJECT_ID") or os.environ.get("GOOGLE_CLOUD_PROJECT") or ""
    ).strip()


def subscription_id() -> str:
    return (os.environ.get("SUBSCRIPTION_ID") or "").strip()


def order_id_from_payload(data: bytes) -> str:
    """Return the order id from a Pub/Sub message body."""
    payload = json.loads(data.decode("utf-8"))
    if isinstance(payload, str):
        order_id = payload.strip()
    elif isinstance(payload, dict):
        order_id = str(payload.get("orderId") or payload.get("order_id") or "").strip()
    else:
        order_id = ""
    if not order_id:
        raise ValueError("Pub/Sub message is missing orderId")
    return order_id


def child_order_env(order_id: str, base: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base is None else base)
    env["ORDER_ID"] = order_id
    env["MOYO_ORDER_ALREADY_CLAIMED"] = "1"
    return env


def requeue_interrupted_order(order_id: str) -> bool:
    """Put a killed in-progress order back on the queue so another worker can run it.

    A Cloud Run deploy sends SIGTERM and leaves ``generating`` claims stranded
    until the 3-hour stale lease. Requeue immediately so Pub/Sub redelivery
    can start the scan again.
    """
    if os.environ.get("ORDER_JSON") or _skip_firebase():
        return False
    try:
        _init_firebase_app()
        from firebase_admin import firestore

        db = firestore.client()
        ref = None
        for collection in _orders_collection_candidates():
            candidate = db.collection(collection).document(order_id)
            if candidate.get().exists:
                ref = candidate
                break
        if ref is None:
            return False
        now = utc_now()
        transaction = db.transaction()

        @firestore.transactional
        def _apply(transaction: Any, order_ref: Any) -> bool:
            snap = order_ref.get(transaction=transaction)
            data = snap.to_dict() if snap.exists else None
            if not data:
                return False
            status = str(data.get("reportStatus") or "").strip().lower()
            if status not in _CLAIM_IN_PROGRESS_STATUSES:
                return False
            transaction.update(
                order_ref,
                {
                    "reportStatus": "queued",
                    "queuedAt": now,
                    "updatedAt": now,
                    "reportStage": None,
                    "completedAt": None,
                    "error": None,
                },
            )
            return True

        queued = bool(_apply(transaction, ref))
        if queued:
            logger.info("requeued interrupted order %s", order_id)
        return queued
    except Exception:
        logger.exception("could not requeue interrupted order %s", order_id)
        return False


def _track_child(order_id: str, proc: subprocess.Popen) -> None:
    with _INFLIGHT_LOCK:
        _INFLIGHT_CHILDREN[order_id] = proc


def _untrack_child(order_id: str) -> None:
    with _INFLIGHT_LOCK:
        _INFLIGHT_CHILDREN.pop(order_id, None)


def interrupt_inflight_orders(*, wait_seconds: float = 2.0) -> list[str]:
    """Stop child workers and requeue their orders during pool shutdown."""
    with _INFLIGHT_LOCK:
        items = list(_INFLIGHT_CHILDREN.items())
    requeued: list[str] = []
    for order_id, proc in items:
        if proc.poll() is None:
            proc.terminate()
    deadline = time.time() + max(0.0, wait_seconds)
    for order_id, proc in items:
        remaining = max(0.0, deadline - time.time())
        try:
            proc.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                logger.warning("child worker for %s did not exit after SIGKILL", order_id)
        if requeue_interrupted_order(order_id):
            requeued.append(order_id)
        _untrack_child(order_id)
    return requeued


def _run_claimed_order(order_id: str) -> int:
    """Run one claimed order in a child process so concurrent orders stay isolated."""
    proc = subprocess.Popen(
        [sys.executable, str(REPO_ROOT / "cloud_worker.py")],
        cwd=str(REPO_ROOT),
        env=child_order_env(order_id),
    )
    _track_child(order_id, proc)
    try:
        returncode = proc.wait()
    finally:
        _untrack_child(order_id)
    if returncode < 0:
        # Killed by a signal (deploy SIGTERM, OOM). Requeue so the next
        # delivery is not stuck behind a live-looking generating claim.
        requeue_interrupted_order(order_id)
        raise RuntimeError(f"order {order_id} worker exited with signal {-returncode}")
    return returncode


def handle_message(
    message: Any,
    *,
    run: Callable[[str], int] = _run_claimed_order,
    claim: Callable[[str], OrderClaim] = claim_queued_order,
    gate: SlotGate | None = None,
    pause: Callable[[float], None] = time.sleep,
    kind_of: Callable[[str, str], str] | None = None,
    maps_waiting: Callable[[str], bool] | None = None,
) -> None:
    """Claim one order, run it, then ack or nack the message."""
    gate = gate or default_gate()
    kind_of = kind_of or order_kind
    maps_waiting = maps_waiting or queued_map_waiting
    acquired = False
    map_run = False
    try:
        if _SHUTTING_DOWN.is_set():
            message.nack()
            return
        order_id = order_id_from_payload(message.data)
        logger.info("received order %s", order_id)
        priority_hint = priority_from_payload(message.data)
        map_run = kind_of(order_id, priority_hint) == MAP_KIND
        if not map_run and maps_waiting(order_id):
            logger.info("order %s waits: a MoyoMap run is queued", order_id)
            pause(reserved_backoff_seconds())
            message.nack()
            return
        if not gate.try_acquire(order_id, priority_hint, map_run=map_run):
            logger.info(
                "order %s waits: %s",
                order_id,
                "no free map slot" if map_run else "scan slots are full or reserved for maps",
            )
            pause(reserved_backoff_seconds())
            message.nack()
            return
        acquired = True
        decision = claim(order_id)
        if decision.action == "ack":
            logger.info(
                "order %s is %s; acknowledging",
                order_id,
                decision.report_status or "finished",
            )
            message.ack()
            return
        if decision.action == "nack":
            logger.info(
                "order %s is %s; leaving it with the worker that claimed it",
                order_id,
                decision.report_status or "processing",
            )
            pause(reserved_backoff_seconds())
            message.nack()
            return
        code = run(order_id)
        if code:
            logger.error("order %s finished with status %s", order_id, code)
        message.ack()
        logger.info("completed order %s", order_id)
    except Exception:
        logger.exception("worker failed")
        message.nack()
    finally:
        if acquired:
            gate.release(map_run=map_run)


def pool_max_messages() -> int:
    raw = (os.environ.get("MOYO_POOL_MAX_MESSAGES") or "").strip()
    try:
        value = int(raw) if raw else DEFAULT_MAX_MESSAGES
    except ValueError:
        value = DEFAULT_MAX_MESSAGES
    return max(1, value)


def _flow_control(pubsub_v1: Any) -> Any:
    # One extra outstanding message beyond the running cap, so a map run
    # can still arrive while a scan waits on a reserved slot.
    max_messages = pool_max_messages() + (1 if pool_child_reserved_slots() else 0)
    max_lease = float(
        os.environ.get("MOYO_POOL_MAX_LEASE_SECONDS") or DEFAULT_MAX_LEASE_SECONDS
    )
    logger.info("running up to %s order(s) at once", max_messages)
    return pubsub_v1.types.FlowControl(
        max_messages=max_messages,
        max_lease_duration=max_lease,
    )


def main() -> int:
    logging.basicConfig(
        level=os.environ.get("MOYO_LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    ensure_env_loaded()
    project = project_id()
    subscription = subscription_id()
    if not project or not subscription:
        logger.error("PROJECT_ID and SUBSCRIPTION_ID are required")
        return 2

    from google.cloud import pubsub_v1

    subscriber = pubsub_v1.SubscriberClient()
    subscription_path = subscriber.subscription_path(project, subscription)
    logger.info("Moyo worker ready: %s", subscription_path)
    streaming_pull = subscriber.subscribe(
        subscription_path,
        callback=handle_message,
        flow_control=_flow_control(pubsub_v1),
    )

    def _stop(signum: int, _frame: Any) -> None:
        logger.info("received signal %s; shutting down", signum)
        _SHUTTING_DOWN.set()
        streaming_pull.cancel()
        interrupt_inflight_orders()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    try:
        streaming_pull.result()
    except (KeyboardInterrupt, concurrent.futures.CancelledError):
        logger.info("subscriber stopped")
        return 0
    except Exception:
        logger.exception("subscriber stopped with an error")
        return 1
    finally:
        streaming_pull.cancel()
        subscriber.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
