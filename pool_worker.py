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

Up to ``MOYO_POOL_MAX_MESSAGES`` orders (default 4) run at once. The last
``MOYO_POOL_CHILD_RESERVED_SLOTS`` (default 1) of those slots only take orders
with ``poolPriority == "report_child"``: map expansions started by a report
build that is waiting on them. Without the reservation, a few reports each
waiting on their own companion-map expansions could fill every slot. Pub/Sub
has no priority order, so an ordinary order that reaches a reserved slot is
nacked after a short pause and redelivered later. ``run_order``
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
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cloud_worker import OrderClaim, claim_queued_order, ensure_env_loaded, run_order

logger = logging.getLogger("moyo.pool_worker")

# Report jobs are allowed to run for two hours. Keep the lease longer so
# Pub/Sub does not redeliver an order that is still in progress.
DEFAULT_MAX_LEASE_SECONDS = 3 * 60 * 60
# 4 CPU / 8 GiB instance; scans mostly wait on provider HTTP calls.
DEFAULT_MAX_MESSAGES = 4
DEFAULT_CHILD_RESERVED_SLOTS = 1
DEFAULT_RESERVED_BACKOFF_SECONDS = 20.0
REPORT_CHILD_PRIORITY = "report_child"


def order_pool_priority(order_id: str) -> str:
    """``poolPriority`` on the order document (empty when unknown)."""
    try:
        from cloud_worker import _load_order_data

        data, _ref = _load_order_data(order_id)
    except Exception as exc:
        logger.warning("could not read poolPriority for %s: %s", order_id, exc)
        return ""
    return str((data or {}).get("poolPriority") or "").strip()


def priority_from_payload(data: bytes) -> str:
    try:
        payload = json.loads(data.decode("utf-8"))
    except Exception:
        return ""
    if isinstance(payload, dict):
        return str(payload.get("poolPriority") or payload.get("pool_priority") or "").strip()
    return ""


class SlotGate:
    """Counts running orders and keeps the reserved slots for report children."""

    def __init__(
        self,
        max_slots: int,
        reserved: int,
        *,
        priority_of: Callable[[str], str] = order_pool_priority,
    ):
        self.max_slots = max(1, max_slots)
        self.reserved = max(0, min(reserved, self.max_slots - 1))
        self.priority_of = priority_of
        self.running = 0
        self._lock = threading.Lock()

    def try_acquire(self, order_id: str, priority_hint: str = "") -> bool:
        with self._lock:
            if self.running < self.max_slots - self.reserved:
                self.running += 1
                return True
            if self.running >= self.max_slots:
                return False
        # Only the reserved slots are left: look the priority up outside the lock.
        priority = priority_hint or self.priority_of(order_id)
        if priority != REPORT_CHILD_PRIORITY:
            return False
        with self._lock:
            if self.running < self.max_slots:
                self.running += 1
                return True
            return False

    def release(self) -> None:
        with self._lock:
            self.running = max(0, self.running - 1)


_DEFAULT_GATE: SlotGate | None = None


def default_gate() -> SlotGate:
    global _DEFAULT_GATE
    if _DEFAULT_GATE is None:
        _DEFAULT_GATE = SlotGate(pool_max_messages(), pool_child_reserved_slots())
    return _DEFAULT_GATE


def pool_child_reserved_slots() -> int:
    raw = (os.environ.get("MOYO_POOL_CHILD_RESERVED_SLOTS") or "").strip()
    try:
        return max(0, int(raw)) if raw else DEFAULT_CHILD_RESERVED_SLOTS
    except ValueError:
        return DEFAULT_CHILD_RESERVED_SLOTS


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


def _run_claimed_order(order_id: str) -> int:
    """Run one claimed order in a child process so concurrent orders stay isolated."""
    completed = subprocess.run(
        [sys.executable, str(REPO_ROOT / "cloud_worker.py")],
        cwd=str(REPO_ROOT),
        env=child_order_env(order_id),
        check=False,
    )
    if completed.returncode < 0:
        # Killed by a signal (e.g. OOM): let Pub/Sub redeliver it.
        raise RuntimeError(f"order {order_id} worker exited with signal {-completed.returncode}")
    return completed.returncode


def handle_message(
    message: Any,
    *,
    run: Callable[[str], int] = _run_claimed_order,
    claim: Callable[[str], OrderClaim] = claim_queued_order,
    gate: SlotGate | None = None,
    pause: Callable[[float], None] = time.sleep,
) -> None:
    """Claim one order, run it, then ack or nack the message."""
    gate = gate or default_gate()
    acquired = False
    try:
        order_id = order_id_from_payload(message.data)
        logger.info("received order %s", order_id)
        if not gate.try_acquire(order_id, priority_from_payload(message.data)):
            logger.info(
                "order %s waits: remaining slot(s) are reserved for report children",
                order_id,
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
            gate.release()


def pool_max_messages() -> int:
    raw = (os.environ.get("MOYO_POOL_MAX_MESSAGES") or "").strip()
    try:
        value = int(raw) if raw else DEFAULT_MAX_MESSAGES
    except ValueError:
        value = DEFAULT_MAX_MESSAGES
    return max(1, value)


def _flow_control(pubsub_v1: Any) -> Any:
    # One extra outstanding message beyond the running cap, so a report child
    # can still arrive while an ordinary order waits on a reserved slot.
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
        streaming_pull.cancel()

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
