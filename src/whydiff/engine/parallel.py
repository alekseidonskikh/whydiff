"""Run paired queries and cancel the other side on failure."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from logging import DEBUG
from typing import Any

from whydiff.log import get_logger, log_event
from whydiff.log_events import Event
from whydiff.security.output import redacting, value_free_output
from whydiff.security.redact import credential_context

log = get_logger("engine")


def _cancel(*conns: object) -> None:
    """Stop running queries; connectors without ``cancel()`` are left to finish."""
    for conn in conns:
        cancel = getattr(conn, "cancel", None)
        if cancel is not None:
            try:
                cancel()
            except Exception:
                if redacting():
                    log_event(log, DEBUG, Event.CANCEL_FAILED)
                else:
                    log.debug("cancel failed", exc_info=True)


def _query(call: Any, value_free: bool) -> Any:
    if value_free:
        with value_free_output():
            return call()
    return call()


def _both(parallel: bool, left: Any, right: Any, conns: Sequence[object] = ()) -> tuple[Any, Any]:
    """Run two queries, one per side, at the same time when the sides differ.

    If one fails, or Ctrl+C arrives while waiting, the other query is cancelled:
    leaving the pool waits for its threads, which would otherwise mean waiting
    for a long scan to finish.
    """
    if not parallel:
        return left(), right()
    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(credential_context().run, _query, left, redacting())
        b = pool.submit(credential_context().run, _query, right, redacting())
        try:
            done, _ = wait((a, b), return_when=FIRST_EXCEPTION)
            for future in (a, b):
                if future in done:
                    future.result()
            return a.result(), b.result()
        except BaseException:
            a.cancel()
            b.cancel()
            _cancel(*conns)
            raise
