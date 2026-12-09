from __future__ import annotations

import threading

import pytest

from whydiff.engine.parallel import _both


class _Stuck:
    """A connector whose query runs until cancel() is called."""

    def __init__(self) -> None:
        self.cancelled = threading.Event()

    def cancel(self) -> None:
        self.cancelled.set()

    def wait(self) -> None:
        assert self.cancelled.wait(timeout=10), "never cancelled"


def test_a_failing_side_cancels_the_other() -> None:
    stuck = _Stuck()

    def fail() -> None:
        raise RuntimeError("source query failed")

    with pytest.raises(RuntimeError, match="source query failed"):
        _both(True, fail, stuck.wait, [stuck])
    assert stuck.cancelled.is_set()


@pytest.mark.parametrize("failing_side", ["source", "target"])
@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_first_failure_cancels_the_other_side(
    failing_side: str, error: type[BaseException]
) -> None:
    started = threading.Event()
    cancelled = threading.Event()

    class Blocking:
        def cancel(self) -> None:
            cancelled.set()

        def run(self) -> None:
            started.set()
            assert cancelled.wait(timeout=3), "query not cancelled"

    def fail() -> None:
        assert started.wait(timeout=3)
        raise error("query failed")

    blocked = Blocking()
    left, right = (fail, blocked.run) if failing_side == "source" else (blocked.run, fail)
    with pytest.raises(error, match="query failed"):
        _both(True, left, right, [blocked])
    assert cancelled.is_set()
