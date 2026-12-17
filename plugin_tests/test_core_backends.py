"""The Qt-free backends a substrate runs its plans on (core.backends)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from neuroseq.core.backends import ExecutorBackend
from neuroseq.core.runs import Readout
from neuroseq.core.runs import RunStatus
from neuroseq.core.runs import TaskExecutor


def _readout(result: Any) -> Readout:
    return Readout(notes=[str(result)])


class _ManualExecutor(TaskExecutor):
    """Keeps the task until the test runs it (like a background job)."""

    def __init__(self) -> None:
        self.pending: list[tuple[Callable, Callable, Callable]] = []

    def run(self, task, *, on_done, on_failed, on_progress=None, cancel=None):
        self.pending.append((task, on_done, on_failed))
        return cancel or (lambda: None)

    def finish(self) -> None:
        task, on_done, on_failed = self.pending.pop()
        try:
            result = task(lambda fraction: None)
        except Exception as exc:
            on_failed(str(exc))
        else:
            on_done(result)


def test_a_partial_result_after_cancel_still_finishes_done() -> None:
    """Engines that keep what they computed (Brian2) return it instead of
    CANCELLED."""
    executor = _ManualExecutor()
    backend = ExecutorBackend(lambda payload, progress, cancelled: "partial", executor)
    handle = backend.run(None, _readout)
    handle.cancel()
    executor.finish()
    assert handle.status == RunStatus.DONE
