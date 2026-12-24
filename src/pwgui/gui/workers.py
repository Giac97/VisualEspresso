# SPDX-License-Identifier: GPL-3.0-or-later
"""Run blocking core calls off the GUI thread and deliver the result back on it."""

from __future__ import annotations

import contextlib
import logging
import sys
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal

from pwgui.errors import PwguiError

log = logging.getLogger(__name__)


class _Signals(QObject):
    finished = Signal(object)
    failed = Signal(object)


class _Task(QRunnable):
    def __init__(self, fn: Callable[[], Any]) -> None:
        super().__init__()
        self.fn = fn
        self.signals = _Signals()
        self.setAutoDelete(True)

    def run(self) -> None:
        try:
            result = self.fn()
        except Exception as exc:  # delivered to the GUI thread, never swallowed
            self._emit(self.signals.failed, exc)
        else:
            self._emit(self.signals.finished, result)

    @staticmethod
    def _emit(signal: Any, value: object) -> None:
        # The receiver side may be gone (window closed, application quitting): nothing to deliver.
        with contextlib.suppress(RuntimeError):
            signal.emit(value)


_alive: set[_Signals] = set()  # keep signal objects alive until delivery


def run_in_background(
    fn: Callable[[], Any],
    on_done: Callable[[Any], None],
    on_error: Callable[[BaseException], None] | None = None,
    owner: QObject | None = None,
) -> None:
    """Call ``fn()`` in the global thread pool; ``on_done``/``on_error`` run in the GUI thread.

    If ``owner`` (typically the widget whose state the callbacks update) is destroyed before the
    task finishes, the callbacks are skipped. Without ``on_error``, an error PWGui did not raise on
    purpose goes to ``sys.excepthook``, as from a slot: the crash dialog shows it.
    """
    task = _Task(fn)
    signals = task.signals
    _alive.add(signals)
    owner_alive = [True]
    if owner is not None:
        owner.destroyed.connect(lambda *_: owner_alive.__setitem__(0, False))

    def done(result: object) -> None:
        _alive.discard(signals)
        if owner_alive[0]:
            on_done(result)

    def failed(exc: object) -> None:
        _alive.discard(signals)
        assert isinstance(exc, Exception)
        expected = isinstance(exc, PwguiError | OSError)
        if not owner_alive[0]:
            return
        if on_error is not None:
            if not expected:  # the callback shows the message; a report needs the traceback
                log.error("Background task failed: %s", exc, exc_info=exc)
            on_error(exc)
        elif expected:
            log.error("Background task failed: %s", exc)
        else:
            sys.excepthook(type(exc), exc, exc.__traceback__)

    signals.finished.connect(done)
    signals.failed.connect(failed)
    QThreadPool.globalInstance().start(task)
