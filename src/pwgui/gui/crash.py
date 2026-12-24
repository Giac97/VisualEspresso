# SPDX-License-Identifier: GPL-3.0-or-later
"""Uncaught exceptions of the GUI: a dialog with a report instead of a silent traceback.

:class:`CrashHandler` takes ``sys.excepthook`` (slots, event handlers, unhandled worker errors) and
``threading.excepthook``. It logs the traceback, keeps a report (core ``report``) and shows
:class:`CrashDialog` from the event loop, never from inside the code that failed. There is one
dialog: errors that arrive while it is open are added to it. Nothing is sent anywhere.
"""

from __future__ import annotations

import contextlib
import logging
import sys
import threading
import traceback
from collections.abc import Callable
from pathlib import Path
from types import TracebackType

from PySide6.QtCore import QObject, Qt, Signal, qVersion
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QLabel,
    QPlainTextEdit,
    QVBoxLayout,
    QWidget,
)

from pwgui.core.report import (
    CrashReport,
    Info,
    Privacy,
    build_report,
    exception_details,
    exception_summary,
    log_tail,
    save_report,
    system_info,
)
from pwgui.gui.theme import monospace_font

log = logging.getLogger("pwgui.gui")

#: which error it is: its type, the places in the code it came through, and its message
Signature = tuple[str, str, str]
#: different errors whose reports one dialog shows in full
MAX_SHOWN = 5
#: different errors of one session that are logged with their traceback and kept: a message that
#: changes each time (a position in a mouse event) must not fill the disk
MAX_KEPT = 50

CONTINUES = (
    "PWGui goes on, but what you were doing may be incomplete: save your work, and restart PWGui "
    "if it behaves oddly. Running calculations are not affected: they are separate processes."
)
PREVIOUS = (
    "The last time, PWGui closed because of an error in one of its compiled parts. Calculations "
    "that were running went on without it: open their project to see them."
)
NOT_STARTED = (
    "PWGui could not start. Running calculations are not affected: they are separate processes."
)
PRIVACY = (
    "PWGui sends this report nowhere. Your home directory, user name and computer name are "
    "replaced in it, but it can name files and structures: read it before you pass it on."
)


def gui_info() -> Info:
    """What core cannot know: the Qt library in use and the platform plugin."""
    return (("Qt", qVersion()), ("Qt platform", QGuiApplication.platformName()))


def _label(text: str, role: str = "") -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    label.setTextFormat(Qt.TextFormat.PlainText)
    if role:
        label.setProperty("role", role)
    return label


class ReportDialog(QDialog):
    """A report to read, copy or save."""

    def __init__(self, heading: str, sentence: str, text: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Problem Report")
        self.resize(720, 560)
        self.heading = _label(heading, "heading")
        self.sentence = _label(sentence)
        self.view = QPlainTextEdit()
        self.view.setReadOnly(True)
        self.view.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.view.setFont(monospace_font())
        self.view.setAccessibleName("Report")
        self.view.setPlainText(text)
        self.status = _label("", "muted")
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        self.copy_button = self.buttons.addButton("Copy", QDialogButtonBox.ButtonRole.ActionRole)
        self.save_button = self.buttons.addButton("Save…", QDialogButtonBox.ButtonRole.ActionRole)
        for button in (self.copy_button, self.save_button):
            button.setAutoDefault(False)
        self.copy_button.clicked.connect(self.copy)
        self.save_button.clicked.connect(self.save)
        self.buttons.rejected.connect(self.reject)
        self.body = QVBoxLayout(self)
        for widget in (self.heading, self.sentence):
            self.body.addWidget(widget)
        self.body.addWidget(self.view, 1)
        self.body.addWidget(_label(PRIVACY, "muted"))
        self.body.addWidget(self.status)
        self.body.addWidget(self.buttons)

    def text(self) -> str:
        return self.view.toPlainText()

    def copy(self) -> None:
        QApplication.clipboard().setText(self.text())
        self._say("Copied.", "muted")

    def ask_path(self) -> str:
        return QFileDialog.getSaveFileName(
            self, "Save Report", "pwgui-report.txt", "Text files (*.txt);;All files (*)"
        )[0]

    def save(self) -> None:
        path = self.ask_path()
        if not path:
            return
        try:
            Path(path).write_text(self.text(), encoding="utf-8")
        except OSError as exc:
            self._say(f"Error: cannot write {path} ({exc}). Choose another folder.", "issue-error")
        else:
            self._say(f"Saved to {path}.", "muted")

    def _say(self, text: str, role: str) -> None:
        self.status.setText(text)
        self.status.setProperty("role", role)
        self.status.style().unpolish(self.status)
        self.status.style().polish(self.status)


class CrashDialog(ReportDialog):
    """The errors of this session that nobody caught, in one window."""

    def __init__(self, sentence: str = CONTINUES, parent: QWidget | None = None) -> None:
        super().__init__("", sentence, "", parent)
        self.setWindowTitle("PWGui: Unexpected Error")
        self.counts: dict[Signature, int] = {}
        self.ignore = QCheckBox("Do not show this again until PWGui is restarted")
        self.body.insertWidget(self.body.indexOf(self.buttons), self.ignore)

    def add(self, signature: Signature, report: CrashReport) -> None:
        new = signature not in self.counts
        self.counts[signature] = self.counts.get(signature, 0) + 1
        if new and len(self.counts) <= MAX_SHOWN:
            before = f"{self.text()}\n{'=' * 72}\n\n" if self.text() else ""
            self.view.setPlainText(before + report.text)
        if len(self.counts) == 1:
            self.heading.setText(f"Something went wrong: {report.summary}")
        total = sum(self.counts.values())
        if total > 1:
            kinds = len(self.counts)
            text = f"{total} errors so far" + (f", {kinds} different" if kinds > 1 else "")
            if kinds > MAX_SHOWN:
                text += f"; the first {MAX_SHOWN} are shown, all are in the log"
            self._say(f"{text}.", "muted")


class CrashHandler(QObject):
    """Install once, after the QApplication exists; ``uninstall`` restores the hooks."""

    #: from any thread: signature, report
    crashed = Signal(object, object)

    def __init__(
        self, log_dir: Path, privacy: Callable[[], Privacy], parent: QObject | None = None
    ) -> None:
        super().__init__(parent)
        self.log_dir = log_dir
        #: the names to replace; asked again for each report, as clusters come and go
        self.privacy = privacy
        #: asks the main window for Quantum ESPRESSO's version, once there is one
        self.qe: Callable[[], str | None] = lambda: None
        self.window: QWidget | None = None
        self.dialog: CrashDialog | None = None
        #: errors the user does not want to see again, whatever their message
        self.ignored: set[tuple[str, str]] = set()
        self._info_extra = gui_info()
        self._lock = threading.Lock()
        self._seen: dict[Signature, int] = {}
        self._reports: dict[Signature, CrashReport] = {}
        self._hooks = (sys.excepthook, threading.excepthook)
        # queued: a dialog must not open inside a paint event or a slot that just failed
        self.crashed.connect(self._show, Qt.ConnectionType.QueuedConnection)

    def install(self) -> None:
        self._hooks = (sys.excepthook, threading.excepthook)
        sys.excepthook = self.handle
        threading.excepthook = self._handle_thread

    def uninstall(self) -> None:
        sys.excepthook, threading.excepthook = self._hooks

    # ------------------------------------------------------------------ hooks (any thread)
    def handle(
        self, kind: type[BaseException], exc: BaseException, tb: TracebackType | None
    ) -> None:
        if not issubclass(kind, Exception):  # Ctrl+C in the terminal
            self._hooks[0](kind, exc, tb)
            return
        try:
            signature, report = self.record(kind, exc, tb)
            self.crashed.emit(signature, report)
        except Exception:  # never lose the error itself
            traceback.print_exc()
            sys.__excepthook__(kind, exc, tb)

    def _handle_thread(self, args: threading.ExceptHookArgs) -> None:
        if args.exc_type is SystemExit:  # how a thread ends itself
            return
        exc = args.exc_value if args.exc_value is not None else args.exc_type()
        self.handle(args.exc_type, exc, args.exc_traceback)

    def record(
        self, kind: type[BaseException], exc: BaseException, tb: TracebackType | None
    ) -> tuple[Signature, CrashReport]:
        """Log the error and keep its report; the same error again is only counted."""
        places = "\n".join(f"{f.filename}:{f.lineno}" for f in traceback.extract_tb(tb))
        summary = exception_summary(exc)
        signature = (kind.__name__, places, summary)
        with self._lock:
            n = self._seen[signature] = self._seen.get(signature, 0) + 1
            known = self._reports.get(signature)
            keep = len(self._reports) < MAX_KEPT
        if known is not None:
            if n.bit_count() == 1:  # 2, 4, 8, …: an error in a paint event would fill the log
                log.error("The same error again (%d times): %s", n, summary)
            return signature, known
        lines = log_tail(self.log_dir)
        log.critical("Unexpected error: %s", summary, exc_info=(kind, exc, tb) if keep else None)
        report = build_report(
            summary,
            exception_details(kind, exc, tb),
            system_info(self.qe(), self._info_extra),
            lines,
            self.privacy(),
        )
        if keep:
            report = save_report(report, self.log_dir)
            with self._lock:
                self._reports[signature] = report
        return signature, report

    # ------------------------------------------------------------------ dialogs (GUI thread)
    def _show(self, signature: Signature, report: CrashReport) -> None:
        if signature[:2] in self.ignored:
            return
        try:
            if self.dialog is None:
                self._open(CrashDialog(parent=self._parent()))
            assert self.dialog is not None
            self.dialog.add(signature, report)
            if not self.dialog.isVisible():  # hidden with the dialog it belongs to
                self.dialog.show()
        except Exception:  # an error here must not come back through the hook
            log.exception("Cannot show the crash report %s", report.path)

    def _parent(self) -> QWidget | None:
        """On top of a modal dialog, which would block a window beside it."""
        return QApplication.activeModalWidget() or self.window

    def _open(self, dialog: CrashDialog) -> None:
        dialog.finished.connect(self._closed)
        dialog.destroyed.connect(lambda: self._gone(dialog))  # with the window it belongs to
        self.dialog = dialog
        dialog.show()

    def _closed(self) -> None:
        dialog, self.dialog = self.dialog, None
        if dialog is not None:
            if dialog.ignore.isChecked():
                self.ignored |= {signature[:2] for signature in dialog.counts}
            dialog.deleteLater()

    def _gone(self, dialog: CrashDialog) -> None:
        if self.dialog is dialog:
            self.dialog = None

    def offer(self, report: CrashReport) -> None:
        """Show the hard crash of an earlier session."""
        dialog = CrashDialog(PREVIOUS, self._parent())
        dialog.ignore.hide()
        dialog.add(("previous session", "", ""), report)
        dialog.heading.setText("PWGui closed unexpectedly the last time")
        self._open(dialog)

    def startup_failed(self, exc: Exception) -> None:
        """The main window could not be made: show why, then let the program end."""
        signature, report = self.record(type(exc), exc, exc.__traceback__)
        with contextlib.suppress(RuntimeError):
            dialog = CrashDialog(NOT_STARTED)
            dialog.ignore.hide()
            dialog.add(signature, report)
            dialog.exec()


__all__ = ["CrashDialog", "CrashHandler", "ReportDialog", "gui_info"]
