# SPDX-License-Identifier: GPL-3.0-or-later
"""The crash dialog, and window settings across versions (M8 WP5)."""

import os
import subprocess
import sys
import threading
import warnings

import pytest
from PySide6.QtCore import QByteArray, QSettings, Qt, QTimer
from PySide6.QtWidgets import QApplication, QDialog, QDockWidget, QMainWindow, QWidget

import pwgui.gui.settings as settings_module
from pwgui.core import report
from pwgui.core.report import CrashReport, Privacy
from pwgui.core.settings_format import add_number
from pwgui.errors import PwguiError
from pwgui.gui.crash import MAX_SHOWN, CrashDialog, CrashHandler
from pwgui.gui.main_window import STATE_VERSION, MainWindow
from pwgui.gui.settings import GuiSettings
from pwgui.gui.workers import run_in_background

pytestmark = pytest.mark.gui


# ------------------------------------------------------------------------------ crashes
@pytest.fixture
def handler(qtbot):
    # with the hooks installed after pytest-qt's, which would fail the test
    h = CrashHandler(report.default_log_dir(), lambda: Privacy(users=("ana",)))
    h.install()
    yield h
    h.uninstall()
    if h.dialog is not None:
        h.dialog.close()


def raise_from_slot(error: Exception) -> None:
    def slot() -> None:
        raise error

    QTimer.singleShot(0, slot)


def wait_for_errors(qtbot, handler, n: int) -> CrashDialog:
    qtbot.waitUntil(lambda: bool(handler.dialog) and sum(handler.dialog.counts.values()) == n)
    return handler.dialog


def test_an_exception_in_a_slot_shows_a_report(qtbot, handler) -> None:
    raise_from_slot(ValueError("bad value of ana"))
    dialog = wait_for_errors(qtbot, handler, 1)
    assert dialog.isVisible()
    assert dialog.heading.text() == "Something went wrong: ValueError: bad value of <user>"
    assert "Running calculations are not affected" in dialog.sentence.text()
    assert "Traceback" in dialog.text()
    assert "raise error" in dialog.text()
    assert not dialog.isModal()  # work can be saved
    assert report.last_crash(handler.log_dir, Privacy()) == dialog.text()


def test_an_exception_in_an_event_handler_is_caught(qtbot, handler) -> None:
    class Broken(QWidget):
        def paintEvent(self, event) -> None:
            raise KeyError("paint")

    widget = Broken()
    qtbot.addWidget(widget)
    widget.show()
    qtbot.waitUntil(lambda: handler.dialog is not None)
    assert "KeyError: 'paint'" in handler.dialog.heading.text()


def test_an_exception_in_a_thread_is_caught(qtbot, handler) -> None:
    def fail() -> None:
        raise RuntimeError("in a thread")

    threading.Thread(target=fail).start()
    assert "in a thread" in wait_for_errors(qtbot, handler, 1).text()


def test_a_thread_that_ends_itself_is_no_error(qtbot, handler) -> None:
    thread = threading.Thread(target=sys.exit)
    thread.start()
    thread.join()
    QApplication.processEvents()
    assert handler.dialog is None


def test_worker_errors(qtbot, handler, caplog) -> None:
    def fail(error: Exception):
        def fn() -> None:
            raise error

        return fn

    run_in_background(fail(ZeroDivisionError("bug")), lambda _: None)
    assert "ZeroDivisionError" in wait_for_errors(qtbot, handler, 1).text()

    # an error raised on purpose is a message, as before
    run_in_background(fail(PwguiError("no such file")), lambda _: None)
    qtbot.waitUntil(lambda: "Background task failed: no such file" in caplog.text)
    # a handled one goes to its handler, and its traceback to the log
    seen = []
    run_in_background(fail(IndexError("handled")), lambda _: None, seen.append)
    qtbot.waitUntil(lambda: len(seen) == 1)
    assert "IndexError: handled" in caplog.text
    QApplication.processEvents()
    assert sum(handler.dialog.counts.values()) == 1


def test_many_errors_share_one_dialog(qtbot, handler) -> None:
    def same() -> None:
        raise ValueError("again and again")

    for _ in range(20):
        QTimer.singleShot(0, same)
    raise_from_slot(TypeError("another"))
    dialog = wait_for_errors(qtbot, handler, 21)
    dialogs = [w for w in QApplication.topLevelWidgets() if isinstance(w, CrashDialog)]
    assert [d for d in dialogs if d.isVisible()] == [dialog]
    assert dialog.text().count("ValueError: again and again") == 2  # one report: head, traceback
    assert "TypeError: another" in dialog.text()
    assert dialog.status.text() == "21 errors so far, 2 different."
    assert len(list((handler.log_dir / "crashes").iterdir())) == 2


def test_a_dialog_shows_a_few_reports_in_full(qtbot) -> None:
    dialog = CrashDialog()
    qtbot.addWidget(dialog)
    for i in range(MAX_SHOWN + 2):
        dialog.add(("E", "f", str(i)), CrashReport("s", f"<report {i}>"))
    assert dialog.text().count("<report") == MAX_SHOWN
    assert "all are in the log" in dialog.status.text()


def test_a_changing_message_does_not_fill_the_disk(qtbot, handler, monkeypatch) -> None:
    import pwgui.gui.crash as crash_module

    monkeypatch.setattr(crash_module, "MAX_KEPT", 3)
    for i in range(8):
        raise_from_slot(ValueError(f"position {i}"))
    dialog = wait_for_errors(qtbot, handler, 8)
    assert dialog.status.text().startswith("8 errors so far, 8 different")
    assert len(list((handler.log_dir / "crashes").iterdir())) == 3
    dialog.ignore.setChecked(True)
    dialog.close()
    raise_from_slot(ValueError("position 9"))  # the same place: silenced
    qtbot.wait(50)
    assert handler.dialog is None


@pytest.mark.parametrize("ignore", [True, False])
def test_an_error_can_be_silenced(qtbot, handler, ignore) -> None:
    def same() -> None:
        raise ValueError("every second")

    QTimer.singleShot(0, same)
    first = wait_for_errors(qtbot, handler, 1)
    first.ignore.setChecked(ignore)
    first.close()
    assert handler.dialog is None
    QTimer.singleShot(0, same)
    qtbot.wait(50)
    assert (handler.dialog is None) == ignore
    raise_from_slot(TypeError("a new one"))  # still shown
    qtbot.waitUntil(lambda: bool(handler.dialog) and "a new one" in handler.dialog.text())


def test_the_dialog_survives_the_window_it_belonged_to(qtbot, handler) -> None:
    modal = QDialog()
    modal.setModal(True)
    modal.show()
    raise_from_slot(ValueError("one"))
    dialog = wait_for_errors(qtbot, handler, 1)
    assert dialog.parent() is modal  # else the modal dialog would block it
    modal.close()
    modal.deleteLater()
    qtbot.waitUntil(lambda: handler.dialog is None)
    raise_from_slot(ValueError("two"))
    assert "two" in wait_for_errors(qtbot, handler, 1).text()


def test_ctrl_c_is_not_a_crash(qtbot, handler) -> None:
    passed = []
    handler._hooks = (lambda *args: passed.append(args[0]), handler._hooks[1])
    sys.excepthook(KeyboardInterrupt, KeyboardInterrupt(), None)
    QApplication.processEvents()
    assert passed == [KeyboardInterrupt]
    assert handler.dialog is None


def test_copy_and_save(qtbot, tmp_path, monkeypatch) -> None:
    dialog = CrashDialog()
    qtbot.addWidget(dialog)
    dialog.add(("E", "f", ""), CrashReport("s", "the report: ü\n"))
    qtbot.mouseClick(dialog.copy_button, Qt.MouseButton.LeftButton)
    assert QApplication.clipboard().text() == "the report: ü\n"
    target = tmp_path / "r.txt"
    monkeypatch.setattr(dialog, "ask_path", lambda: str(target))
    qtbot.mouseClick(dialog.save_button, Qt.MouseButton.LeftButton)
    assert target.read_text(encoding="utf-8") == "the report: ü\n"
    monkeypatch.setattr(dialog, "ask_path", lambda: str(tmp_path / "missing" / "r.txt"))
    dialog.save()
    assert dialog.status.text().startswith("Error:")
    assert dialog.status.property("role") == "issue-error"


def test_help_menu_shows_the_report(qtbot) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    report.save_report(CrashReport("s", "an earlier crash"), report.default_log_dir())
    window.act_report.trigger()
    dialog = next(d for d in window.findChildren(QDialog) if hasattr(d, "copy_button"))
    assert "an earlier crash" in dialog.text()
    assert "Qt platform" in dialog.text()
    dialog.close()


# ------------------------------------------------------------------------------ the whole program
def start_app(tmp_path, body: str) -> subprocess.CompletedProcess:
    """``app.main`` in its own process, with ``body`` run by a timer; ``main`` quits after it."""
    code = f"""
import faulthandler, sys
from PySide6.QtCore import QSettings, QTimer
from PySide6.QtWidgets import QApplication
QSettings.setDefaultFormat(QSettings.Format.IniFormat)
QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, {str(tmp_path)!r})
from pwgui.gui import app, crash, main_window
def dialogs():
    return [w for w in QApplication.topLevelWidgets()
            if isinstance(w, crash.CrashDialog) and w.isVisible()]
def body():
{body}
original = main_window.MainWindow.reopen_last_project
def started(self):
    original(self)
    QTimer.singleShot(0, body)
    QTimer.singleShot(1500, QApplication.quit)
main_window.MainWindow.reopen_last_project = started
sys.exit(app.main(["pwgui-gui"]))
"""
    return subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "HOME": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_a_fault_is_offered_at_the_next_start(tmp_path) -> None:
    log_dir = report.default_log_dir()
    first = start_app(tmp_path, "    faulthandler._sigsegv()")
    assert first.returncode != 0
    assert len(list(log_dir.glob("session-*.trace"))) == 1
    show = "    print([d.heading.text() for d in dialogs()], flush=True)"
    second = start_app(tmp_path, show)
    assert second.returncode == 0, second.stderr
    assert "PWGui closed unexpectedly the last time" in second.stdout
    third = start_app(tmp_path, show)
    assert (third.returncode, third.stdout.strip()) == (0, "[]")
    assert list(log_dir.glob("session-*.trace")) == []
    assert "PWGui started." in (log_dir / "pwgui.log").read_text()


def test_the_program_goes_on_after_an_exception(tmp_path) -> None:
    result = start_app(
        tmp_path,
        "    QTimer.singleShot(500, lambda: print(len(dialogs()), 'dialog', flush=True))\n"
        "    raise ValueError('oops')",
    )
    assert (result.returncode, result.stdout.strip()) == (0, "1 dialog"), result.stderr
    assert "ValueError: oops" in (report.last_crash(report.default_log_dir(), Privacy()) or "")


def test_a_failed_start_says_why(qtbot, monkeypatch) -> None:
    shown = []
    monkeypatch.setattr(CrashDialog, "exec", lambda self: shown.append(self))
    handler = CrashHandler(report.default_log_dir(), Privacy)
    try:
        raise RuntimeError("no window")
    except RuntimeError as exc:
        handler.startup_failed(exc)
    assert "could not start" in shown[0].sentence.text()
    assert "no window" in shown[0].text()


# ------------------------------------------------------------------------------ window settings
def stored(**values) -> QSettings:
    q = QSettings()
    for key, value in values.items():
        q.setValue(key.replace("__", "/"), value)
    q.sync()
    return q


def copies(q: QSettings) -> list[str]:
    from pathlib import Path

    return sorted(p.name for p in Path(q.fileName()).parent.glob("*.bak"))


def content(q: QSettings) -> bytes:
    from pathlib import Path

    return Path(q.fileName()).read_bytes()


def test_settings_without_a_number_load_unchanged(qtbot) -> None:
    q = stored(ui__theme="dark", projects__recent='["/a"]', other__key="kept")
    before = content(q)
    settings = GuiSettings()
    assert settings.theme.value == "dark"
    assert [str(p) for p in settings.recent_projects] == ["/a"]
    assert settings.notes == ()
    settings.q.sync()
    assert content(q) == before  # opening writes nothing

    settings.clear_recent_projects()
    settings.q.sync()
    again = GuiSettings()
    assert int(again.value("format")) == 1
    assert again.theme.value == "dark"
    assert again.value("other/key") == "kept"
    assert [name.rsplit(".", 2)[1:] for name in copies(q)] == [["format-0", "bak"]]
    again.reopen_last_project = False
    assert len(copies(q)) == 1


def test_two_windows_migrate_once(qtbot) -> None:
    q = stored(ui__theme="dark")
    first, second = GuiSettings(), GuiSettings()
    first.set_value("ui/theme", "light")
    first.q.sync()
    second.reopen_last_project = False
    assert GuiSettings().theme.value == "light"  # not the value the second one had read
    assert len(copies(q)) == 1


def test_settings_of_an_older_format_are_migrated(qtbot, monkeypatch) -> None:
    def rename(values):
        values = dict(values)
        if "ui/colors" in values:
            values["ui/theme"] = values.pop("ui/colors")
        return values

    monkeypatch.setattr(settings_module, "MIGRATIONS", [add_number, rename])
    q = stored(format=1, ui__colors="dark")
    before = content(q)
    settings = GuiSettings()
    assert settings.theme.value == "dark"
    assert content(q) == before
    settings.reopen_last_project = False
    settings.q.sync()
    assert sorted(settings.q.allKeys()) == ["format", "projects/reopen_last", "ui/theme"]
    assert GuiSettings().theme.value == "dark"
    assert copies(q)[0].endswith(".format-1.bak")


def test_newer_settings_warn_and_are_copied(qtbot) -> None:
    q = stored(format=7, ui__theme="light", new__thing="x")
    before = content(q)
    settings = GuiSettings()
    assert "newer version of PWGui" in settings.notes[0]
    assert settings.theme.value == "light"
    window = MainWindow(settings)
    qtbot.addWidget(window)
    qtbot.waitUntil(lambda: "newer version of PWGui" in window.log_panel.view.toPlainText())
    assert content(q) == before
    window.close()
    from pathlib import Path

    copy = next(Path(q.fileName()).parent.glob("*.format-7.bak"))
    assert copy.read_bytes() == before
    assert GuiSettings().value("new/thing") == "x"
    assert GuiSettings().notes == ()


def test_settings_are_not_replaced_without_a_copy(qtbot, monkeypatch, caplog) -> None:
    q = stored(format=7, ui__theme="light")
    before = content(q)

    def full(path, label):
        raise OSError("disk full")

    monkeypatch.setattr(settings_module, "backup", full)
    GuiSettings().reopen_last_project = False
    q.sync()
    assert content(q) == before
    assert "disk full" in caplog.text


def layout_of_another_version(version: int) -> QByteArray:
    """The state of a window with one dock PWGui has and one it does not."""
    window = QMainWindow()
    for name in ("ProjectDock", "GoneDock"):
        dock = QDockWidget(name, window)
        dock.setObjectName(name)
        window.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
    return window.saveState(version)


@pytest.mark.parametrize(
    "state",
    [
        lambda: layout_of_another_version(STATE_VERSION + 1),
        lambda: layout_of_another_version(STATE_VERSION),
        lambda: QByteArray(b"\x00\x00\x00\xff garbage"),
        lambda: QByteArray(),
        lambda: "text",
        lambda: 5,
    ],
)
def test_a_foreign_layout_cannot_break_the_start(qtbot, state) -> None:
    value = state()
    stored(window__state=value, window__geometry=value)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        window = MainWindow(GuiSettings())
    qtbot.addWidget(window)
    window.show()
    docks = (window.explorer_dock, window.properties_dock, window.log_dock, window.jobs_dock)
    for dock in docks:
        assert dock.isVisibleTo(window)
        assert window.dockWidgetArea(dock) != Qt.DockWidgetArea.NoDockWidgetArea
    assert window.width() > 300
    assert window.height() > 200


def test_the_windows_own_layout_comes_back(qtbot) -> None:
    window = MainWindow(GuiSettings())
    qtbot.addWidget(window)
    window.show()
    window.properties_dock.hide()
    window.close()
    again = MainWindow(GuiSettings())
    qtbot.addWidget(again)
    assert not again.properties_dock.isVisibleTo(again)
    assert again.explorer_dock.isVisibleTo(again)
