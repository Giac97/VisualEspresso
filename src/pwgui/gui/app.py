# SPDX-License-Identifier: GPL-3.0-or-later
"""Application entry point: ``pwgui-gui`` or ``python -m pwgui.gui``."""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from pwgui import __version__

if TYPE_CHECKING:
    from pwgui.core.report import CrashReport, Privacy, SessionTrace

_MUTTER_COOKIE = ".mutter-Xwaylandauth."
#: connects to the X server named by DISPLAY/XAUTHORITY through libX11, in a child process (a
#: failed connection makes Qt abort, and Xlib prints to stderr)
_X_PROBE = """
import ctypes, sys
try:
    x11 = ctypes.CDLL("libX11.so.6")
except OSError:
    sys.exit(2)
x11.XOpenDisplay.restype = ctypes.c_void_p
x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
display = x11.XOpenDisplay(None)
if not display:
    sys.exit(1)
x11.XCloseDisplay(display)
"""


def _x_display_ok(env: Mapping[str, str]) -> bool:
    """True when the X server accepts a connection with ``env``'s DISPLAY and XAUTHORITY (also
    when libX11 is missing: then Qt's own error is the best report)."""
    import subprocess

    try:
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-c", _X_PROBE],
            env=dict(env),
            capture_output=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode in (0, 2)


def _prepare_environment(
    env: MutableMapping[str, str] | None = None,
    x_ok: Callable[[Mapping[str, str]], bool] = _x_display_ok,
    platform: str = sys.platform,
) -> list[str]:
    """Choose the Qt platform; return notes for the user.

    VTK's Qt widget renders through X11/GLX, so a Wayland session uses XWayland unless the user
    chose a platform or disabled the 3D view. Only when the X server accepts us, though: after
    GNOME Shell restarts, Xwayland has a new cookie file and a shell's ``XAUTHORITY`` is stale.
    Then the newest working ``.mutter-Xwaylandauth.*`` next to it is used; failing that, the GUI
    runs on native Wayland without the 3D view."""
    env = os.environ if env is None else env
    if (
        not platform.startswith("linux")
        or not env.get("WAYLAND_DISPLAY")
        or "QT_QPA_PLATFORM" in env
        or env.get("PWGUI_NO_3D", "") not in ("", "0")
    ):
        return []
    if x_ok(env):
        env["QT_QPA_PLATFORM"] = "xcb"
        return []
    cookie = env.get("XAUTHORITY", "")
    if os.path.basename(cookie).startswith(_MUTTER_COOKIE):
        folder = os.path.dirname(cookie)
        try:
            names = [n for n in os.listdir(folder) if n.startswith(_MUTTER_COOKIE)]
        except OSError:
            names = []
        candidates = sorted(
            (os.path.join(folder, n) for n in names if os.path.join(folder, n) != cookie),
            key=os.path.getmtime,
            reverse=True,
        )
        for candidate in candidates:
            if x_ok({**env, "XAUTHORITY": candidate}):
                env["XAUTHORITY"] = candidate
                env["QT_QPA_PLATFORM"] = "xcb"
                return [
                    f"XAUTHORITY {cookie} is stale (Xwayland restarted); using {candidate}. "
                    "Log out and in again to fix it for every program."
                ]
    env["PWGUI_NO_3D"] = "1"
    return [
        f"Cannot connect to the X server (DISPLAY={env.get('DISPLAY', '')!r}, "
        f"XAUTHORITY={cookie!r}), which the 3D view needs: running on Wayland, and the 3D view "
        "is disabled. If GNOME Shell restarted, log out and in again."
    ]


def main(argv: Sequence[str] | None = None) -> int:
    from pwgui.core import report

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    log_dir = report.default_log_dir()
    privacy = report.Privacy.of_this_computer(report.config_or_none())
    crash = report.take_hard_crash(log_dir, privacy)  # before this session's lines join the log
    log_file = report.open_log_file(log_dir)
    if log_file is not None:
        logging.getLogger().addHandler(log_file)
    trace = report.SessionTrace.start(log_dir, report.system_info())
    try:
        return _run(argv, log_dir, privacy, crash, trace)
    finally:
        if trace is not None:
            trace.close()


def _run(
    argv: Sequence[str] | None,
    log_dir: Path,
    privacy: Privacy,
    crash: CrashReport | None,
    trace: SessionTrace | None,
) -> int:
    for note in _prepare_environment():
        logging.getLogger("pwgui.gui").warning("%s", note)

    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication

    from pwgui.core import report
    from pwgui.gui.crash import CrashHandler
    from pwgui.gui.main_window import MainWindow
    from pwgui.gui.settings import GuiSettings
    from pwgui.gui.theme import apply_theme

    app = QApplication(list(argv) if argv is not None else sys.argv)
    app.setApplicationName("PWGui")
    app.setOrganizationName("PWGui")
    app.setApplicationVersion(__version__)
    app.setDesktopFileName("pwgui")
    app.setWindowIcon(QIcon(str(Path(__file__).parent / "resources" / "pwgui.svg")))

    handler = CrashHandler(log_dir, lambda: privacy)
    handler.install()
    try:
        settings = GuiSettings()
        apply_theme(app, settings.theme)
        window = MainWindow(settings)
    except Exception as exc:
        handler.startup_failed(exc)
        return 1
    handler.window = window
    handler.qe = lambda: window.qe_version.version if window.qe_version else None
    handler.privacy = lambda: report.Privacy.of_this_computer(window.config)
    window.show()
    if crash is not None:
        handler.offer(crash)
    window.reopen_last_project()
    code = app.exec()
    handler.uninstall()
    if trace is not None:  # a fault while Python takes the closed window apart concerns nobody
        trace.close()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
