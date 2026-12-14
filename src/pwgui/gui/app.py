# SPDX-License-Identifier: GPL-3.0-or-later
"""Application entry point: ``pwgui-gui`` or ``python -m pwgui.gui``."""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Sequence

from pwgui import __version__


def _prepare_environment() -> None:
    # VTK's Qt widget renders through X11/GLX. Under a Wayland session, use XWayland unless the
    # user chose a platform explicitly or disabled the 3D view.
    if (
        sys.platform.startswith("linux")
        and os.environ.get("WAYLAND_DISPLAY")
        and "QT_QPA_PLATFORM" not in os.environ
        and os.environ.get("PWGUI_NO_3D", "") in ("", "0")
    ):
        os.environ["QT_QPA_PLATFORM"] = "xcb"


def main(argv: Sequence[str] | None = None) -> int:
    _prepare_environment()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    from PySide6.QtWidgets import QApplication

    from pwgui.gui.main_window import MainWindow
    from pwgui.gui.settings import GuiSettings
    from pwgui.gui.theme import apply_theme

    app = QApplication(list(argv) if argv is not None else sys.argv)
    app.setApplicationName("PWGui")
    app.setOrganizationName("PWGui")
    app.setApplicationVersion(__version__)
    app.setDesktopFileName("pwgui")

    settings = GuiSettings()
    apply_theme(app, settings.theme)
    window = MainWindow(settings)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
