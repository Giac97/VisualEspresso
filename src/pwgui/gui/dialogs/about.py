# SPDX-License-Identifier: GPL-3.0-or-later
"""About dialog."""

from __future__ import annotations

from PySide6.QtWidgets import QMessageBox, QWidget

from pwgui import __version__

ABOUT_HTML = f"""
<h3>PWGui {__version__}</h3>
<p>A graphical environment for <a href="https://www.quantum-espresso.org">Quantum ESPRESSO</a>.</p>
<p>PWGui is free software: you can redistribute it and/or modify it under the terms of the
GNU General Public License as published by the Free Software Foundation, either version 3 of the
License, or (at your option) any later version. It comes with ABSOLUTELY NO WARRANTY.</p>
<p>Results obtained with Quantum ESPRESSO should cite the references listed at
<a href="http://www.quantum-espresso.org/quote">quantum-espresso.org/quote</a> and printed by
each QE program.</p>
"""


def show_about(parent: QWidget) -> None:
    QMessageBox.about(parent, "About PWGui", ABOUT_HTML)
