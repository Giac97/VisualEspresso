# SPDX-License-Identifier: GPL-3.0-or-later
"""Tools → Input Variable Reference: browse QE's own input documentation (pw.x, ph.x, pp.x)."""

from __future__ import annotations

from PySide6.QtWidgets import QComboBox, QDialog, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from pwgui.core.qe.schema.registry import PROGRAMS, Program, load_schema, resolve_version
from pwgui.gui.widgets.variable_browser import VariableBrowser


class VariableReferenceDialog(QDialog):
    """Non-modal reference window. ``qe_version`` picks the matching bundled schema."""

    def __init__(self, qe_version: str | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.qe_version = qe_version
        self.schema_version = resolve_version(qe_version)
        self.setWindowTitle("Input Variable Reference")
        self.resize(1100, 720)
        self.program = QComboBox(self)
        for program in PROGRAMS:
            self.program.addItem(f"{program}.x", program)
        self.program.setAccessibleName("Program")
        source = QLabel(self)
        source.setProperty("role", "muted")
        note = f"Documentation from Quantum ESPRESSO {self.schema_version}"
        if qe_version and qe_version != self.schema_version:
            note += f" (closest bundled version to your QE {qe_version})"
        source.setText(note + ".")
        top = QHBoxLayout()
        top.addWidget(QLabel("Program:", self))
        top.addWidget(self.program)
        top.addStretch(1)
        top.addWidget(source)
        self._layout = QVBoxLayout(self)
        self._layout.addLayout(top)
        self.browser: VariableBrowser | None = None
        self.program.currentIndexChanged.connect(self._show_program)
        self._show_program()

    def _show_program(self) -> None:
        program: Program = self.program.currentData()
        browser = VariableBrowser(load_schema(program, self.qe_version), self)
        if self.browser is not None:
            self._layout.replaceWidget(self.browser, browser)
            self.browser.deleteLater()
        else:
            self._layout.addWidget(browser, 1)
        self.browser = browser
        browser.search.setFocus()


__all__ = ["VariableReferenceDialog"]
