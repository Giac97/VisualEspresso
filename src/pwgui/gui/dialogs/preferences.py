# SPDX-License-Identifier: GPL-3.0-or-later
"""Preferences: appearance, Quantum ESPRESSO executables, pseudopotential directories."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from pwgui.gui.settings import GuiSettings
from pwgui.gui.theme import ThemeMode


def _path_row(edit: QLineEdit, directory: bool, parent: QWidget) -> QWidget:
    row = QWidget(parent)
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(edit, 1)
    browse = QPushButton("Browse…", row)

    def pick() -> None:
        if directory:
            path = QFileDialog.getExistingDirectory(parent, "Choose directory", edit.text())
        else:
            path, _ = QFileDialog.getOpenFileName(parent, "Choose executable", edit.text())
        if path:
            edit.setText(path)

    browse.clicked.connect(pick)
    layout.addWidget(browse)
    return row


class PreferencesDialog(QDialog):
    def __init__(self, settings: GuiSettings, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.settings = settings
        self.setWindowTitle("Preferences")
        self.resize(640, 420)
        tabs = QTabWidget(self)

        # Appearance
        appearance = QWidget()
        form = QFormLayout(appearance)
        self.theme = QComboBox()
        for mode, label in [
            (ThemeMode.SYSTEM, "Follow system"),
            (ThemeMode.LIGHT, "Light"),
            (ThemeMode.DARK, "Dark"),
        ]:
            self.theme.addItem(label, mode.value)
        self.theme.setCurrentIndex(self.theme.findData(settings.theme.value))
        form.addRow("Theme", self.theme)
        tabs.addTab(appearance, "Appearance")

        # Quantum ESPRESSO
        qe = QWidget()
        form = QFormLayout(qe)
        self.bin_dir = QLineEdit(settings.qe_bin_dir)
        self.bin_dir.setPlaceholderText("Empty: find pw.x on PATH")
        form.addRow("Executables directory", _path_row(self.bin_dir, True, self))
        self.mpirun = QLineEdit(settings.mpirun)
        self.mpirun.setPlaceholderText("Empty: run serially")
        form.addRow("MPI launcher (mpirun)", _path_row(self.mpirun, False, self))
        note = QLabel(
            "Use the mpirun that matches the MPI library pw.x was built with. The executables and "
            "QE version will be checked here once detection lands (WP2)."
        )
        note.setWordWrap(True)
        note.setProperty("role", "muted")
        form.addRow(note)
        tabs.addTab(qe, "Quantum ESPRESSO")

        # Pseudopotentials
        pseudos = QWidget()
        column = QVBoxLayout(pseudos)
        column.addWidget(QLabel("Directories searched for pseudopotential (UPF) files:"))
        self.dirs = QListWidget()
        self.dirs.addItems([str(d) for d in settings.pseudo_dirs])
        column.addWidget(self.dirs)
        buttons = QHBoxLayout()
        add = QPushButton("Add…")
        remove = QPushButton("Remove")
        add.clicked.connect(self._add_dir)
        remove.clicked.connect(
            lambda: [self.dirs.takeItem(self.dirs.row(i)) for i in self.dirs.selectedItems()]
        )
        buttons.addWidget(add)
        buttons.addWidget(remove)
        buttons.addStretch(1)
        column.addLayout(buttons)
        tabs.addTab(pseudos, "Pseudopotentials")

        box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(tabs)
        layout.addWidget(box)

    def _add_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Add pseudopotential directory")
        if path:
            self.dirs.addItem(path)

    def accept(self) -> None:
        self.settings.theme = ThemeMode(self.theme.currentData())
        self.settings.qe_bin_dir = self.bin_dir.text().strip()
        self.settings.mpirun = self.mpirun.text().strip()
        self.settings.pseudo_dirs = [
            Path(self.dirs.item(i).text()) for i in range(self.dirs.count())
        ]
        super().accept()
