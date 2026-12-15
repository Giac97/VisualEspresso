# SPDX-License-Identifier: GPL-3.0-or-later
"""Preferences: appearance (GUI-only settings) and the shared :class:`~pwgui.config.Config`.

The dialog edits the *file* configuration (``Config.load_file``). Environment overrides
(``PWGUI_QE_BIN_DIR``, ...) apply on top of it at load time and are shown as a note.
"""

from __future__ import annotations

import os

from PySide6.QtWidgets import (
    QCheckBox,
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
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from pwgui.config import ENV_BIN_DIR, ENV_MPIRUN, ENV_PSEUDO_DIRS, Config, qe_default_pseudo_dir
from pwgui.core.qe.version import QEVersion, detect_qe_version
from pwgui.gui.settings import GuiSettings
from pwgui.gui.theme import ThemeMode
from pwgui.gui.workers import run_in_background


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


def _muted(text: str) -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    label.setProperty("role", "muted")
    return label


class PreferencesDialog(QDialog):
    def __init__(self, settings: GuiSettings, config: Config, parent: QWidget | None = None):
        super().__init__(parent)
        self.settings = settings
        self.config = config  # file-level configuration being edited
        self.setWindowTitle("Preferences")
        self.resize(680, 460)
        tabs = QTabWidget(self)

        # --- Appearance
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
        self.reopen_last = QCheckBox("Reopen the last project at start")
        self.reopen_last.setChecked(settings.reopen_last_project)
        form.addRow("Projects", self.reopen_last)
        tabs.addTab(appearance, "Appearance")

        # --- Quantum ESPRESSO
        qe = QWidget()
        form = QFormLayout(qe)
        self.bin_dir = QLineEdit(str(config.qe_bin_dir or ""))
        self.bin_dir.setPlaceholderText("Empty: find pw.x on PATH")
        form.addRow("Executables directory", _path_row(self.bin_dir, True, self))
        self.mpirun = QLineEdit(config.mpirun or "")
        self.mpirun.setPlaceholderText("Empty: run serially")
        form.addRow("MPI launcher (mpirun)", _path_row(self.mpirun, False, self))
        self.mpirun_args = QLineEdit(config.get("qe.mpirun_args"))
        self.mpirun_args.setPlaceholderText("e.g. --bind-to core")
        form.addRow("Launcher arguments", self.mpirun_args)
        self.nprocs = QSpinBox()
        self.nprocs.setRange(1, max(1, os.cpu_count() or 1) * 64)
        self.nprocs.setValue(config.default_nprocs)
        form.addRow("Default MPI processes", self.nprocs)
        self.max_parallel = QSpinBox()
        self.max_parallel.setRange(1, max(1, os.cpu_count() or 1))
        self.max_parallel.setValue(min(config.max_parallel, self.max_parallel.maximum()))
        self.max_parallel.setToolTip(
            "How many local jobs run at the same time; the others wait in the queue. Each job "
            "uses its own MPI processes, so keep jobs × processes within the CPU cores."
        )
        form.addRow("Parallel jobs", self.max_parallel)
        check_row = QWidget()
        row = QHBoxLayout(check_row)
        row.setContentsMargins(0, 0, 0, 0)
        self.check_button = QPushButton("Check")
        self.check_button.setToolTip("Find pw.x with these settings and read its version")
        self.check_button.clicked.connect(self.check_qe)
        self.check_result = QLabel("")
        self.check_result.setWordWrap(True)
        row.addWidget(self.check_button)
        row.addWidget(self.check_result, 1)
        form.addRow("pw.x", check_row)
        form.addRow(
            _muted(
                "Use the mpirun that matches the MPI library pw.x was built with; a mismatched "
                "launcher usually starts N independent serial runs."
            )
        )
        tabs.addTab(qe, "Quantum ESPRESSO")

        # --- Pseudopotentials
        pseudos = QWidget()
        column = QVBoxLayout(pseudos)
        column.addWidget(QLabel("Directories searched for pseudopotential (UPF) files:"))
        self.dirs = QListWidget()
        self.dirs.addItems([str(d) for d in config.pseudo_dirs])
        column.addWidget(self.dirs)
        buttons = QHBoxLayout()
        add = QPushButton("Add…")
        remove = QPushButton("Remove")
        add.clicked.connect(self._add_dir)
        remove.clicked.connect(self._remove_selected)
        buttons.addWidget(add)
        buttons.addWidget(remove)
        buttons.addStretch(1)
        column.addLayout(buttons)
        column.addWidget(
            _muted(f"If the list is empty, QE's default is used: {qe_default_pseudo_dir()}")
        )
        tabs.addTab(pseudos, "Pseudopotentials")

        overridden = [v for v in (ENV_BIN_DIR, ENV_MPIRUN, ENV_PSEUDO_DIRS) if v in os.environ]
        box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(tabs)
        if overridden:
            layout.addWidget(
                _muted(
                    "Note: environment variable(s) "
                    + ", ".join(overridden)
                    + " override these settings in the current session."
                )
            )
        if config.source is not None:
            layout.addWidget(_muted(f"Saved to {config.source}"))
        layout.addWidget(box)

    # ------------------------------------------------------------------ helpers
    def _add_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Add pseudopotential directory")
        if path:
            self.dirs.addItem(path)

    def _remove_selected(self) -> None:
        for item in self.dirs.selectedItems():
            self.dirs.takeItem(self.dirs.row(item))

    def edited_config(self) -> Config:
        """The configuration as currently entered (raises ConfigError on invalid input)."""
        cfg = self.config
        cfg = cfg.with_value("qe.bin_dir", self.bin_dir.text())
        cfg = cfg.with_value("qe.mpirun", self.mpirun.text())
        cfg = cfg.with_value("qe.mpirun_args", self.mpirun_args.text())
        cfg = cfg.with_value("qe.default_nprocs", str(self.nprocs.value()))
        cfg = cfg.with_value("run.max_parallel", str(self.max_parallel.value()))
        dirs = [self.dirs.item(i).text() for i in range(self.dirs.count())]
        return cfg.with_value("pseudos.dirs", os.pathsep.join(dirs))

    def check_qe(self) -> None:
        try:
            cfg = self.edited_config().with_env()
        except Exception as exc:
            self._show_check("error", f"Error: {exc}")
            return
        exe = cfg.find_executable("pw.x")
        if exe is None:
            where = f"in {cfg.qe_bin_dir}" if cfg.qe_bin_dir else "on PATH"
            self._show_check("error", f"Error: pw.x not found {where}.")
            return
        self.check_button.setEnabled(False)
        self.check_result.setProperty("role", "muted")
        self.check_result.setText(f"Checking {exe}…")

        def done(info: object) -> None:
            self.check_button.setEnabled(True)
            if isinstance(info, QEVersion):
                self._show_check("info", f"{exe}: {info.describe()}")
            else:
                self._show_check("error", f"Error: {exe} did not print a QE banner.")

        run_in_background(lambda: detect_qe_version(exe), done, owner=self)

    def _show_check(self, level: str, text: str) -> None:
        self.check_result.setText(text)
        self.check_result.setProperty("role", f"issue-{level}")
        self.check_result.style().unpolish(self.check_result)
        self.check_result.style().polish(self.check_result)

    def accept(self) -> None:
        try:
            new_config = self.edited_config()
        except Exception as exc:
            self._show_check("error", f"Error: {exc}")
            return
        self.settings.theme = ThemeMode(self.theme.currentData())
        self.settings.reopen_last_project = self.reopen_last.isChecked()
        if new_config != self.config:
            new_config.save()
        self.config = new_config
        super().accept()
