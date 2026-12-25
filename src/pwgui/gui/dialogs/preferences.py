# SPDX-License-Identifier: GPL-3.0-or-later
"""Preferences: appearance (GUI-only settings) and the shared :class:`~pwgui.config.Config`:
Quantum ESPRESSO, the other codes (core.codes; M5 WP6) and pseudopotentials.

The dialog edits the *file* configuration (``Config.load_file``). Environment overrides
(``PWGUI_QE_BIN_DIR``, ...) apply on top of it at load time and are shown as a note.
"""

from __future__ import annotations

import os

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from pwgui.config import ENV_BIN_DIR, ENV_MPIRUN, ENV_PSEUDO_DIRS, Config, qe_default_pseudo_dir
from pwgui.core.codes.detect import CodeStatus, CodeVersion, codes_status, probe_version
from pwgui.core.codes.registry import CODES
from pwgui.core.qe.version import QEVersion, detect_qe_version
from pwgui.gui.dialogs.clusters import ClustersPage
from pwgui.gui.help_viewer import leave_help_usable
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
        leave_help_usable(self)
        self.settings = settings
        self.config = config  # file-level configuration being edited
        self.setWindowTitle("Preferences")
        self.resize(720, 500)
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
        bundled = Config().with_bundle()  # what an empty field means in PWGui's own installation
        self.bin_dir.setPlaceholderText(
            f"Empty: the installed one, {bundled.qe_bin_dir}"
            if bundled.qe_bin_dir
            else "Empty: find pw.x on PATH"
        )
        form.addRow("Executables directory", _path_row(self.bin_dir, True, self))
        self.mpirun = QLineEdit(config.mpirun or "")
        self.mpirun.setPlaceholderText(
            "Empty: the installed one, with the installed pw.x; else run serially"
            if bundled.mpirun
            else "Empty: run serially"
        )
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
        # after the other pages: the codes are found with the settings they hold
        # (edited_config reads the clusters page, so it exists first)
        self.clusters_page = ClustersPage(config.clusters)
        tabs.insertTab(2, self._codes_page(config), "Codes")
        tabs.insertTab(3, self.clusters_page, "Clusters")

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

    # ------------------------------------------------------------------ codes
    CODE_COLUMNS = ("Code", "Version", "Programs", "Licence")

    def _codes_page(self, config: Config) -> QWidget:
        """The codes PWGui runs: what is found with these settings, their versions (on Check),
        and the directories of codes other than QE (whose directory is on its own page)."""
        page = QWidget()
        column = QVBoxLayout(page)
        column.addWidget(
            _muted(
                "PWGui finds these codes and never installs them. A property whose program "
                "is missing can still be exported as a deck to run elsewhere."
            )
        )
        self.codes_table = QTableWidget(len(CODES), len(self.CODE_COLUMNS))
        self.codes_table.setHorizontalHeaderLabels(list(self.CODE_COLUMNS))
        self.codes_table.verticalHeader().setVisible(False)
        self.codes_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.codes_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.codes_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        header = self.codes_table.horizontalHeader()
        for col in range(len(self.CODE_COLUMNS) - 1):
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(len(self.CODE_COLUMNS) - 1, QHeaderView.ResizeMode.Stretch)
        self.codes_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.codes_table.itemSelectionChanged.connect(self._show_code_details)
        column.addWidget(self.codes_table)
        self.code_details = _muted("")
        self.code_details.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        column.addWidget(self.code_details)
        form = QFormLayout()
        self.code_dirs: dict[str, QLineEdit] = {}
        self.code_launchers: dict[str, QLineEdit] = {}  # codes with an MPI library of their own
        for c in CODES.values():
            if c.name == "qe":
                continue
            edit = QLineEdit(str(config.bin_dir(c.name) or ""))
            edit.setPlaceholderText("Empty: Quantum ESPRESSO's directory, then PATH")
            edit.setAccessibleName(f"{c.title} directory")
            edit.editingFinished.connect(self.refresh_codes)
            self.code_dirs[c.name] = edit
            form.addRow(f"{c.title} directory", _path_row(edit, True, self))
            if c.own_mpi:
                launcher = QLineEdit(config.get(f"codes.{c.name}.mpirun"))
                launcher.setPlaceholderText(f"Empty: the mpirun next to {c.executables[0]}")
                launcher.setAccessibleName(f"{c.title} MPI launcher")
                launcher.setToolTip(
                    f"The mpirun of the MPI library {c.title} was built with. Another "
                    "library's launcher starts independent copies of it."
                )
                launcher.editingFinished.connect(self.refresh_codes)
                self.code_launchers[c.name] = launcher
                form.addRow(f"{c.title} MPI launcher", _path_row(launcher, False, self))
        column.addLayout(form)
        row = QHBoxLayout()
        self.codes_check = QPushButton("Check Versions")
        self.codes_check.setToolTip("Run each code found with these settings to read its version")
        self.codes_check.setAutoDefault(False)
        self.codes_check.clicked.connect(self.check_codes)
        row.addWidget(self.codes_check)
        row.addStretch(1)
        column.addLayout(row)
        self.code_status: dict[str, CodeStatus] = {}
        self.code_versions: dict[str, CodeVersion | None] = {}
        self._codes_generation = 0
        self.refresh_codes()
        self.codes_table.selectRow(0)
        return page

    def _codes_config(self) -> Config | None:
        try:
            return self.edited_config().effective()
        except Exception as exc:
            self.code_details.setText(f"Error: {exc}")
            return None

    def refresh_codes(self) -> None:
        """Find every code's programs with the settings as entered (file checks only)."""
        cfg = self._codes_config()
        if cfg is None:
            return
        self._codes_generation += 1  # versions of other settings no longer apply
        self.code_status = {s.code.name: s for s in codes_status(cfg)}
        self.code_versions = {}
        for row, status in enumerate(self.code_status.values()):
            found = len(status.programs) - len(status.missing)
            programs = f"{found} of {len(status.programs)} found"
            if not status.found:
                programs += f" (missing {', '.join(status.missing)})"
            version = "Not found" if status.probe_executable is None else "Not checked"
            cells = [status.code.title, version, programs, status.code.licence]
            for col, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setToolTip(
                    "\n".join(f"{e}: {p or 'not found'}" for e, p in status.programs.items())
                )
                self.codes_table.setItem(row, col, item)
        self.codes_table.resizeRowsToContents()
        rows = sum(self.codes_table.rowHeight(r) for r in range(self.codes_table.rowCount()))
        self.codes_table.setFixedHeight(
            rows + self.codes_table.horizontalHeader().height() + 2 * self.codes_table.frameWidth()
        )
        self._show_code_details()

    def check_codes(self) -> None:
        """Read the versions of the codes found, in the background."""
        self.refresh_codes()
        generation = self._codes_generation
        found = {n: s.probe_executable for n, s in self.code_status.items() if s.probe_executable}
        if not found:
            return
        self.codes_check.setEnabled(False)
        for name in found:
            self._set_version(name, "Checking…")

        def probe() -> dict[str, CodeVersion | None]:
            return {n: probe_version(n, exe) for n, exe in found.items() if exe is not None}

        def done(result: object) -> None:
            self.codes_check.setEnabled(True)
            if generation != self._codes_generation or not isinstance(result, dict):
                return
            self.code_versions = result
            for name, version in result.items():
                if version is None:
                    text = "Does not run"
                elif version.version is not None and name != "qe":
                    text = version.version
                else:
                    text = version.detail
                self._set_version(name, text)

        run_in_background(probe, done, owner=self)

    def _set_version(self, name: str, text: str) -> None:
        self.codes_table.setItem(list(CODES).index(name), 1, QTableWidgetItem(text))

    def version_text(self, name: str) -> str:
        item = self.codes_table.item(list(CODES).index(name), 1)
        return item.text() if item is not None else ""

    def _show_code_details(self) -> None:
        rows = self.codes_table.selectionModel().selectedRows()
        if not rows or not self.code_status:
            return
        status = list(self.code_status.values())[rows[0].row()]
        c = status.code
        lines = [f"{c.title}: {c.url}", f"Cite: {c.citation}"]
        if status.missing:
            lines.append(f"To install: {c.install}.")
        where = status.bin_dir or (
            "PATH" if c.name == "qe" else "Quantum ESPRESSO's directory or PATH"
        )
        lines.append(f"Searched in: {where} ({c.config_key})")
        self.code_details.setText("\n".join(lines))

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
        for name, edit in getattr(self, "code_dirs", {}).items():
            cfg = cfg.with_value(CODES[name].config_key, edit.text())
        for name, edit in getattr(self, "code_launchers", {}).items():
            cfg = cfg.with_value(f"codes.{name}.mpirun", edit.text())
        edited = self.clusters_page.profiles()
        for name in set(cfg.clusters) - set(edited):
            cfg = cfg.without_cluster(name)
        for profile in edited.values():
            if cfg.clusters.get(profile.name) != profile:
                cfg = cfg.with_cluster(profile)
        dirs = [self.dirs.item(i).text() for i in range(self.dirs.count())]
        return cfg.with_value("pseudos.dirs", os.pathsep.join(dirs))

    def check_qe(self) -> None:
        try:
            cfg = self.edited_config().effective()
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
