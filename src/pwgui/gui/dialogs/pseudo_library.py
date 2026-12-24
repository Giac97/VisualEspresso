# SPDX-License-Identifier: GPL-3.0-or-later
"""Tools → Pseudopotential Library: browse the indexed UPF files and rescan the directories
(Files), and see which families (SSSP, PseudoDojo) the library covers, downloading the
PseudoDojo metadata on request (Families)."""

from __future__ import annotations

import threading

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from pwgui.core.qe.families import (
    FAMILIES,
    FamilyCoverage,
    FamilySpec,
    family_available,
    fetch_family_metadata,
)
from pwgui.core.qe.family_files import FetchReport, default_family_dir, fetch_family_files
from pwgui.core.qe.pseudos import PseudoInfo, PseudoLibrary, RefreshReport
from pwgui.gui.workers import run_in_background

COLUMNS = (
    "Element",
    "File",
    "Type",
    "Functional",
    "Relativistic",
    "Valence",
    "Cutoffs (Ry)",
    "Family",
)


def _row(info: PseudoInfo) -> list[str]:
    cutoffs = ""
    if info.wfc_cutoff_ry:
        cutoffs = f"{info.wfc_cutoff_ry:.0f}"
        if info.rho_cutoff_ry:
            cutoffs += f" / {info.rho_cutoff_ry:.0f}"
    relativistic: str = info.relativistic or "?"
    if info.has_so:
        relativistic += " (SO)"
    return [
        info.element,
        info.filename,
        info.pseudo_type,
        info.functional or f"? ({info.functional_raw})",
        relativistic,
        f"{info.z_valence:g}",
        cutoffs or "—",
        info.library_hint or "",
    ]


FAMILY_COLUMNS = ("Family", "Functional", "In the library", "Metadata")


class PseudoLibraryDialog(QDialog):
    #: a family's files were installed (FetchReport): the main window adds the directory to
    #: the configuration and calls :meth:`set_library`
    files_installed = Signal(object)
    #: the library was read again (Rescan, or new files)
    library_changed = Signal()

    def __init__(self, library: PseudoLibrary, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.library = library
        self.setWindowTitle("Pseudopotential Library")
        self.resize(1000, 600)
        self.filter = QLineEdit(self)
        self.filter.setPlaceholderText("Filter by element (e.g. Fe) or file name…")
        self.filter.setClearButtonEnabled(True)
        self.filter.setAccessibleName("Filter pseudopotentials")
        self.rescan_button = QPushButton("Rescan", self)
        self.rescan_button.setToolTip(
            "Re-read new or changed files in the pseudopotential directories"
        )
        self.table = QTableWidget(0, len(COLUMNS), self)
        self.table.setHorizontalHeaderLabels(list(COLUMNS))
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSortingEnabled(True)
        self.table.setAccessibleName("Pseudopotentials")
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.status = QLabel(self)
        self.status.setWordWrap(True)
        self.errors = QLabel(self)
        self.errors.setWordWrap(True)
        self.errors.setProperty("role", "issue-warning")
        self.errors.hide()
        dirs = QLabel("Directories: " + (", ".join(str(d) for d in library.dirs) or "none"), self)
        dirs.setProperty("role", "muted")
        dirs.setWordWrap(True)
        dirs.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        top = QHBoxLayout()
        top.addWidget(self.filter, 1)
        top.addWidget(self.rescan_button)
        files = QWidget(self)
        column = QVBoxLayout(files)
        column.addLayout(top)
        column.addWidget(self.table, 1)
        column.addWidget(self.status)
        column.addWidget(self.errors)
        column.addWidget(dirs)
        self.tabs = QTabWidget(self)
        self.tabs.addTab(files, "Files")
        self.tabs.addTab(self._families_page(), "Families")
        layout = QVBoxLayout(self)
        layout.addWidget(self.tabs)

        self.filter.textChanged.connect(self.apply_filter)
        self.rescan_button.clicked.connect(self.rescan)
        self.populate()
        self.tabs.currentChanged.connect(self._on_tab)
        if not len(library):  # nothing to browse: show where files come from
            self.show_families()

    def show_families(self) -> None:
        """The Families tab, with one selected so that its download is one click away."""
        self.tabs.setCurrentIndex(1)
        if self.selected_family() is None:
            self.family_table.selectRow(0)

    # ------------------------------------------------------------------ families
    def _families_page(self) -> QWidget:
        #: coverage by family key, once computed (in the background: it hashes files)
        self.coverages: dict[str, FamilyCoverage] = {}
        self._coverage_stale = False  # the library changed since coverage was computed
        self._coverage_pending = False
        self.family_table = QTableWidget(len(FAMILIES), len(FAMILY_COLUMNS), self)
        self.family_table.setHorizontalHeaderLabels(list(FAMILY_COLUMNS))
        self.family_table.verticalHeader().hide()
        self.family_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.family_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.family_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.family_table.setAccessibleName("Pseudopotential families")
        header = self.family_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.download_button = QPushButton("Download Metadata", self)
        self.download_button.setToolTip(
            "Download the family's file list, md5s and recommended cutoffs (not the "
            "pseudopotential files), checked against the checksum PWGui pins"
        )
        self.download_button.setEnabled(False)
        self.files_button = QPushButton("Download Files…", self)
        self.files_button.setToolTip(
            "Download the family's pseudopotential files from its publisher, check the archive "
            "against the checksum PWGui pins, and add their directory to the library"
        )
        self.files_button.setEnabled(False)
        self.progress = QProgressBar(self)
        self.progress.setAccessibleName("Download progress")
        self.progress.setTextVisible(True)
        self.progress.setMinimumWidth(180)
        self.progress.hide()
        self.cancel_button = QPushButton("Cancel", self)
        self.cancel_button.hide()
        #: (done, total) bytes, written by the download thread and shown by a timer
        self._progress_state = [0, 0]
        self._cancel: threading.Event | None = None
        self._progress_timer = QTimer(self)
        self._progress_timer.setInterval(150)
        self._progress_timer.timeout.connect(self._show_progress)
        self.family_status = QLabel(self)
        self.family_status.setWordWrap(True)
        self.family_details = QLabel(self)
        self.family_details.setWordWrap(True)
        self.family_details.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        note = QLabel(
            "A library file belongs to a family when its md5 matches the family's file. "
            "SSSP metadata ships with PWGui (CC BY 4.0); PseudoDojo metadata is downloaded on "
            "request. Download Files gets a family's pseudopotentials from its publisher "
            "(Materials Cloud, pseudo-dojo.org) into a directory of its own and adds it to the "
            "library; PWGui itself ships no pseudopotential files.",
            self,
        )
        note.setProperty("role", "muted")
        note.setWordWrap(True)
        buttons = QHBoxLayout()
        buttons.addWidget(self.family_status, 1)
        buttons.addWidget(self.progress)
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.download_button)
        buttons.addWidget(self.files_button)
        page = QWidget(self)
        column = QVBoxLayout(page)
        column.addWidget(self.family_table, 1)
        column.addLayout(buttons)
        column.addWidget(self.family_details)
        column.addWidget(note)
        self.family_table.itemSelectionChanged.connect(self._on_family_selected)
        self.download_button.clicked.connect(self.download_selected)
        self.files_button.clicked.connect(self.download_files)
        self.cancel_button.clicked.connect(self.cancel_download)
        self._fill_family_table()
        return page

    def _on_tab(self, index: int) -> None:
        if self.tabs.widget(index) is not None and self.tabs.tabText(index) == "Families":
            self.update_coverage()

    def _fill_family_table(self) -> None:
        for r, spec in enumerate(FAMILIES):
            cov = self.coverages.get(spec.key)
            if not family_available(spec.key):
                present, metadata = "—", "not downloaded"
            elif cov is None:
                present, metadata = "…", "shipped" if not spec.downloaded else "downloaded"
            else:
                present = f"{len(cov.present)} / {len(cov.family.entries)}"
                if cov.modified:
                    present += f" ({len(cov.modified)} modified)"
                metadata = "shipped" if not spec.downloaded else "downloaded"
            for c, text in enumerate((spec.label, spec.functional, present, metadata)):
                item = QTableWidgetItem(text)
                item.setData(Qt.ItemDataRole.UserRole, spec.key)
                item.setToolTip(spec.citation)
                self.family_table.setItem(r, c, item)
        self._on_family_selected()

    def update_coverage(self) -> None:
        """Match the library against every available family, in the background."""
        if self._coverage_pending:
            return
        self._coverage_pending = True
        matching = "Matching the library against the families…"
        self.family_status.setText(matching)

        def done(result: list[FamilyCoverage]) -> None:
            self._coverage_pending = False
            self._coverage_stale = False
            self.coverages = {c.family.spec.key: c for c in result}
            if self.family_status.text() == matching:  # else a download reported meanwhile
                self.family_status.setText(f"{len(self.library)} library files matched by md5.")
            self._fill_family_table()

        def failed(exc: BaseException) -> None:
            self._coverage_pending = False
            self.family_status.setText(f"Error: could not match the families: {exc}")

        run_in_background(self.library.families, done, failed, owner=self)

    def selected_family(self) -> FamilySpec | None:
        rows = self.family_table.selectionModel().selectedRows()
        return FAMILIES[rows[0].row()] if rows else None

    def select_family(self, key: str) -> None:
        index = next(i for i, s in enumerate(FAMILIES) if s.key == key)
        self.family_table.selectRow(index)

    def _on_family_selected(self) -> None:
        spec = self.selected_family()
        busy = self._cancel is not None
        self.download_button.setEnabled(spec is not None and spec.downloaded and not busy)
        self.files_button.setEnabled(spec is not None and bool(spec.archive_url) and not busy)
        if spec is None:
            self.family_details.setText("")
            return
        self.download_button.setText(
            "Download Metadata Again"
            if spec.downloaded and family_available(spec.key)
            else "Download Metadata"
        )
        lines = [f"Cite: {spec.citation}.", f"Metadata: {spec.source}"]
        if spec.archive_url:
            lines.append(
                f"Files: {spec.archive_url} ({spec.archive_size / 1e6:.0f} MB), installed in "
                f"{default_family_dir(spec.key)}"
            )
        cov = self.coverages.get(spec.key)
        if cov is not None and cov.modified:
            names = ", ".join(sorted(i.filename for i in cov.modified.values()))
            lines.append(
                f"Warning: modified copies (the family's name, another md5): {names}. "
                "Calculations using them get a pseudo.family_md5 error with this family."
            )
        self.family_details.setText("\n".join(lines))

    def download_selected(self) -> None:
        spec = self.selected_family()
        if spec is None or not spec.downloaded:
            return
        self.download_button.setEnabled(False)
        self.family_status.setText(f"Downloading the {spec.label} metadata…")

        def done(_family: object) -> None:
            self.family_status.setText(f"Downloaded the {spec.label} metadata.")
            self._fill_family_table()
            self.update_coverage()

        def failed(exc: BaseException) -> None:
            self.family_status.setText(f"Error: {exc}")
            self._on_family_selected()

        run_in_background(lambda: fetch_family_metadata(spec.key), done, failed, owner=self)

    # ------------------------------------------------------------------ family files
    def ask_download_files(self, spec: FamilySpec, directory: object) -> bool:
        """Confirm a download (tests patch this)."""
        answer = QMessageBox.question(
            self,
            "Download Pseudopotentials",
            f"Download the {spec.label} pseudopotentials ({spec.archive_size / 1e6:.0f} MB) "
            f"from\n{spec.archive_url}\ninto {directory}, and add that directory to the "
            "pseudopotential library?\n\nPlease cite: " + spec.citation + ".",
        )
        return answer == QMessageBox.StandardButton.Yes

    def download_files(self) -> None:
        spec = self.selected_family()
        if spec is None or not spec.archive_url or self._cancel is not None:
            return
        directory = default_family_dir(spec.key)
        if not self.ask_download_files(spec, directory):
            return
        cancel = self._cancel = threading.Event()
        state = self._progress_state = [0, spec.archive_size]

        def progress(done: int, total: int) -> None:  # download thread
            state[0], state[1] = done, total

        self.family_status.setText(f"Downloading the {spec.label} pseudopotentials…")
        self.progress.setRange(0, 1000)
        self.progress.setValue(0)
        self.progress.show()
        self.cancel_button.show()
        self._on_family_selected()
        self._progress_timer.start()

        def finish() -> None:
            self._progress_timer.stop()
            self._cancel = None
            self.progress.hide()
            self.cancel_button.hide()
            self._on_family_selected()

        def done(report: FetchReport) -> None:
            finish()
            self.family_status.setText(report.summary() + ".")
            self._fill_family_table()
            self.files_installed.emit(report)

        def failed(exc: BaseException) -> None:
            finish()
            self.family_status.setText(f"Error: {exc}")

        run_in_background(
            lambda: fetch_family_files(spec.key, directory, progress=progress, cancel=cancel),
            done,
            failed,
            owner=self,
        )

    def cancel_download(self) -> None:
        if self._cancel is not None:
            self._cancel.set()
            self.family_status.setText("Cancelling…")

    def _show_progress(self) -> None:
        done, total = self._progress_state
        if total:
            self.progress.setValue(min(1000, done * 1000 // total))
            self.progress.setFormat(f"{done / 1e6:.1f} / {total / 1e6:.0f} MB")

    def set_library(self, library: PseudoLibrary) -> None:
        """Show another library (e.g. with a new directory) and rescan it in the background;
        family coverage follows."""
        self.library = library
        self.coverages = {}
        self._coverage_stale = True
        self._fill_family_table()
        self.rescan()

    def done(self, result: int) -> None:  # closing stops a download
        self.cancel_download()
        super().done(result)

    def closeEvent(self, event: QCloseEvent) -> None:
        self.cancel_download()
        super().closeEvent(event)

    def populate(self, report: RefreshReport | None = None) -> None:
        self.table.setSortingEnabled(False)
        infos = self.library.all()
        self.table.setRowCount(len(infos))
        for r, info in enumerate(infos):
            for c, text in enumerate(_row(info)):
                item = QTableWidgetItem(text)
                item.setToolTip(str(info.path))
                self.table.setItem(r, c, item)
        self.table.setSortingEnabled(True)
        if report is None:  # first fill: element order (Qt's default indicator is descending)
            self.table.sortByColumn(0, Qt.SortOrder.AscendingOrder)
        n_el = len({p.element for p in infos})
        text = f"{len(infos)} files for {n_el} elements."
        if not infos:
            text += " Families downloads tested ones."
        if report is not None:
            text += f" Rescan: {report.summary()}."
        self.status.setText(text)
        if report is not None and report.errors:
            lines = [f"Warning: {path.name}: {msg}" for path, msg in report.errors[:10]]
            if len(report.errors) > 10:
                lines.append(f"… and {len(report.errors) - 10} more")
            self.errors.setText("\n".join(lines))
            self.errors.show()
        else:
            self.errors.hide()
        self.apply_filter()

    def apply_filter(self) -> None:
        needle = self.filter.text().strip().lower()
        for r in range(self.table.rowCount()):
            element = (self.table.item(r, 0) or QTableWidgetItem()).text().lower()
            name = (self.table.item(r, 1) or QTableWidgetItem()).text().lower()
            match = not needle or element == needle or needle in name
            self.table.setRowHidden(r, not match)

    def rescan(self) -> None:
        self.rescan_button.setEnabled(False)
        self.status.setText("Scanning…")

        def done(report: RefreshReport) -> None:
            self.rescan_button.setEnabled(True)
            self.populate(report)
            self.library_changed.emit()
            if self.tabs.currentIndex() == 1 or self._coverage_stale:
                self.update_coverage()  # the files changed: so may the families' coverage

        def failed(exc: BaseException) -> None:
            self.rescan_button.setEnabled(True)
            self.status.setText(f"Error: rescan failed: {exc}")

        run_in_background(self.library.refresh, done, failed, owner=self)

    def visible_files(self) -> list[str]:
        return [
            (self.table.item(r, 1) or QTableWidgetItem()).text()
            for r in range(self.table.rowCount())
            if not self.table.isRowHidden(r)
        ]


__all__ = ["FAMILY_COLUMNS", "PseudoLibraryDialog"]
