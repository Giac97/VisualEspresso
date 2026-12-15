# SPDX-License-Identifier: GPL-3.0-or-later
"""Band structure and DOS/PDOS of a workflow (M2 WP8): one document per workflow.

Shows what :func:`~pwgui.core.workflow.electronic_data.load_electronic` read (the document does
no file I/O but CSV export, in the background):

- the band structure along the path: labels at the vertices, path breaks left open, spin down
  dashed, the band edges marked and the gap in the legend and the header;
- the total DOS with projections by element, site or orbital (each can be hidden), spin down
  mirrored below the axis; beside the bands with a shared energy axis, or on its own;
- energies relative to E_F, or to the valence band maximum of a system with a gap;
- every plotted value in the Data tables and as CSV.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from pwgui.core.qe.electronic import AnalysisError
from pwgui.core.workflow.electronic_data import (
    DosCurve,
    ElectronicData,
    Grouping,
    Reference,
    band_lines,
    bands_csv,
    bands_table,
    dos_csv,
    dos_curves,
    dos_table,
    energy_reference,
)
from pwgui.gui.plots import Curve, CurvesPlot
from pwgui.gui.theme import series_color, text_color
from pwgui.gui.workers import run_in_background

GROUPING_TEXT: dict[Grouping, str] = {
    "total": "Total only",
    "element": "By element",
    "site": "By site",
    "orbital": "By orbital",
}
REFERENCE_TEXT: dict[Reference, str] = {
    "fermi": "Fermi energy",
    "vbm": "Valence band maximum",
}
#: default energy window around the reference (eV)
DEFAULT_WINDOW = (-12.0, 6.0)


def summary_text(data: ElectronicData) -> str:
    """The header line: the gap (or metal), E_F, and what is missing."""
    parts: list[str] = []
    edges = data.edges
    if edges is not None:
        if edges.metal:
            parts.append("Metal: bands cross the Fermi energy")
        else:
            nature = "direct" if edges.direct else "indirect"
            parts.append(f"Band gap {edges.gap_ev:.3f} eV ({nature}, along the path)")
            if not edges.direct and edges.direct_gap_ev is not None:
                parts.append(f"smallest direct gap {edges.direct_gap_ev:.3f} eV")
    if data.fermi_ev is not None:
        parts.append(f"E_F = {data.fermi_ev:.4f} eV")
    return "  ·  ".join(parts)


def _swatch(color: str) -> QIcon:
    """A short line in ``color``: the curve list's legend."""
    pixmap = QPixmap(22, 12)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QPen(QColor(color), 2.5))
    painter.drawLine(2, 6, 20, 6)
    painter.end()
    return QIcon(pixmap)


class ElectronicDocument(QWidget):
    """Bands and DOS of one workflow (either may be missing)."""

    #: one line for the status bar (CSV written, or why not)
    status_message = Signal(str)

    def __init__(self, data: ElectronicData, workdir: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.data = data
        self.workdir = Path(workdir)
        self._dos: list[DosCurve] = []
        self._reference_ev = 0.0

        # -------------------------------------------------------------- header
        self.title = QLabel(data.name, self)
        self.title.setProperty("role", "heading")
        self.summary = QLabel(summary_text(data), self)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.notes = QLabel("\n".join(f"Note: {n}" for n in data.notes), self)
        self.notes.setProperty("role", "issue-warning")
        self.notes.setWordWrap(True)
        self.notes.setVisible(bool(data.notes))

        self.reference = QComboBox(self)
        for key, text in REFERENCE_TEXT.items():
            self.reference.addItem(text, key)
        self.reference.setAccessibleName("Energy zero")
        self.reference.setToolTip("Energies are shown relative to this level")
        if not data.gapped:
            vbm = self.reference.model().item(1)  # type: ignore[attr-defined]
            vbm.setEnabled(False)
            vbm.setToolTip("Needs a band gap")
        else:
            self.reference.setCurrentIndex(1)
        self.e_min = self._energy_box(DEFAULT_WINDOW[0], "Lowest energy shown")
        self.e_max = self._energy_box(DEFAULT_WINDOW[1], "Highest energy shown")
        self.grouping = QComboBox(self)
        for group, text in GROUPING_TEXT.items():
            self.grouping.addItem(text, group)
        self.grouping.setAccessibleName("DOS projections")
        self.grouping.setEnabled(data.pdos is not None)
        if data.pdos is not None:
            self.grouping.setCurrentIndex(1)
        else:
            self.grouping.setToolTip("Projections need the PDOS step (projwfc.x)")
        self.beside = QCheckBox("DOS beside the bands", self)
        self.beside.setChecked(True)
        self._can_be_beside = data.bands is not None and self._has_dos
        self.beside.setVisible(self._can_be_beside)
        self.export_bands = QPushButton("Export Bands CSV…", self)
        self.export_bands.setEnabled(data.bands is not None)
        self.export_dos = QPushButton("Export DOS CSV…", self)
        self.export_dos.setEnabled(self._has_dos)
        self.open_button = QPushButton("Open Folder", self)
        self.open_button.setToolTip(f"Open {self.workdir}")

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Zero:", self))
        controls.addWidget(self.reference)
        controls.addSpacing(12)
        controls.addWidget(QLabel("Window (eV):", self))
        controls.addWidget(self.e_min)
        controls.addWidget(QLabel("to", self))
        controls.addWidget(self.e_max)
        controls.addSpacing(12)
        controls.addWidget(QLabel("DOS:", self))
        controls.addWidget(self.grouping)
        controls.addWidget(self.beside)
        controls.addStretch(1)
        controls.addWidget(self.export_bands)
        controls.addWidget(self.export_dos)
        controls.addWidget(self.open_button)

        # -------------------------------------------------------------- plots
        self.bands_plot = CurvesPlot("Band structure", "Wave vector", "E − E_F (eV)", self)
        # the curve list is the DOS legend (a legend in the plot would cover the curves)
        self.dos_plot = CurvesPlot(
            "Density of states", "E − E_F (eV)", "DOS (states/eV)", self, legend=False
        )
        self.curve_list = QListWidget(self)
        self.curve_list.setAccessibleName("DOS curves shown")
        self.curve_list.setToolTip(
            "The DOS curves, by color. Untick one to hide it. Spin down is dashed and "
            "mirrored below the axis."
        )
        self.curve_list.setMaximumWidth(150)
        self.plots = QSplitter(Qt.Orientation.Horizontal, self)
        self.plots.addWidget(self.bands_plot)
        self.plots.addWidget(self.dos_plot)
        self.plots.addWidget(self.curve_list)
        self.plots.setStretchFactor(0, 3)
        self.plots.setStretchFactor(1, 2)
        self.plots.setStretchFactor(2, 0)
        self.bands_plot.setVisible(data.bands is not None)
        self.dos_plot.setVisible(self._has_dos)
        self.curve_list.setVisible(self._has_dos)

        # -------------------------------------------------------------- data tables
        self.bands_table = self._table("Band energies")
        self.dos_table = self._table("DOS values")
        self.tables = QTabWidget(self)
        self.tables.addTab(self.bands_table, "Bands")
        self.tables.addTab(self.dos_table, "DOS")
        self.tables.setTabEnabled(0, data.bands is not None)
        self.tables.setTabEnabled(1, self._has_dos)
        self.tabs = QTabWidget(self)
        self.tabs.addTab(self.plots, "Plots")
        self.tabs.addTab(self.tables, "Data")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.addWidget(self.title)
        layout.addWidget(self.summary)
        layout.addWidget(self.notes)
        layout.addLayout(controls)
        layout.addWidget(self.tabs, 1)

        self._tables_stale = True
        for combo in (self.reference, self.grouping):
            combo.currentIndexChanged.connect(self.refresh)
        for box in (self.e_min, self.e_max):
            box.valueChanged.connect(self._apply_window)
        self.beside.toggled.connect(self.refresh)
        self.curve_list.itemChanged.connect(self._on_curve_toggled)
        self.tabs.currentChanged.connect(self._fill_tables)
        self.tables.currentChanged.connect(self._fill_tables)
        self.export_bands.clicked.connect(lambda: self.export_csv("bands"))
        self.export_dos.clicked.connect(lambda: self.export_csv("dos"))
        self.open_button.clicked.connect(self.open_folder)
        self.refresh()

    @property
    def _has_dos(self) -> bool:
        return self.data.dos is not None or self.data.pdos is not None

    def _energy_box(self, value: float, name: str) -> QDoubleSpinBox:
        box = QDoubleSpinBox(self)
        box.setRange(-100.0, 100.0)
        box.setDecimals(1)
        box.setSingleStep(1.0)
        box.setValue(value)
        box.setAccessibleName(name)
        return box

    def _table(self, name: str) -> QTableWidget:
        table = QTableWidget(self)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.verticalHeader().setVisible(False)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        table.setAccessibleName(name)
        return table

    # ------------------------------------------------------------------ state
    def reference_mode(self) -> Reference:
        mode: Reference = self.reference.currentData()
        return mode

    def grouping_mode(self) -> Grouping:
        mode: Grouping = self.grouping.currentData()
        return mode

    def side_by_side(self) -> bool:
        return self._can_be_beside and self.beside.isChecked()

    def energy_window(self) -> tuple[float, float]:
        lo, hi = self.e_min.value(), self.e_max.value()
        return (lo, hi) if hi > lo else (hi, lo + 1.0)

    def hidden_curves(self) -> set[str]:
        return {
            self.curve_list.item(i).text()
            for i in range(self.curve_list.count())
            if self.curve_list.item(i).checkState() != Qt.CheckState.Checked
        }

    # ------------------------------------------------------------------ drawing
    def refresh(self) -> None:
        try:
            self._reference_ev = energy_reference(self.data, self.reference_mode())
        except AnalysisError:
            self._reference_ev = 0.0  # no Fermi energy: absolute energies
        zero, energy = self._zero_and_energy()
        self.bands_plot.getPlotItem().setLabel("left", energy)
        self._dos = (
            dos_curves(self.data, self.grouping_mode(), self._reference_ev) if self._has_dos else []
        )
        self._sync_curve_list()
        if self.data.bands is not None:
            self._draw_bands(zero)
        if self._dos:
            self._draw_dos(zero, energy)
        self._apply_window()
        self._tables_stale = True
        self._fill_tables()

    def _draw_bands(self, zero: str) -> None:
        bands = self.data.bands
        assert bands is not None
        lines = band_lines(bands, self._reference_ev)
        spin = bands.nspin == 2
        curves = [
            Curve(
                ("Spin down" if line.spin else "Spin up") if spin else "Bands",
                line.x,
                line.y,
                color=line.spin,
                dashed=line.spin == 1,
                legend=line.band == 0 and spin,
            )
            for line in lines
        ]
        self.bands_plot.set_curves(curves)
        self.bands_plot.set_x_ticks(bands.ticks)
        self.bands_plot.set_line("zero", 0.0 if zero else None, label=zero)
        edges = self.data.edges
        points: list[tuple[float, float]] = []
        if edges is not None and not edges.metal:
            for k, e in ((edges.vbm_k, edges.vbm_ev), (edges.cbm_k, edges.cbm_ev)):
                if k is not None and e is not None:
                    points.append((float(bands.distances[k]), e - self._reference_ev))
        title = "Band structure"
        if edges is not None and not edges.metal:
            nature = "direct" if edges.direct else "indirect"
            title += f": {nature} gap {edges.gap_ev:.3f} eV"
        self.bands_plot.set_title(title)
        self.bands_plot.set_points("edges", points, ["VBM", "CBM"])
        x0, x1 = float(np.min(bands.distances)), float(np.max(bands.distances))
        pad = 0.005 * (x1 - x0)  # vertex labels at the ends stay visible
        self.bands_plot.set_ranges(x=(x0 - pad, x1 + pad))

    def _draw_dos(self, zero: str, energy: str) -> None:
        hidden = self.hidden_curves()
        beside = self.side_by_side()
        curves: list[Curve] = []
        for i, c in enumerate(self._dos):
            if c.label in hidden:
                continue
            color = None if c.total else i - 1
            for s in range(c.values.shape[0]):
                values = c.values[s] if s == 0 else -c.values[s]  # spin down mirrored
                name = c.label + (" (down)" if s == 1 else "")
                xs, ys = (values, c.energies_ev) if beside else (c.energies_ev, values)
                curves.append(Curve(name, xs, ys, color=color, dashed=s == 1, legend=s == 0))
        self.dos_plot.set_curves(curves)
        item = self.dos_plot.getPlotItem()
        if beside:  # the bands' energy axis serves both
            item.setLabel("bottom", "DOS (states/eV)")
            item.hideAxis("left")
            item.setYLink(self.bands_plot.getPlotItem())
            self.dos_plot.set_line("zero", 0.0 if zero else None, angle=0, label=zero)
        else:
            item.setLabel("bottom", energy)
            item.showAxis("left")
            item.setLabel("left", "DOS (states/eV)")
            item.setYLink(None)
            self.dos_plot.set_line("zero", 0.0 if zero else None, angle=90, label=zero)

    def _apply_window(self) -> None:
        lo, hi = self.energy_window()
        if self.data.bands is not None:
            self.bands_plot.set_ranges(y=(lo, hi))
        if not self._dos:
            return
        # the DOS axis spans what the window shows (spin down below zero)
        top, bottom = 0.0, 0.0
        hidden = self.hidden_curves()
        for c in self._dos:
            if c.label in hidden:
                continue
            inside = (c.energies_ev >= lo) & (c.energies_ev <= hi)
            if inside.any():
                top = max(top, float(np.max(c.values[0][inside])))
                if c.values.shape[0] == 2:
                    bottom = min(bottom, -float(np.max(c.values[1][inside])))
        span = (bottom * 1.05, top * 1.05 or 1.0)
        if self.side_by_side():
            self.dos_plot.set_ranges(x=span, y=(lo, hi))
        else:
            self.dos_plot.set_ranges(x=(lo, hi), y=span)

    def _sync_curve_list(self) -> None:
        """One checkable entry per DOS curve; an entry keeps its tick across refreshes."""
        hidden = self.hidden_curves()
        self.curve_list.blockSignals(True)
        self.curve_list.clear()
        for i, c in enumerate(self._dos):
            entry = QListWidgetItem(c.label, self.curve_list)
            entry.setIcon(_swatch(text_color() if c.total else series_color(i - 1)))
            entry.setFlags(entry.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            entry.setCheckState(
                Qt.CheckState.Unchecked if c.label in hidden else Qt.CheckState.Checked
            )
        self.curve_list.blockSignals(False)

    def _on_curve_toggled(self, _item: QListWidgetItem) -> None:
        if self._dos:
            self._draw_dos(*self._zero_and_energy())
            self._apply_window()

    def _zero_and_energy(self) -> tuple[str, str]:
        """The zero's name ("" for absolute energies, without a Fermi energy) and the energy
        axis label."""
        if self.data.fermi_ev is None:
            return "", "E (eV)"
        zero = "E_F" if self.reference_mode() == "fermi" else "VBM"
        return zero, f"E − {zero} (eV)"

    # ------------------------------------------------------------------ data tables
    def _fill_tables(self, *_args: object) -> None:
        """Filled when shown (the DOS table can have thousands of rows)."""
        if not self._tables_stale or self.tabs.currentWidget() is not self.tables:
            return
        self._tables_stale = False
        if self.data.bands is not None:
            header, rows = bands_table(self.data.bands, self._reference_ev)
            self._fill(self.bands_table, header, rows)
        if self._dos:
            header, rows = dos_table(self._dos)
            self._fill(self.dos_table, header, rows)

    @staticmethod
    def _fill(table: QTableWidget, header: list[str], rows: list[list[float | str]]) -> None:
        table.setUpdatesEnabled(False)
        table.clear()
        table.setColumnCount(len(header))
        table.setRowCount(len(rows))
        table.setHorizontalHeaderLabels(header)
        for r, row in enumerate(rows):
            for c, value in enumerate(row):
                text = f"{value:.4f}" if isinstance(value, float) else str(value)
                item = QTableWidgetItem(text)
                if isinstance(value, float):
                    item.setTextAlignment(
                        Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                    )
                table.setItem(r, c, item)
        table.setUpdatesEnabled(True)

    # ------------------------------------------------------------------ actions
    def csv_text(self, what: str) -> str:
        if what == "bands":
            assert self.data.bands is not None
            return bands_csv(self.data.bands, self._reference_ev)
        return dos_csv(self._dos)

    def ask_csv_path(self, what: str) -> str:
        """Where to save (tests patch this)."""
        name = f"{self.data.name or 'workflow'}-{what}.csv".replace(" ", "_")
        title = "Export DOS CSV" if what == "dos" else "Export Bands CSV"
        path, _ = QFileDialog.getSaveFileName(
            self, title, str(self.workdir / name), "CSV files (*.csv)"
        )
        return path

    def export_csv(self, what: str, done: Callable[[Path], None] | None = None) -> None:
        path = self.ask_csv_path(what)
        if not path:
            return
        text = self.csv_text(what)
        target = Path(path)

        def written(_: object) -> None:
            self.status_message.emit(f"Wrote {target}")
            if done is not None:
                done(target)

        def failed(exc: BaseException) -> None:
            self.status_message.emit(f"Error: cannot write {target}: {exc}")

        run_in_background(lambda: target.write_text(text), written, failed, self)

    def open_folder(self) -> None:
        if self.workdir.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.workdir)))

    def restyle(self) -> None:
        self.bands_plot.restyle()
        self.dos_plot.restyle()
        self._sync_curve_list()  # swatches in the new theme's colors


__all__ = ["ElectronicDocument", "summary_text"]
