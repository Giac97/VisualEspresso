# SPDX-License-Identifier: GPL-3.0-or-later
"""A transition-state search (M6 WP5): the energy along the path, the images in 3D and how the
path converged, as core ``load_neb`` read them. Tests read ``profile_plot``, ``error_plot``,
``table`` and ``view``."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QHideEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSlider,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from pwgui.core.workflow.neb_data import NebData, neb_csv, path_length
from pwgui.gui.plots import Curve, CurvesPlot
from pwgui.gui.viewer3d.structure_view import StructureView
from pwgui.gui.workers import run_in_background

IMAGE_MS = 350
COLUMNS = ["Image", "Path", "E − E₁ (eV)", "Error (eV/Å)", ""]


def neb_summary(data: NebData) -> str:
    band = data.band
    if band is None:
        return "No path yet."
    if band.saddle is None:
        parts = ["No barrier: an end of the path is its highest point"]
    else:
        parts = [
            f"Barrier {band.forward_ev:.3f} eV forward, {band.backward_ev:.3f} eV backward",
            f"saddle: image {band.saddle + 1}",
        ]
    parts += [
        f"reaction energy {band.reaction_ev:+.3f} eV",
        f"path length {path_length(band):.2f} Å",
        f"{'converged' if data.converged else 'not converged'} after {band.steps} steps",
    ]
    return "  ·  ".join(parts)


class NebDocument(QWidget):
    """The path of one workflow. Call :meth:`dispose` before discarding it."""

    #: an image is wanted as a new document (a Structure)
    structure_requested = Signal(object)

    def __init__(self, data: NebData, workdir: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.data = data
        self.workdir = Path(workdir)
        self.view: StructureView | None = None
        title = QLabel(data.name, self)
        title.setProperty("role", "heading")
        self.summary = QLabel(neb_summary(data), self)
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.notes = QLabel("\n".join(f"Warning: {n}" for n in data.notes), self)
        self.notes.setWordWrap(True)
        self.notes.setProperty("role", "issue-warning")
        self.notes.setVisible(bool(data.notes))
        self.profile_plot = CurvesPlot(
            "Energy along the path: images (circles), interpolation (line)",
            "Reaction coordinate",
            "E − E₁ (eV)",
            self,
            legend=False,
        )
        self.error_plot = CurvesPlot(
            "Largest force across the path", "Path step", "Error (eV/Å)", self, legend=False
        )
        for plot in (self.profile_plot, self.error_plot):
            plot.set_title(plot.title)
            plot.setMinimumHeight(220)
        self.plots = QTabWidget(self)
        self.plots.addTab(self.profile_plot, "Energy Profile")
        self.plots.addTab(self.error_plot, "Convergence")
        self.table = QTableWidget(0, len(COLUMNS), self)
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)

        self.slider = QSlider(Qt.Orientation.Horizontal, self)
        self.slider.setAccessibleName("Image")
        self.slider.setPageStep(1)
        self.image_label = QLabel("", self)
        self.play_button = QPushButton("Play", self)
        self.play_button.setCheckable(True)
        self.open_button = QPushButton("Open Image as Structure", self)
        self.export_button = QPushButton("Export CSV…", self)
        for button in (self.play_button, self.open_button, self.export_button):
            button.setAutoDefault(False)
            button.setEnabled(data.band is not None)
        self.status = QLabel("", self)
        self.status.setProperty("role", "muted")
        self.status.setWordWrap(True)

        left = QSplitter(Qt.Orientation.Vertical, self)
        left.addWidget(self.plots)
        left.addWidget(self.table)
        left.setSizes([550, 450])
        right = QWidget(self)
        self._right = QVBoxLayout(right)
        self._right.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        row.addWidget(self.play_button)
        row.addWidget(self.slider, 1)
        row.addWidget(self.image_label)
        self._right.addLayout(row)
        actions = QHBoxLayout()
        actions.addWidget(self.open_button)
        actions.addWidget(self.export_button)
        actions.addWidget(self.status, 1)
        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        column = QVBoxLayout(self)
        column.addWidget(title)
        column.addWidget(self.summary)
        column.addWidget(self.notes)
        column.addWidget(splitter, 1)
        column.addLayout(actions)

        self._timer = QTimer(self)
        self._timer.setInterval(IMAGE_MS)
        self._timer.timeout.connect(self.advance)
        self._step = 1
        self._fill()
        self.slider.valueChanged.connect(self._show_image)
        self.table.itemSelectionChanged.connect(self._on_row)
        self.play_button.toggled.connect(self._on_play)
        self.open_button.clicked.connect(self._open_image)
        self.export_button.clicked.connect(self._export)
        if data.band is not None:
            start = data.band.saddle or 0
            self.slider.setValue(start)
            self._show_image(start)

    # ------------------------------------------------------------------ data
    def _fill(self) -> None:
        data, band = self.data, self.data.band
        errors = [(i.index, i.error_ev_ang) for i in data.iterations if i.error_ev_ang is not None]
        if errors:
            xs, ys = zip(*errors, strict=True)
            self.error_plot.set_curves([Curve("Error", xs, ys)])
            self.error_plot.set_line("threshold", data.options.fmax_ev_ang, label="threshold")
        if band is None:
            return
        if band.profile is not None:
            curve = Curve("Interpolation", band.profile[:, 0], band.profile[:, 1])
            self.profile_plot.set_curves([curve])
        points = [
            (float(x), float(e)) for x, e in zip(band.coordinate, band.relative_ev, strict=True)
        ]
        self.profile_plot.set_points("Images", points)
        n = len(points)
        self.slider.setRange(0, n - 1)
        self.table.setRowCount(n)
        for i, (x, energy) in enumerate(points):
            role = "saddle" if i == band.saddle else {0: "initial", n - 1: "final"}.get(i, "")
            cells = (str(i + 1), f"{x:.3f}", f"{energy:.4f}", f"{band.errors_ev_ang[i]:.3f}", role)
            for column, text in enumerate(cells):
                self.table.setItem(i, column, QTableWidgetItem(text))

    @property
    def image(self) -> int:
        """The image shown (0-based)."""
        return self.slider.value()

    def _show_image(self, index: int) -> None:
        band = self.data.band
        if band is None:
            return
        atoms = self.data.image(index).to_ase()
        if self.view is None:
            self.view = StructureView(atoms, self)
            self._right.addWidget(self.view, 1)
        else:
            self.view.set_atoms(atoms, reset_camera=False)
        self.image_label.setText(f"Image {index + 1} of {len(band.coordinate)}")
        self.profile_plot.set_line("image", float(band.coordinate[index]), angle=90)
        if self.table.currentRow() != index:
            self.table.selectRow(index)

    def _on_row(self) -> None:
        if self.table.currentRow() >= 0:
            self.slider.setValue(self.table.currentRow())

    # ------------------------------------------------------------------ actions
    def advance(self) -> None:
        """The next image, back and forth between the ends."""
        if not 0 <= self.image + self._step <= self.slider.maximum():
            self._step = -self._step
        self.slider.setValue(self.image + self._step)

    def _on_play(self, on: bool) -> None:
        self.play_button.setText("Stop" if on else "Play")
        if on:
            self._timer.start()
        else:
            self._timer.stop()

    def hideEvent(self, event: QHideEvent) -> None:
        self.play_button.setChecked(False)  # another tab is shown: nothing to draw
        super().hideEvent(event)

    def _open_image(self) -> None:
        if self.data.band is not None:
            structure = self.data.image(self.image)
            label = f"{self.data.name} (image {self.image + 1})"
            self.structure_requested.emit(structure.replace(op="NEB image", label=label))

    def ask_csv_path(self) -> str:
        """Where to save (tests patch this)."""
        path, _ = QFileDialog.getSaveFileName(
            self, "Export CSV", str(self.workdir / "path.csv"), "CSV files (*.csv)"
        )
        return path

    def _export(self) -> None:
        if self.data.band is None or not (path := self.ask_csv_path()):
            return
        target, text = Path(path), neb_csv(self.data.band)
        run_in_background(
            lambda: target.write_text(text, encoding="utf-8"),
            lambda _: self.status.setText(f"Wrote {target}"),
            lambda exc: self.status.setText(f"Error: cannot write {target}: {exc}"),
            self,
        )

    def restyle(self) -> None:
        self.profile_plot.restyle()
        self.error_plot.restyle()
        if self.view is not None:
            self.view.redraw()

    def dispose(self) -> None:
        self._timer.stop()
        if self.view is not None:
            self.view.dispose()


__all__ = ["NebDocument", "neb_summary"]
