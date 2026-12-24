# SPDX-License-Identifier: GPL-3.0-or-later
"""One exciton of a finished BSE run (M6 WP14): the pairs of bands and k-points it is made of, on
the band structure and in a table, and the electron around a hole at a chosen place, in 3D. A view
of ``core.workflow.exciton``, which runs ypp in the background. Tests read ``band_plot``,
``table`` and ``view``."""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path

import numpy as np
from ase import Atoms
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pwgui.config import Config
from pwgui.core.qe.exciton import HOLE_DISTANCE_ANG, Wavefunction, hole_position
from pwgui.core.qe.post_out import VolumeData
from pwgui.core.workflow.electronic_data import with_breaks
from pwgui.core.workflow.exciton import (
    ExcitonRun,
    ExcitonWeights,
    exciton_wavefunction,
    exciton_weights,
    path_points,
    wavefunction_notes,
    weights_csv,
)
from pwgui.core.workflow.gw_data import SPINS, k_text
from pwgui.core.workflow.volumetric import downsample, volume_structure
from pwgui.gui.plots import Curve, CurvesPlot
from pwgui.gui.theme import series_color, tokens
from pwgui.gui.viewer3d.structure_view import Isosurface, StructureView
from pwgui.gui.workers import run_in_background

#: pairs listed in the table
MAX_ROWS = 50
#: diameter of the marker of a state with the exciton's whole electron or hole (pixels)
FULL_SIZE = 40.0
#: states with a smaller share are not marked
MIN_SHARE = 0.005
#: isosurface at first, in percent of the largest value
DEFAULT_LEVEL = 20


class ExcitonDocument(QWidget):
    """The excitons of one BSE run, one at a time. Call :meth:`dispose` before discarding it."""

    def __init__(
        self,
        run: ExcitonRun,
        state: int,
        config: Callable[[], Config],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.run = run
        self.workdir = run.workdir
        self.config = config
        self.weights: ExcitonWeights | None = None
        self.wave: Wavefunction | None = None
        self.preview: VolumeData | None = None
        self._on_path = path_points(run)
        self._weights_stop = threading.Event()  # of the newest request; earlier ones are set
        self._wave_stop = threading.Event()

        title = QLabel(run.name, self)
        title.setProperty("role", "heading")
        self.state = QSpinBox(self)
        self.state.setRange(1, run.count)
        self.state.setValue(state)
        self.state.setKeyboardTracking(False)
        self.state.setAccessibleName("Exciton, by energy")
        self.summary = QLabel("", self)
        self.summary.setWordWrap(True)
        top = QHBoxLayout()
        top.addWidget(title)
        top.addWidget(QLabel("Exciton", self))
        top.addWidget(self.state)
        top.addWidget(self.summary, 1)

        # ---------------------------------------------------------- bands and pairs
        self.band_plot = CurvesPlot("Bands", "", "Energy (eV)", self)
        self.band_plot.setVisible(run.bands is not None)
        self.off_path = QLabel("", self)
        self.off_path.setProperty("role", "muted")
        self.off_path.setWordWrap(True)
        self.polarized = run.qp.down is not None
        columns = ["Hole band", "Electron band", "k-point", "Share"]
        columns += ["Spin"] if self.polarized else []
        self.table = QTableWidget(0, len(columns), self)
        self.table.setHorizontalHeaderLabels(columns)
        self.table.setAccessibleName("Electron-hole pairs")
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.export_button = QPushButton("Export CSV…", self)
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self._export)
        self.export_note = QLabel("", self)
        self.export_note.setProperty("role", "muted")
        export_row = QHBoxLayout()
        export_row.addWidget(self.export_button)
        export_row.addWidget(self.export_note, 1)
        pairs = QWidget(self)
        pairs_layout = QVBoxLayout(pairs)
        pairs_layout.setContentsMargins(0, 0, 0, 0)
        pairs_layout.addWidget(self.band_plot, 2)
        pairs_layout.addWidget(self.off_path)
        pairs_layout.addWidget(self.table, 1)
        pairs_layout.addLayout(export_row)

        # ---------------------------------------------------------- wavefunction
        self.atom = QComboBox(self)
        for i, kind in enumerate(run.structure.kinds):
            self.atom.addItem(f"{kind} (atom {i + 1})", i)
        self.atom.setAccessibleName("Atom next to the hole")
        self.distance = QDoubleSpinBox(self)
        self.distance.setRange(0.0, 5.0)
        self.distance.setSingleStep(0.1)
        self.distance.setValue(HOLE_DISTANCE_ANG)
        self.distance.setSuffix(" Å")
        self.distance.setToolTip(
            "From the atom towards its nearest neighbour. On an atom itself p states vanish."
        )
        self.distance.setAccessibleName("Distance of the hole from the atom")
        self.compute_button = QPushButton("Show Electron", self)
        self.compute_button.clicked.connect(self.compute_wavefunction)
        hole_row = QHBoxLayout()
        hole_row.addWidget(QLabel("Hole near", self))
        hole_row.addWidget(self.atom)
        hole_row.addWidget(QLabel("at", self))
        hole_row.addWidget(self.distance)
        hole_row.addWidget(self.compute_button)
        hole_row.addStretch(1)
        self.level = QSlider(Qt.Orientation.Horizontal, self)
        self.level.setRange(1, 99)
        self.level.setValue(DEFAULT_LEVEL)
        self.level.setEnabled(False)
        self.level.setAccessibleName("Isosurface level, percent of the maximum")
        self.level_text = QLabel("", self)
        level_row = QHBoxLayout()
        level_row.addWidget(QLabel("Isosurface", self))
        level_row.addWidget(self.level, 1)
        level_row.addWidget(self.level_text)
        self.wave_text = QLabel(
            "Choose where the hole is held, then show where the electron is around it.", self
        )
        self.wave_text.setProperty("role", "muted")
        self.wave_text.setWordWrap(True)
        self.view = StructureView(run.structure.to_ase(), self)
        self.view.setAccessibleName("Electron around the hole")
        wave = QWidget(self)
        wave_layout = QVBoxLayout(wave)
        wave_layout.setContentsMargins(0, 0, 0, 0)
        wave_layout.addLayout(hole_row)
        wave_layout.addLayout(level_row)
        wave_layout.addWidget(self.view, 1)
        wave_layout.addWidget(self.wave_text)

        body = QSplitter(Qt.Orientation.Horizontal, self)
        body.addWidget(pairs)
        body.addWidget(wave)
        body.setStretchFactor(0, 1)
        body.setStretchFactor(1, 1)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(body, 1)

        self._surface_timer = QTimer(self)  # contouring takes a moment: once the slider rests
        self._surface_timer.setSingleShot(True)
        self._surface_timer.setInterval(150)
        self._surface_timer.timeout.connect(self._draw_surface)
        self.level.valueChanged.connect(self._on_level)
        self.state.valueChanged.connect(lambda _v: self._on_state())
        self._draw_bands()
        self._on_level()
        self._load_weights()

    # ------------------------------------------------------------------ pairs
    def _on_state(self) -> None:
        had_wave = self.wave is not None or not self.compute_button.isEnabled()
        self._load_weights()
        if had_wave:  # the picture must not stay the previous exciton's
            self.compute_wavefunction()

    def _load_weights(self) -> None:
        self._weights_stop.set()
        stop = self._weights_stop = threading.Event()
        state, cfg = self.state.value(), self.config()
        self.weights = None
        self.export_button.setEnabled(False)
        self.export_note.setText("")
        self.off_path.setText("")
        self.table.setRowCount(0)
        self.band_plot.set_points("Exciton", [])
        self.summary.setText(f"{self.run.energy(state):.3f} eV  ·  reading its pairs…")

        def shown(weights: ExcitonWeights) -> None:
            if not stop.is_set():
                self._show_weights(weights)

        def failed(exc: BaseException) -> None:
            if not stop.is_set():
                self.summary.setText(f"Error: {exc}")

        run_in_background(lambda: exciton_weights(self.run, state, cfg, stop), shown, failed, self)

    def _show_weights(self, weights: ExcitonWeights) -> None:
        self.weights = weights
        self.export_button.setEnabled(True)
        text = f"{weights.energy_ev:.3f} eV"
        if len(weights.states) > 1:
            text += (
                f"  ·  averaged with its degenerate states {weights.states[0]} to "
                f"{weights.states[-1]}"
            )
        self.summary.setText(text)
        p = weights.pairs
        rows = list(zip(p.valence, p.conduction, p.kpoint, p.share, strict=True))[:MAX_ROWS]
        self.table.setRowCount(len(rows))
        for r, (v, c, k, share) in enumerate(rows):
            point = k_text(np.round(self.run.qp.kpoints[k], 6))
            for col, cell in enumerate((str(v), str(c), point, f"{100 * share:.1f} %")):
                self.table.setItem(r, col, QTableWidgetItem(cell))
            if self.polarized and p.spin is not None:
                self.table.setItem(r, 4, QTableWidgetItem(SPINS[p.spin[r]]))
        self._mark_bands(weights)

    def _draw_bands(self) -> None:
        bands = self.run.bands
        if bands is None:
            return
        curves = []
        for s, part in enumerate(bands.channels()):
            name = f"G₀W₀, spin {SPINS[s]}" if self.polarized else "G₀W₀"
            for b in range(part.qp_ev.shape[1]):
                x, y = with_breaks(bands.distances, part.qp_ev[:, b])
                label = name if b == 0 else f"{name} {b + 1}"
                curves.append(Curve(label, x, y, color=s, legend=b == 0))
        every = np.concatenate([part.qp_ev.ravel() for part in bands.channels()])
        self.band_plot.set_curves(curves)
        self.band_plot.set_x_ticks(bands.ticks)
        self.band_plot.set_ranges(
            x=(float(bands.distances[0]), float(bands.distances[-1])),
            y=(
                max(float(np.min(every)) - 0.5, bands.qp_gap.vbm_ev - 8.0),
                min(float(np.max(every)) + 0.5, bands.qp_gap.cbm_ev + 8.0),
            ),
        )

    def _mark_bands(self, weights: ExcitonWeights) -> None:
        """A marker on every state of the path, its area the share of the electron or the hole."""
        bands = self.run.bands
        if bands is None:
            return
        columns = {int(b): i for i, b in enumerate(self.run.qp.bands)}
        points, sizes = [], []
        states = [(s, part, c) for s, part in enumerate(bands.channels()) for c in (False, True)]
        for s, part, conduction in states:
            for (k, band), share in weights.pairs.by_band(conduction, s).items():
                if share < MIN_SHARE or band not in columns:
                    continue
                for i in self._on_path[k]:
                    points.append((float(bands.distances[i]), float(part.qp_ev[i, columns[band]])))
                    sizes.append(FULL_SIZE * share**0.5)
        self.band_plot.set_points("Exciton", points, sizes=sizes)
        missing = sum(s for k, s in weights.pairs.by_kpoint().items() if not self._on_path[k])
        text = "The area of a marker is the share of the electron or the hole in that state."
        if missing > MIN_SHARE:
            text += f" {100 * missing:.0f} % is at k-points that are not on this path."
        self.off_path.setText(text)

    # ------------------------------------------------------------------ wavefunction
    def compute_wavefunction(self) -> None:
        self._wave_stop.set()
        stop = self._wave_stop = threading.Event()
        state, cfg = self.state.value(), self.config()
        hole = hole_position(
            self.run.structure, int(self.atom.currentData()), self.distance.value()
        )
        self.compute_button.setEnabled(False)
        self._say(f"Computing exciton {state} (ypp)…")

        def shown(wave: Wavefunction) -> None:
            if not stop.is_set():
                self.compute_button.setEnabled(True)
                self._show_wavefunction(wave)

        def failed(exc: BaseException) -> None:
            if not stop.is_set():
                self.compute_button.setEnabled(True)
                self._clear_wavefunction()
                self._say(f"Error: {exc}", "issue-error")

        run_in_background(
            lambda: exciton_wavefunction(self.run, state, hole, cfg, stop), shown, failed, self
        )

    def _say(self, text: str, role: str = "muted") -> None:
        self.wave_text.setText(text)
        self.wave_text.setProperty("role", role)
        self.wave_text.style().unpolish(self.wave_text)
        self.wave_text.style().polish(self.wave_text)

    def _clear_wavefunction(self) -> None:
        self.wave = self.preview = None
        self.level.setEnabled(False)
        self.view.set_volume(None)
        self.view.set_centres(None)

    def _show_wavefunction(self, wave: Wavefunction) -> None:
        first = self.wave is None
        self.wave = wave
        self.preview = downsample(wave.volume)
        atoms: Atoms = volume_structure(wave.volume).to_ase()
        self.view.set_volume(None)
        self.view.set_atoms(atoms, reset_camera=first)
        self.view.set_centres(np.array([wave.hole]))
        self.level.setEnabled(True)
        self._draw_surface()
        cells = "×".join(str(n) for n in wave.cells)
        notes = wavefunction_notes(self.run, wave)
        text = (
            f"The electron of exciton {self.state.value()} in {cells} cells, for a hole held at "
            f"the small sphere: {wave.distance_ang:.1f} Å from it on average."
        )
        self._say("\n".join([text, *(f"Warning: {n}" for n in notes)]),
                  "issue-warning" if notes else "muted")  # fmt: skip

    def _on_level(self, _value: int = 0) -> None:
        self.level_text.setText(f"{self.level.value()} % of the maximum")
        self._surface_timer.start()

    def _draw_surface(self) -> None:
        if self.preview is None:
            return
        value = self.level.value() / 100
        color = "#E8C547" if tokens().dark else series_color(0)  # as the volume documents
        surface = Isosurface(value, color, f"{self.level.value()} % of the maximum")
        self.view.set_volume(self.preview, [surface])

    # ------------------------------------------------------------------ rest
    def ask_csv_path(self, name: str) -> str:
        """Where to save (tests patch this)."""
        path, _ = QFileDialog.getSaveFileName(
            self, "Export CSV", str(self.workdir / name), "CSV files (*.csv)"
        )
        return path

    def _export(self) -> None:
        if self.weights is None:
            return
        path = self.ask_csv_path(f"exciton-{self.weights.state}.csv")
        if not path:
            return
        target, text = Path(path), weights_csv(self.run, self.weights)
        run_in_background(
            lambda: target.write_text(text, encoding="utf-8"),
            lambda _: self.export_note.setText(f"Wrote {target}"),
            lambda exc: self.export_note.setText(f"Error: cannot write {target}: {exc}"),
            self,
        )

    def restyle(self) -> None:
        self.band_plot.restyle()
        self._draw_surface()
        self.view.redraw(reset_camera=False)

    def dispose(self) -> None:
        """Stop ypp and release the 3D view."""
        self._weights_stop.set()
        self._wave_stop.set()
        self._surface_timer.stop()
        self.view.dispose()


__all__ = ["ExcitonDocument"]
