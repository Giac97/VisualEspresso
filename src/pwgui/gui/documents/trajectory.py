# SPDX-License-Identifier: GPL-3.0-or-later
"""A molecular-dynamics run (M7 WP3): traces, g(r), mean square displacement and the moving
structure. A view of :mod:`pwgui.core.md`.

Tests read ``temperature_plot``, ``energy_plot``, ``rdf_plot``, ``msd_plot``, ``table``, ``notes``
and ``view.atoms``, and call :meth:`TrajectoryDocument.advance`. The document owns a 3D view:
dispose it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ase import Atoms
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QHideEvent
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
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from pwgui.core import md
from pwgui.gui.plots import Curve, CurvesPlot
from pwgui.gui.viewer3d.structure_view import StructureView
from pwgui.gui.workers import run_in_background

FRAME_MS = 50
#: a whole run plays in about this many pictures
PLAYED_FRAMES = 400


@dataclass(frozen=True)
class _Analysis:
    averages: md.Averages
    distributions: list[md.PairDistribution]
    displacements: list[md.Displacement]
    notes: list[str]


def _analyse(
    trajectory: md.Trajectory, skip: float, rmax: float, window: tuple[float, float] | None
) -> _Analysis:
    kept = trajectory.after(skip)
    return _Analysis(
        md.averages(kept),
        [md.pair_distribution(kept, pair, rmax) for pair in md.pairs(kept)],
        md.displacements(kept, window),
        md.notes(trajectory, skip),
    )


class TrajectoryDocument(QWidget):
    """The analysis of one run. Call :meth:`dispose` before discarding it (3D view)."""

    def __init__(
        self, trajectory: md.Trajectory, workdir: Path, name: str, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.trajectory = trajectory
        self.workdir = workdir
        self.analysis: _Analysis | None = None
        self._request = 0
        t = trajectory

        title = QLabel(f"Trajectory: {name}")
        title.setProperty("role", "heading")
        self.summary = QLabel(
            f"{len(t)} steps of {t.step_ps * 1000:.2f} fs, {t.duration:.3f} ps, "
            f"{len(t.elements)} atoms"
        )
        self.summary.setProperty("role", "muted")

        self.skip = QDoubleSpinBox()
        self.skip.setDecimals(3)
        self.skip.setRange(0.0, 0.9 * t.duration)
        self.skip.setSingleStep(max(0.001, round(t.duration / 20, 3)))
        self.skip.setValue(md.DEFAULT_SKIP * t.duration)
        self.skip.setSuffix(" ps")
        self.skip.setToolTip("The start of the run, left out of all averages (equilibration)")
        limit = md.half_width(t.cells, t.pbc)
        self.rmax = QDoubleSpinBox()
        self.rmax.setRange(2.0, 20.0)
        self.rmax.setSingleStep(0.5)
        self.rmax.setValue(max(md.MIN_RMAX, min(limit, 20.0)))
        self.rmax.setSuffix(" Å")
        self.rmax.setToolTip("Largest distance of g(r)")
        self.fit_from, self.fit_to = QDoubleSpinBox(), QDoubleSpinBox()
        for box, what in ((self.fit_from, "First"), (self.fit_to, "Last")):
            box.setDecimals(3)
            box.setRange(0.0, t.duration)
            box.setSingleStep(max(0.001, round(t.duration / 50, 3)))
            box.setSuffix(" ps")
            box.setToolTip(f"{what} time difference of the straight line that gives D")
        for box in (self.skip, self.rmax, self.fit_from, self.fit_to):
            box.setKeyboardTracking(False)
        self._default_window()

        controls = QHBoxLayout()
        for text, widget in (
            ("Skip first", self.skip),
            ("g(r) up to", self.rmax),
            ("Fit D from", self.fit_from),
            ("to", self.fit_to),
        ):
            controls.addWidget(QLabel(text))
            controls.addWidget(widget)
        controls.addStretch(1)

        self.temperature_plot = CurvesPlot("Temperature", "Time (ps)", "T (K)", legend=False)
        self.energy_plot = CurvesPlot("Energy", "Time (ps)", "E − E₀ (meV/atom)")
        self.rdf_plot = CurvesPlot("Pair distribution", "r (Å)", "g(r)")
        self.neighbour_plot = CurvesPlot(
            "Neighbours within r", "r (Å)", "Atoms", legend_corner="bottom"
        )
        self.msd_plot = CurvesPlot(
            "Mean square displacement",
            "Time difference (ps)",
            "MSD (Å²)",
            legend_corner="bottom",
        )
        self.pair = QComboBox()
        self.pair.setAccessibleName("Pair of elements")
        if len(md.pairs(t)) > 1:
            self.pair.addItem("All pairs", None)
        for pair in md.pairs(t):
            self.pair.addItem("–".join(pair), pair)

        def page(*widgets: QWidget) -> QWidget:
            holder = QWidget()
            column = QVBoxLayout(holder)
            for widget in widgets:
                column.addWidget(widget, 0 if isinstance(widget, QComboBox) else 1)
            return holder

        self.table = QTableWidget(0, 3)
        self.table.setAccessibleName("Averages")
        self.table.setHorizontalHeaderLabels(["Quantity", "Value", "Unit"])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.tabs = QTabWidget()
        self.tabs.addTab(page(self.temperature_plot, self.energy_plot), "Traces")
        self.tabs.addTab(page(self.pair, self.rdf_plot, self.neighbour_plot), "g(r)")
        self.tabs.addTab(page(self.msd_plot), "Diffusion")
        self.tabs.addTab(page(self.table), "Averages")

        self.view = StructureView(self.atoms(0), self)
        self.view.setAccessibleName("Structure")
        self.play_button = QPushButton("Play")
        self.play_button.setCheckable(True)
        self.play_button.setAutoDefault(False)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setAccessibleName("Time step")
        self.slider.setRange(0, len(t) - 1)
        self.frame_label = QLabel()
        self.frame_label.setProperty("role", "muted")
        self._timer = QTimer(self)
        self._timer.setInterval(FRAME_MS)
        self._timer.timeout.connect(self.advance)
        player = QHBoxLayout()
        player.addWidget(self.play_button)
        player.addWidget(self.slider, 1)
        player.addWidget(self.frame_label)
        right = QWidget()
        right_column = QVBoxLayout(right)
        right_column.setContentsMargins(0, 0, 0, 0)
        right_column.addWidget(self.view, 1)
        right_column.addLayout(player)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self.tabs)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setChildrenCollapsible(False)

        self.notes = QLabel()
        self.notes.setWordWrap(True)
        self.status = QLabel()
        self.status.setProperty("role", "muted")
        self.csv_button = QPushButton("Export CSV…")
        self.xyz_button = QPushButton("Export XYZ…")
        bottom = QHBoxLayout()
        bottom.addWidget(self.status, 1)
        for button in (self.csv_button, self.xyz_button):
            button.setAutoDefault(False)
            bottom.addWidget(button)
        self.csv_button.setEnabled(False)  # until the analysis is there

        layout = QVBoxLayout(self)
        layout.addWidget(title)
        layout.addWidget(self.summary)
        layout.addLayout(controls)
        layout.addWidget(splitter, 1)
        layout.addWidget(self.notes)
        layout.addLayout(bottom)

        self.skip.valueChanged.connect(self._on_skip)
        for box in (self.rmax, self.fit_from, self.fit_to):
            box.valueChanged.connect(lambda _: self.analyse())
        self.pair.currentIndexChanged.connect(lambda _: self._draw_distributions())
        self.slider.valueChanged.connect(self.show_frame)
        self.play_button.toggled.connect(self._on_play)
        self.csv_button.clicked.connect(self._export_csv)
        self.xyz_button.clicked.connect(self._export_xyz)
        self._draw_traces()
        self.show_frame(0)
        self.analyse()

    # ------------------------------------------------------------------ analysis
    def _default_window(self) -> None:
        window = md.default_window(self.trajectory.duration - self.skip.value())
        for box, value in zip((self.fit_from, self.fit_to), window, strict=True):
            box.blockSignals(True)
            box.setValue(value)
            box.blockSignals(False)

    def _on_skip(self) -> None:
        self._default_window()
        self.temperature_plot.set_line("skip", self.skip.value(), angle=90, label="skipped")
        self.analyse()

    def analyse(self) -> None:
        """Compute with the present settings, in the background; the latest request wins."""
        self._request += 1
        request, trajectory = self._request, self.trajectory
        skip, rmax = self.skip.value(), self.rmax.value()
        window = (self.fit_from.value(), self.fit_to.value())
        self.status.setText("Analysing…")

        def done(found: _Analysis) -> None:
            if request == self._request:
                self._show(found)

        def failed(exc: BaseException) -> None:
            if request == self._request:
                self.status.setText(f"Error: {exc}")

        run_in_background(lambda: _analyse(trajectory, skip, rmax, window), done, failed, self)

    def _show(self, found: _Analysis) -> None:
        self.analysis = found
        self.status.setText("")
        self.csv_button.setEnabled(True)
        self.notes.setText("\n".join(f"Note: {n}" for n in found.notes))
        self.notes.setVisible(bool(found.notes))
        self.temperature_plot.set_line("mean", found.averages.temperature, label="mean")
        self.temperature_plot.set_line_label_position("mean", 0.75)  # beside the target's
        self._draw_distributions()
        self.msd_plot.set_curves(
            [Curve(d.element, d.lags, d.msd, color=i) for i, d in enumerate(found.displacements)]
        )
        self.msd_plot.set_region("fit", [(self.fit_from.value(), self.fit_to.value())], "fit")
        self._fill_table(found)

    def _fill_table(self, found: _Analysis) -> None:
        a = found.averages
        atoms = len(self.trajectory.elements)
        rows = [
            ("Temperature", f"{a.temperature:.1f}", "K"),
            ("Fluctuation of the temperature", f"{a.temperature_std:.1f}", "K"),
            ("Fluctuation expected at constant temperature", f"{a.expected_std:.1f}", "K"),
        ]
        if a.pressure is not None:
            rows.append(("Pressure without the motion of the ions", f"{a.pressure:.2f}", "GPa"))
        rows.append(("Volume per atom", f"{a.volume / atoms:.3f}", "Å³"))
        if a.drift_mev_atom_ps is not None:
            rows.append(
                ("Drift of the conserved energy", f"{a.drift_mev_atom_ps:+.2f}", "meV/atom/ps")
            )
        for p in found.distributions:
            if (peak := p.first_peak) is not None:
                rows.append((f"Highest peak of g(r), {'–'.join(p.pair)}", f"{peak[0]:.2f}", "Å"))
        rows += [
            (f"Diffusion of {d.element}", md.displacement_text(d), "") for d in found.displacements
        ]
        self.table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, text in enumerate(row):
                self.table.setItem(r, c, QTableWidgetItem(text))

    def _draw_traces(self) -> None:
        t = self.trajectory
        atoms = len(t.elements)
        self.temperature_plot.set_curves([Curve("temperature", t.times, t.temperature)])
        if t.settings.target_k and t.settings.thermostat != "initial":
            self.temperature_plot.set_line("target", t.settings.target_k, label="target")
        self.temperature_plot.set_line("skip", self.skip.value(), angle=90, label="skipped")
        self.energy_plot.set_curves(
            [
                Curve("potential", t.times, (t.potential - t.potential[0]) * 1000 / atoms),
                Curve(
                    "potential + kinetic",
                    t.times,
                    (t.conserved - t.conserved[0]) * 1000 / atoms,
                    color=1,
                ),
            ]
        )

    def _draw_distributions(self) -> None:
        if self.analysis is None:
            return
        chosen = self.pair.currentData()
        shown = [
            (i, p)
            for i, p in enumerate(self.analysis.distributions)
            if chosen is None or tuple(chosen) == p.pair
        ]
        self.rdf_plot.set_curves([Curve("–".join(p.pair), p.r, p.g, color=i) for i, p in shown])
        self.rdf_plot.set_line("one", 1.0, label=" ")  # the line needs no name
        self.neighbour_plot.set_curves(
            [Curve("–".join(p.pair), p.r, p.coordination, color=i) for i, p in shown]
        )

    # ------------------------------------------------------------------ player
    def atoms(self, index: int) -> Atoms:
        t = self.trajectory
        atoms = Atoms(t.elements, positions=t.positions[index], cell=t.cells[index], pbc=t.pbc)
        atoms.wrap(eps=1e-3)  # atoms that left the cell come back on its other side
        return atoms

    def show_frame(self, index: int) -> None:
        t = self.trajectory
        self.view.set_atoms(self.atoms(index))
        time = float(t.times[index])
        self.frame_label.setText(f"{time:.3f} ps · {t.temperature[index]:.0f} K")
        self.temperature_plot.set_line("frame", time, angle=90, label=" ")

    def advance(self) -> None:
        """The next picture; the run starts again at its end."""
        step = max(1, len(self.trajectory) // PLAYED_FRAMES)
        following = self.slider.value() + step
        self.slider.setValue(following if following < len(self.trajectory) else 0)

    def _on_play(self, on: bool) -> None:
        self.play_button.setText("Stop" if on else "Play")
        if on:
            self._timer.start()
        else:
            self._timer.stop()

    def hideEvent(self, event: QHideEvent) -> None:
        self.play_button.setChecked(False)  # another tab is shown
        super().hideEvent(event)

    # ------------------------------------------------------------------ files
    def ask_folder(self) -> str:
        """Where the CSV files go (tests patch this)."""
        return QFileDialog.getExistingDirectory(self, "Export CSV files to", str(self.workdir))

    def ask_xyz_path(self) -> str:
        path, _ = QFileDialog.getSaveFileName(
            self, "Export XYZ", str(self.workdir / "trajectory.xyz"), "Extended XYZ (*.xyz)"
        )
        return path

    def _export_csv(self) -> None:
        if self.analysis is None or not (folder := self.ask_folder()):
            return
        t, found, target = self.trajectory, self.analysis, Path(folder)

        def write() -> None:
            (target / "traces.csv").write_text(md.traces_csv(t), encoding="utf-8")
            (target / "rdf.csv").write_text(
                md.distributions_csv(found.distributions), encoding="utf-8"
            )
            if found.displacements:
                (target / "msd.csv").write_text(
                    md.displacements_csv(found.displacements), encoding="utf-8"
                )

        self._write(write, f"Wrote traces.csv, rdf.csv and msd.csv to {target}")

    def _export_xyz(self) -> None:
        if path := self.ask_xyz_path():
            self._write(lambda: md.write_xyz(self.trajectory, path), f"Wrote {path}")

    def _write(self, action: Callable[[], None], done: str) -> None:
        run_in_background(
            action,
            lambda _: self.status.setText(done),
            lambda exc: self.status.setText(f"Error: {exc}"),
            self,
        )

    # ------------------------------------------------------------------ life
    def restyle(self) -> None:
        for plot in (
            self.temperature_plot,
            self.energy_plot,
            self.rdf_plot,
            self.neighbour_plot,
            self.msd_plot,
        ):
            plot.restyle()
        self.view.redraw(reset_camera=False)

    def dispose(self) -> None:
        self._timer.stop()
        self.view.dispose()


__all__ = ["TrajectoryDocument"]
