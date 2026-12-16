# SPDX-License-Identifier: GPL-3.0-or-later
"""Volumetric data of a workflow (M2 WP9): one document per workflow, one pp.x step at a time.

- **3D:** the cube's atoms with isosurfaces in :class:`StructureView`: a density at a chosen
  level, a spin density as two surfaces (+ and −, named in the legend), ELF between 0 and 1.
  Large grids are thinned for the 3D preview (:func:`downsample`); the slice uses every point.
- **Slice:** a plane parallel to two cell axes, moved along the third, with a color bar (a
  diverging map centered on 0 for the spin density), its outline drawn in 3D.
- **Work function:** for the potential of a work-function step, the planar and macroscopic
  averages with E_F and the vacuum level as labelled lines, a table and CSV export.

Cubes are read in the background (:func:`load_volume`); the document only draws.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path

from ase import Atoms
from PySide6.QtCore import Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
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

from pwgui.core.qe.post_out import VolumeData
from pwgui.core.workflow.volumetric import (
    IsoSettings,
    VolumeStep,
    WorkFunctionProfile,
    downsample,
    iso_settings,
    load_volume,
    load_work_function,
    profile_table,
    slice_plane,
)
from pwgui.gui.plots import Curve, CurvesPlot, SlicePlot
from pwgui.gui.theme import series_color, tokens
from pwgui.gui.viewer3d.structure_view import Isosurface, StructureView
from pwgui.gui.workers import run_in_background

#: slider positions for the isosurface level
LEVEL_STEPS = 1000
#: signed surfaces: the ends of the slice's diverging map (CET-D1), named in the legend
POSITIVE = ("#C0392B", "red")
NEGATIVE = ("#2B6CD9", "blue")
AXES = ("a", "b", "c")
QUANTITY_SYMBOL = {
    "density": "ρ",
    "spin_density": "m",
    "elf": "ELF",
    "potential": "V",
    "unknown": "",
}


def level_text(value: float, unit: str) -> str:
    return f"{value:.4g} {unit}".strip()


def isosurfaces_for(volume: VolumeData, level: float, settings: IsoSettings) -> list[Isosurface]:
    """One surface, or + and − for a signed quantity; labels name the sign and the value."""
    if settings.signed:
        return [
            Isosurface(level, POSITIVE[0], f"+{level_text(level, volume.unit)}"),
            Isosurface(-level, NEGATIVE[0], f"−{level_text(level, volume.unit)}"),
        ]
    color = "#E8C547" if tokens().dark else series_color(0)  # visible on both backgrounds
    return [Isosurface(level, color, level_text(level, volume.unit))]


class VolumeDocument(QWidget):
    """The pp.x steps of one workflow. Call :meth:`dispose` before discarding it (3D view)."""

    #: one line for the status bar
    status_message = Signal(str)

    def __init__(
        self,
        name: str,
        workdir: Path,
        steps: list[VolumeStep],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        assert steps
        self.name = name
        self.workdir = Path(workdir)
        self.steps = steps
        self.volume: VolumeData | None = None  # the full grid of the step shown
        self.preview: VolumeData | None = None  # what the 3D view contours
        self.settings: IsoSettings | None = None
        self.profile: WorkFunctionProfile | None = None
        self._loading: str | None = None

        # -------------------------------------------------------------- header
        self.title = QLabel(name, self)
        self.title.setProperty("role", "heading")
        self.quantity = QComboBox(self)
        for step in steps:
            self.quantity.addItem(f"{step.title} (step {step.name})", step.name)
        self.quantity.setAccessibleName("Volumetric data shown")
        self.info = QLabel(self)
        self.info.setProperty("role", "muted")
        self.info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.open_button = QPushButton("Open Folder", self)
        self.open_button.setToolTip(f"Open {self.workdir}")
        top = QHBoxLayout()
        top.addWidget(self.title)
        top.addWidget(self.quantity)
        top.addWidget(self.info, 1)
        top.addWidget(self.open_button)

        # -------------------------------------------------------------- 3D and isosurfaces
        self.show_surface = QCheckBox("Isosurface", self)
        self.show_surface.setChecked(True)
        self.level_slider = QSlider(Qt.Orientation.Horizontal, self)
        self.level_slider.setRange(0, LEVEL_STEPS)
        self.level_slider.setAccessibleName("Isosurface level")
        self.level = QDoubleSpinBox(self)
        self.level.setDecimals(5)
        self.level.setAccessibleName("Isosurface level value")
        self.legend = QLabel(self)
        self.legend.setWordWrap(True)
        iso_row = QHBoxLayout()
        iso_row.addWidget(self.show_surface)
        iso_row.addWidget(self.level_slider, 1)
        iso_row.addWidget(self.level)
        self.view = StructureView(Atoms(), self)
        self.view.setAccessibleName("Isosurfaces")
        left = QWidget(self)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addLayout(iso_row)
        left_layout.addWidget(self.legend)
        left_layout.addWidget(self.view, 1)

        # -------------------------------------------------------------- slice
        self.axis = QComboBox(self)
        for i, name_ in enumerate(AXES):
            self.axis.addItem(f"Plane ⟂ {name_} (spans {', '.join(AXES[:i] + AXES[i + 1 :])})", i)
        self.axis.setCurrentIndex(2)
        self.axis.setAccessibleName("Slice orientation")
        self.position = QSlider(Qt.Orientation.Horizontal, self)
        self.position.setAccessibleName("Slice position")
        self.position_text = QLabel(self)
        self.show_plane = QCheckBox("Outline in 3D", self)
        self.show_plane.setChecked(True)
        slice_row = QHBoxLayout()
        slice_row.addWidget(self.axis)
        slice_row.addWidget(self.position, 1)
        slice_row.addWidget(self.position_text)
        slice_row.addWidget(self.show_plane)
        self.slice_plot = SlicePlot("Slice", self)
        right = QWidget(self)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.addLayout(slice_row)
        right_layout.addWidget(self.slice_plot, 1)
        volume_tab = QSplitter(Qt.Orientation.Horizontal, self)
        volume_tab.addWidget(left)
        volume_tab.addWidget(right)
        volume_tab.setStretchFactor(0, 3)
        volume_tab.setStretchFactor(1, 2)

        # -------------------------------------------------------------- work function
        self.wf_summary = QLabel(self)
        self.wf_summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        # the vacuum plateaus are at the top: the legend goes below them
        self.wf_plot = CurvesPlot(
            "Work function", "z (Å)", "Potential (eV)", self, legend_corner="bottom"
        )
        self.wf_table = QTableWidget(self)
        self.wf_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.wf_table.verticalHeader().setVisible(False)
        self.wf_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        self.wf_table.setAccessibleName("Averaged potential")
        self.wf_table.horizontalHeader().setStretchLastSection(True)
        self.wf_table.setMaximumWidth(420)
        self.wf_export = QPushButton("Export CSV…", self)
        wf_bottom = QHBoxLayout()
        wf_bottom.addWidget(self.wf_summary, 1)
        wf_bottom.addWidget(self.wf_export)
        wf_split = QSplitter(Qt.Orientation.Horizontal, self)
        wf_split.addWidget(self.wf_plot)
        wf_split.addWidget(self.wf_table)
        wf_split.setStretchFactor(0, 3)
        wf_split.setStretchFactor(1, 1)
        wf_tab = QWidget(self)
        wf_layout = QVBoxLayout(wf_tab)
        wf_layout.setContentsMargins(0, 0, 0, 0)
        wf_layout.addLayout(wf_bottom)
        wf_layout.addWidget(wf_split, 1)

        self.tabs = QTabWidget(self)
        self.tabs.addTab(volume_tab, "3D and Slice")
        self.wf_index = self.tabs.addTab(wf_tab, "Work Function")
        self.tabs.setTabEnabled(self.wf_index, False)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.addLayout(top)
        layout.addWidget(self.tabs, 1)

        # contouring a large grid takes a moment: redraw once the slider rests
        self._surface_timer = QTimer(self)
        self._surface_timer.setSingleShot(True)
        self._surface_timer.setInterval(150)
        self._surface_timer.timeout.connect(self._draw_3d)
        self.quantity.currentIndexChanged.connect(lambda _i: self.load(self.current_step()))
        self.level_slider.valueChanged.connect(self._on_slider)
        self.level.valueChanged.connect(self._on_level)
        self.show_surface.toggled.connect(lambda _c: self._draw_3d())
        self.axis.currentIndexChanged.connect(lambda _i: self._on_axis())
        self.position.valueChanged.connect(lambda _v: self._draw_slice())
        self.show_plane.toggled.connect(lambda _c: self._draw_3d())
        self.wf_export.clicked.connect(self.export_profile)
        self.open_button.clicked.connect(self.open_folder)
        self._set_enabled(False)
        self.load(steps[0])

    # ------------------------------------------------------------------ loading
    def current_step(self) -> VolumeStep:
        name = self.quantity.currentData()
        return next(s for s in self.steps if s.name == name)

    def show_step(self, name: str) -> None:
        """Show the step ``name`` (and its work function, if it has one)."""
        index = self.quantity.findData(name)
        if index >= 0 and index != self.quantity.currentIndex():
            self.quantity.setCurrentIndex(index)
        elif index >= 0:
            self._focus_work_function()

    def load(self, step: VolumeStep) -> None:
        self._loading = step.name
        self.info.setText(f"Reading {step.cube.name}…")
        self._set_enabled(False)
        workdir = self.workdir

        def read() -> tuple[VolumeData, WorkFunctionProfile | None, str]:
            volume = load_volume(step)
            profile, note = None, ""
            if step.work_function:
                try:
                    profile = load_work_function(workdir, step.name)
                except Exception as exc:  # the volume still shows
                    note = str(exc)
            return volume, profile, note

        run_in_background(
            read,
            lambda result: self._loaded(step, *result),
            lambda exc: self._failed(step, exc),
            self,
        )

    def _failed(self, step: VolumeStep, exc: BaseException) -> None:
        if self._loading == step.name:
            self.info.setText(f"Error: cannot read {step.cube}: {exc}")

    def _loaded(
        self,
        step: VolumeStep,
        volume: VolumeData,
        profile: WorkFunctionProfile | None,
        note: str,
    ) -> None:
        if self._loading != step.name:
            return  # another step was chosen meanwhile
        self._loading = None
        self.set_volume(volume, profile, note)

    def set_volume(
        self, volume: VolumeData, profile: WorkFunctionProfile | None = None, note: str = ""
    ) -> None:
        """Show a volume (what the background read gives; tests call it directly)."""
        self.volume = volume
        self.preview = downsample(volume)
        self.settings = iso_settings(volume)
        self.profile = profile
        n1, n2, n3 = volume.shape
        parts = [f"grid {n1}×{n2}×{n3}"]
        if self.preview is not volume:
            m1, m2, m3 = self.preview.shape
            parts.append(f"3D preview {m1}×{m2}×{m3}")
        if volume.quantity == "density":
            parts.append(f"{volume.integral():.3f} electrons in the cell")
        elif volume.quantity == "spin_density":
            parts.append(f"{volume.integral():.3f} μB in the cell")
        if note:
            parts.append(f"Note: work function not available ({note})")
        self.info.setText("  ·  ".join(parts))
        atoms = Atoms(
            numbers=volume.numbers, positions=volume.positions, cell=volume.cell, pbc=True
        )
        self.view.set_atoms(atoms, reset_camera=True)
        s = self.settings
        self.level.blockSignals(True)
        self.level.setRange(s.low, s.high)
        self.level.setSingleStep((s.high - s.low) / 100 or 0.01)
        self.level.setSuffix(f" {volume.unit}" if volume.unit else "")
        self.level.setValue(s.default)
        self.level.blockSignals(False)
        self._sync_slider()
        self.show_surface.setText("Isosurfaces ±" if s.signed else "Isosurface")
        self._on_axis(draw_3d=False)
        self._draw_3d()
        self._show_profile()
        self._set_enabled(True)
        self._focus_work_function()

    def _set_enabled(self, enabled: bool) -> None:
        for w in (self.level_slider, self.level, self.show_surface, self.axis, self.position):
            w.setEnabled(enabled)

    # ------------------------------------------------------------------ isosurfaces
    def level_value(self) -> float:
        return float(self.level.value())

    def _sync_slider(self) -> None:
        s = self.settings
        if s is None:
            return
        span = s.high - s.low or 1.0
        self.level_slider.blockSignals(True)
        self.level_slider.setValue(round((self.level_value() - s.low) / span * LEVEL_STEPS))
        self.level_slider.blockSignals(False)

    def _on_slider(self, value: int) -> None:
        s = self.settings
        if s is None:
            return
        self.level.blockSignals(True)
        self.level.setValue(s.low + (s.high - s.low) * value / LEVEL_STEPS)
        self.level.blockSignals(False)
        self._update_legend()
        self._surface_timer.start()

    def _on_level(self, _value: float) -> None:
        self._sync_slider()
        self._update_legend()
        self._surface_timer.start()

    def isosurfaces(self) -> list[Isosurface]:
        if self.preview is None or self.settings is None or not self.show_surface.isChecked():
            return []
        return isosurfaces_for(self.preview, self.level_value(), self.settings)

    def _update_legend(self) -> None:
        """Which surface is which, for the ± pair (one surface: the level box says it)."""
        surfaces = self.isosurfaces()
        if len(surfaces) != 2:
            self.legend.setText("")
            self.legend.setVisible(False)
            return
        plus, minus = surfaces
        self.legend.setText(
            f"Isosurfaces: {plus.label} ({POSITIVE[1]})  and  {minus.label} ({NEGATIVE[1]})"
        )
        self.legend.setVisible(True)

    def _draw_3d(self) -> None:
        if self.preview is None:
            return
        self._update_legend()
        plane = None
        if self.show_plane.isChecked() and self.volume is not None:
            plane = (
                self.slice_axis(),
                self.position.value() / self.volume.shape[self.slice_axis()],
            )
        self.view.set_volume(self.preview, self.isosurfaces(), plane)

    # ------------------------------------------------------------------ slice
    def slice_axis(self) -> int:
        return int(self.axis.currentData())

    def _on_axis(self, draw_3d: bool = True) -> None:
        if self.volume is None:
            return
        n = self.volume.shape[self.slice_axis()]
        self.position.blockSignals(True)
        self.position.setRange(0, n - 1)
        if self.position.value() >= n:
            self.position.setValue(0)
        self.position.blockSignals(False)
        self._draw_slice(draw_3d)

    def _draw_slice(self, draw_3d: bool = True) -> None:
        volume = self.volume
        if volume is None:
            return
        cut = slice_plane(volume, self.slice_axis(), self.position.value())
        n = volume.shape[cut.axis]
        self.position_text.setText(
            f"{AXES[cut.axis]} = {cut.fraction:.3f} ({cut.index + 1} of {n})"
        )
        symbol = QUANTITY_SYMBOL.get(volume.quantity, "")
        label = f"{symbol} ({volume.unit})" if volume.unit else symbol
        self.slice_plot.set_title(f"Slice at {AXES[cut.axis]} = {cut.fraction:.3f}")
        self.slice_plot.set_slice(
            cut.values, cut.u.tolist(), cut.v.tolist(), label, volume.quantity == "spin_density"
        )
        if draw_3d and self.show_plane.isChecked():
            self._draw_3d()

    # ------------------------------------------------------------------ work function
    def _show_profile(self) -> None:
        profile = self.profile
        self.tabs.setTabEnabled(self.wf_index, profile is not None)
        if profile is None:
            self.wf_plot.set_curves([])
            return
        e_f, vacuum = profile.fermi_ev, profile.vacuum_level_ev
        self.wf_plot.set_curves(
            [
                Curve("Planar average", profile.z, profile.planar, color=0, width=1.2),
                Curve("Macroscopic average", profile.z, profile.macroscopic, color=1, width=2.0),
            ]
        )
        self.wf_plot.set_line("fermi", e_f, label=f"E_F {e_f:.3f} eV")
        axis = AXES[profile.axis]
        if profile.sides:
            self._show_sides(profile)
        else:
            self.wf_plot.set_line("vacuum", vacuum, label=f"vacuum level {vacuum:.3f} eV")
            self.wf_plot.set_line("vacuum bottom", None)
            self.wf_plot.set_region("dipole", [])
            self.wf_plot.set_title(f"Work function Φ = {profile.work_function_ev:.3f} eV")
            lo, hi = profile.vacuum_region
            self.wf_summary.setText(
                f"Φ = {profile.work_function_ev:.3f} eV  ·  vacuum level {vacuum:.3f} eV "
                f"(averaged over {lo:.1f}–{hi:.1f} Å along {axis})  ·  E_F {e_f:.3f} eV"
            )
        header, rows = profile_table(profile)
        self.wf_table.setColumnCount(len(header))
        self.wf_table.setRowCount(len(rows))
        self.wf_table.setHorizontalHeaderLabels(header)
        for r, row in enumerate(rows):
            for c, value in enumerate(row):
                item = QTableWidgetItem(f"{value:.4f}")
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.wf_table.setItem(r, c, item)

    def _show_sides(self, profile: WorkFunctionProfile) -> None:
        """A dipole-corrected slab: one vacuum level per surface, and the sawtooth's drop
        shaded (split in two where it passes the cell boundary)."""
        sides = {side.name: side for side in profile.sides}
        top, bottom = sides["top"], sides["bottom"]
        for name, side in (("vacuum", top), ("vacuum bottom", bottom)):
            level = side.vacuum_level_ev
            self.wf_plot.set_line(name, level, label=f"{side.name} {level:.3f} eV")
        # the top surface's vacuum is to the right of the slab, the bottom's to the left
        self.wf_plot.set_line_label_position("vacuum", 0.96)
        self.wf_plot.set_line_label_position("vacuum bottom", 0.04)
        length = float(profile.z[1] - profile.z[0]) * len(profile.z)
        spans: list[tuple[float, float]] = []
        if profile.drop_region is not None:
            lo, hi = profile.drop_region
            spans = [(lo, min(hi, length))] + ([(0.0, hi - length)] if hi > length else [])
        self.wf_plot.set_region("dipole", spans, "Dipole correction: the sawtooth's drop")
        self.wf_plot.set_title(
            f"Work function Φ = {top.work_function_ev:.3f} eV (top), "
            f"{bottom.work_function_ev:.3f} eV (bottom)"
        )
        self.wf_summary.setText(
            f"Φ = {top.work_function_ev:.3f} eV (top) and {bottom.work_function_ev:.3f} eV "
            f"(bottom)  ·  vacuum levels {top.vacuum_level_ev:.3f} and "
            f"{bottom.vacuum_level_ev:.3f} eV, each averaged next to the dipole correction's "
            f"drop (shaded) along {AXES[profile.axis]}  ·  E_F {profile.fermi_ev:.3f} eV"
        )

    def _focus_work_function(self) -> None:
        if self.profile is not None and self.current_step().work_function:
            self.tabs.setCurrentIndex(self.wf_index)

    def profile_csv(self) -> str:
        assert self.profile is not None
        header, rows = profile_table(self.profile)
        out = io.StringIO()
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(header)
        writer.writerows([[f"{v:.6f}" for v in row] for row in rows])
        return out.getvalue()

    def ask_csv_path(self) -> str:
        """Where to save (tests patch this)."""
        default = self.workdir / f"{self.name or 'workflow'}-work-function.csv".replace(" ", "_")
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Work Function CSV", str(default), "CSV files (*.csv)"
        )
        return path

    def export_profile(self) -> None:
        if self.profile is None:
            return
        path = self.ask_csv_path()
        if not path:
            return
        text, target = self.profile_csv(), Path(path)
        run_in_background(
            lambda: target.write_text(text),
            lambda _r: self.status_message.emit(f"Wrote {target}"),
            lambda exc: self.status_message.emit(f"Error: cannot write {target}: {exc}"),
            self,
        )

    # ------------------------------------------------------------------ misc
    def open_folder(self) -> None:
        if self.workdir.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.workdir)))

    def restyle(self) -> None:
        self.wf_plot.restyle()
        self.slice_plot.restyle()
        self._draw_3d()  # surface colors follow the theme

    def dispose(self) -> None:
        self._surface_timer.stop()
        self.view.dispose()


__all__ = ["VolumeDocument", "isosurfaces_for", "level_text"]
