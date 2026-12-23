# SPDX-License-Identifier: GPL-3.0-or-later
"""Ball-and-stick structure view on top of VTK (pyvistaqt).

If VTK/OpenGL is unavailable (CI, remote sessions) or ``PWGUI_NO_3D=1`` is set, the view degrades
to a text placeholder so the rest of the application keeps working.

Volumetric data (M2 WP9): :meth:`StructureView.set_volume` adds isosurfaces of a grid (each an
:class:`Isosurface`: level, color, label) and optionally the outline of a slice plane. The
surfaces are contoured on the grid padded periodically, so they close at the cell's faces and
are drawn once per cell. ``isosurfaces`` and ``plane`` are plain data that tests read.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from ase import Atoms
from ase.data import covalent_radii
from ase.data.colors import jmol_colors
from PySide6.QtCore import QEvent, QObject, QPoint, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QMouseEvent, QResizeEvent
from PySide6.QtWidgets import QFileDialog, QLabel, QToolBar, QVBoxLayout, QWidget

from pwgui.core.qe.post_out import VolumeData
from pwgui.core.workflow.volumetric import periodic_grid
from pwgui.gui.theme import tokens

log = logging.getLogger(__name__)

ATOM_SCALE = 0.45  # fraction of the covalent radius drawn as a sphere
BOND_TOLERANCE = 1.15  # bond if d < tol * (r_cov_i + r_cov_j)
BOND_RADIUS = 0.09  # Å
SELECTION_SCALE = 1.35  # highlight radius relative to the drawn atom
CENTRE_RADIUS = 0.18  # Å: Wannier centres and an exciton's hole are small spheres
MEASURE_RADIUS = 1.4 * 0.09  # Å: measurement lines are tubes a little thicker than bonds
VOLUME_ATOM_FACTOR = 0.5  # atoms shrink while isosurfaces are shown, so they don't hide them
CLICK_SLOP = 4  # px: a press and release closer than this is a click, not a rotation


# Default camera: looking down from about 20° elevation, 35° around from +x (z up). Directions
# within ±30° of it are tried, and the first that keeps the atoms apart on screen wins (the
# isometric (1,1,1) view stacks diamond Si's two atoms on top of each other).
PREFERRED_AZIMUTH = 35.0  # degrees
PREFERRED_ELEVATION = 20.0
MAX_SCORED_ATOMS = 200


def default_view(atoms: Atoms) -> tuple[np.ndarray, np.ndarray]:
    """(direction, up): unit vector from the focal point towards the camera, and the view-up
    vector (world z made orthogonal to the direction). Deterministic."""
    candidates = sorted(
        (
            (az, el)
            for az in np.arange(PREFERRED_AZIMUTH - 30, PREFERRED_AZIMUTH + 31, 5.0)
            for el in np.arange(PREFERRED_ELEVATION - 10, PREFERRED_ELEVATION + 21, 5.0)
        ),
        key=lambda c: (c[0] - PREFERRED_AZIMUTH) ** 2 + (c[1] - PREFERRED_ELEVATION) ** 2,
    )

    def direction(az: float, el: float) -> np.ndarray:
        a, e = np.radians(az), np.radians(el)
        return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])

    positions = np.asarray(atoms.positions, dtype=float)[:MAX_SCORED_ATOMS]
    best = direction(*candidates[0])
    if len(positions) > 1:
        radii = ATOM_SCALE * covalent_radii[np.asarray(atoms.numbers)[:MAX_SCORED_ATOMS]]
        pairs = np.triu_indices(len(positions), 1)
        delta = (positions[:, None] - positions[None, :])[pairs]  # (npairs, 3)
        touching = radii[pairs[0]] + radii[pairs[1]]
        # The empty space between the drawn spheres on screen; 0.4 Å is enough to tell two
        # atoms apart (less when the atoms nearly touch in 3D anyway).
        clearance = float((np.linalg.norm(delta, axis=1) - touching).min())
        enough = min(0.4, 0.6 * clearance)
        best_gap = -np.inf
        for az, el in candidates:
            d = direction(az, el)
            flat = np.linalg.norm(delta - np.outer(delta @ d, d), axis=1)
            gap = float((flat - touching).min())
            if gap >= enough:
                best = d
                break
            if gap > best_gap:
                best, best_gap = d, gap
    up = np.array([0.0, 0.0, 1.0]) - best[2] * best
    return best, up / np.linalg.norm(up)


@dataclass(frozen=True)
class Isosurface:
    level: float
    color: str
    label: str  # says what the surface is ("+0.012 μB/Å³"), so color is not the only cue
    opacity: float = 0.55


def three_d_disabled() -> bool:
    return os.environ.get("PWGUI_NO_3D", "") not in ("", "0")


def nearest_atom(point: np.ndarray, atoms: Atoms, slack: float = 0.25) -> int | None:
    """Index of the atom whose drawn sphere contains (or nearly touches) a picked surface
    point, or None (a bond or the cell was hit, or empty space)."""
    if len(atoms) == 0:
        return None
    radii = ATOM_SCALE * covalent_radii[atoms.numbers]
    gaps = np.linalg.norm(atoms.positions - np.asarray(point), axis=1) - radii
    best = int(np.argmin(gaps))
    return best if gaps[best] <= slack else None


class StructureView(QWidget):
    """Shows one structure. ``dispose()`` must be called before the widget is discarded.

    Clicking an atom emits :attr:`atom_clicked` (index, additive: Ctrl/Shift held); clicking
    empty space emits index -1. :meth:`set_selection` highlights atoms."""

    atom_clicked = Signal(int, bool)

    def __init__(self, atoms: Atoms, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.atoms = atoms
        self.show_cell = True
        self.show_bonds = True
        self.selection: list[int] = []
        #: (points (n, 3) Å, text): lines through the measured atoms' images, labelled
        self.measurement: tuple[np.ndarray, str] | None = None
        #: (n, 3) Å: Wannier function centres drawn as small spheres (Wannier90 document)
        self.centres: np.ndarray | None = None
        self._plotter: Any = None
        self._selection_actor: Any = None
        self._measure_actors: list[Any] = []
        self._centre_actors: list[Any] = []
        self._press: QPoint | None = None
        #: keep the camera framed on resizes until the user rotates, pans or zooms (a view
        #: created before the layout settles would otherwise stay framed for a tiny widget)
        self._auto_frame = True
        self._frame_pending = False
        self.volume: VolumeData | None = None
        self.isosurfaces: tuple[Isosurface, ...] = ()
        self.plane: tuple[int, float] | None = None  # (axis, fraction) of a slice outline
        self._grid: Any = None  # the volume as a VTK grid (built once per volume)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.toolbar = QToolBar("View", self)
        self.toolbar.setIconSize(self.toolbar.iconSize() * 0.75)
        layout.addWidget(self.toolbar)

        if not three_d_disabled():
            try:
                from pyvistaqt import QtInteractor

                self._plotter = QtInteractor(self, auto_update=False)
                layout.addWidget(self._plotter.interactor, 1)
                self._plotter.interactor.installEventFilter(self)
            except Exception as exc:  # no OpenGL, missing VTK, ...
                log.warning("3D view unavailable (%s); showing a placeholder.", exc)
                self._plotter = None
        if self._plotter is None:
            self.placeholder = QLabel(self)
            self.placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.placeholder.setProperty("role", "muted")
            layout.addWidget(self.placeholder, 1)

        self._build_toolbar()
        self.redraw(reset_camera=True)

    # ------------------------------------------------------------------ toolbar
    def _build_toolbar(self) -> None:
        def add(text: str, tip: str, slot: Any, checkable: bool = False) -> QAction:
            action = QAction(text, self)
            action.setToolTip(tip)
            action.setCheckable(checkable)
            action.setEnabled(self._plotter is not None)
            action.triggered.connect(slot)
            self.toolbar.addAction(action)
            return action

        add("Reset", "Reset camera (R)", self.reset_camera)
        add("Along a", "Look along the a axis", lambda: self.view_along(0))
        add("Along b", "Look along the b axis", lambda: self.view_along(1))
        add("Along c", "Look along the c axis", lambda: self.view_along(2))
        self.toolbar.addSeparator()
        cell = add("Cell", "Show the unit cell", self._toggle_cell, checkable=True)
        cell.setChecked(self.show_cell)
        bonds = add("Bonds", "Show bonds", self._toggle_bonds, checkable=True)
        bonds.setChecked(self.show_bonds)
        self.toolbar.addSeparator()
        add("Screenshot…", "Save the view as a PNG image", self.save_screenshot)

    def _toggle_cell(self, checked: bool) -> None:
        self.show_cell = checked
        self.redraw()

    def _toggle_bonds(self, checked: bool) -> None:
        self.show_bonds = checked
        self.redraw()

    # ------------------------------------------------------------------ rendering
    def set_atoms(self, atoms: Atoms, reset_camera: bool = False) -> None:
        """Show a new geometry. The camera stays where the user put it (trajectory steps, live
        relax updates and edits must be comparable); ``reset_camera=True`` frames it anew."""
        if len(atoms) != len(self.atoms):
            self.selection = []
        self.atoms = atoms
        self.redraw(reset_camera=reset_camera)

    def set_volume(
        self,
        volume: VolumeData | None,
        isosurfaces: Sequence[Isosurface] = (),
        plane: tuple[int, float] | None = None,
    ) -> None:
        """Draw isosurfaces of ``volume`` (in the structure's cell) and a slice outline; the
        camera stays. ``None`` removes the volume."""
        if volume is not self.volume:
            self._grid = None
        self.volume = volume
        self.isosurfaces = tuple(isosurfaces) if volume is not None else ()
        self.plane = plane if volume is not None else None
        self.redraw()

    # ------------------------------------------------------------------ selection
    def set_selection(self, indices: list[int]) -> None:
        self.selection = [i for i in indices if 0 <= i < len(self.atoms)]
        if self._plotter is None:
            self._update_placeholder()
            return
        self._draw_selection()
        self._plotter.render()

    def _draw_selection(self) -> None:
        import pyvista as pv

        p = self._plotter
        if self._selection_actor is not None:
            p.remove_actor(self._selection_actor, render=False)
            self._selection_actor = None
        if not self.selection:
            return
        meshes = [
            pv.Sphere(
                radius=SELECTION_SCALE * ATOM_SCALE * covalent_radii[self.atoms.numbers[i]],
                center=self.atoms.positions[i],
                theta_resolution=24,
                phi_resolution=24,
            )
            for i in self.selection
        ]
        merged = meshes[0].merge(meshes[1:]) if len(meshes) > 1 else meshes[0]
        self._selection_actor = p.add_mesh(
            merged, color=tokens().accent, opacity=0.35, pickable=False, render=False
        )

    def set_measurement(self, points: np.ndarray | None, text: str = "") -> None:
        """Draw lines through ``points`` (the measured atoms' images, in order) labelled
        ``text``; ``None`` removes them. The camera stays."""
        self.measurement = None if points is None else (np.asarray(points, dtype=float), text)
        if self._plotter is None:
            self._update_placeholder()
            return
        self._draw_measurement()
        self._plotter.render()

    def set_centres(self, points: np.ndarray | None) -> None:
        """Small spheres at ``points`` (Å, Cartesian); ``None`` removes them. The camera stays."""
        self.centres = None if points is None else np.asarray(points, dtype=float)
        if self._plotter is None:
            self._update_placeholder()
            return
        self._draw_centres()
        self._plotter.render()

    def _draw_centres(self) -> None:
        import pyvista as pv

        p = self._plotter
        for actor in self._centre_actors:
            p.remove_actor(actor, render=False)
        self._centre_actors = []
        if self.centres is None or not len(self.centres):
            return
        sphere = pv.Sphere(radius=CENTRE_RADIUS, theta_resolution=20, phi_resolution=20)
        glyphs = pv.PolyData(self.centres).glyph(geom=sphere, scale=False, orient=False)
        self._centre_actors.append(
            p.add_mesh(
                glyphs, color=tokens().accent, smooth_shading=True, pickable=False, render=False
            )
        )

    def _draw_measurement(self) -> None:
        import pyvista as pv

        p = self._plotter
        for actor in self._measure_actors:
            p.remove_actor(actor, render=False)
        self._measure_actors = []
        if self.measurement is None:
            return
        points, text = self.measurement
        color = tokens().accent
        # thicker than a bond, so a measured bond shows instead of hiding the line
        tube = pv.lines_from_points(points).tube(radius=MEASURE_RADIUS, n_sides=16)
        self._measure_actors.append(
            p.add_mesh(tube, color=color, smooth_shading=True, pickable=False, render=False)
        )
        self._measure_actors.append(
            p.add_point_labels(
                points.mean(axis=0).reshape(1, 3),
                [text],
                font_size=14,
                text_color=color,
                shape_color=tokens().viewer_background,
                shape_opacity=0.8,
                margin=4,
                show_points=False,
                always_visible=True,
                pickable=False,
                render=False,
            )
        )

    def camera_touched(self, _event: QEvent | None = None) -> None:
        """The user is moving the camera: resizes no longer re-frame it (Reset does)."""
        self._auto_frame = False

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        if self._auto_frame and self._plotter is not None and not self._frame_pending:
            # Frame on the next event-loop turn: VTK fits the scene to the render window's
            # aspect ratio (the width of a tall view too), and the render window is resized
            # after this widget, so framing now would use the old shape.
            self._frame_pending = True
            QTimer.singleShot(0, self._frame_after_resize)

    def _frame_after_resize(self) -> None:
        self._frame_pending = False
        if self._auto_frame and self._plotter is not None:
            self.reset_camera()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if self._plotter is not None and watched is self._plotter.interactor:
            if event.type() in (QEvent.Type.MouseButtonPress, QEvent.Type.Wheel):
                self.camera_touched(event)
            if (
                event.type() == QEvent.Type.MouseButtonPress
                and isinstance(event, QMouseEvent)
                and event.button() == Qt.MouseButton.LeftButton
            ):
                self._press = event.position().toPoint()
            elif (
                event.type() == QEvent.Type.MouseButtonRelease
                and isinstance(event, QMouseEvent)
                and event.button() == Qt.MouseButton.LeftButton
                and self._press is not None
            ):
                pos = event.position().toPoint()
                moved = (pos - self._press).manhattanLength()
                self._press = None
                if moved <= CLICK_SLOP:
                    additive = bool(
                        event.modifiers()
                        & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier)
                    )
                    self.atom_clicked.emit(self.pick(pos.x(), pos.y()), additive)
        return super().eventFilter(watched, event)

    def pick(self, x: int, y: int) -> int:
        """Atom under widget position (x, y), or -1."""
        if self._plotter is None:
            return -1
        import vtk  # type: ignore[import-untyped]

        widget = self._plotter.interactor
        ratio = widget.devicePixelRatioF()
        picker = vtk.vtkCellPicker()
        picker.SetTolerance(0.0005)
        height = widget.height() * ratio
        if not picker.Pick(x * ratio, height - y * ratio, 0, self._plotter.renderer):
            return -1
        index = nearest_atom(np.array(picker.GetPickPosition()), self.atoms)
        return -1 if index is None else index

    def _update_placeholder(self) -> None:
        selected = f"\n{len(self.selection)} selected" if self.selection else ""
        surfaces = "".join(f"\nIsosurface {s.label}" for s in self.isosurfaces)
        measured = f"\n{self.measurement[1]}" if self.measurement is not None else ""
        wannier = f"\n{len(self.centres)} marked positions" if self.centres is not None else ""
        self.placeholder.setText(
            f"{self.atoms.get_chemical_formula()} · {len(self.atoms)} atoms{selected}{surfaces}"
            f"{measured}{wannier}"
            "\n\n3D view disabled (no OpenGL or PWGUI_NO_3D is set)."
        )

    def redraw(self, reset_camera: bool = False) -> None:
        if self._plotter is None:
            self._update_placeholder()
            return
        import pyvista as pv

        p = self._plotter
        p.clear_actors()  # clear() would also drop the lights and leave the scene flat
        p.set_background(tokens().viewer_background)
        positions = self.atoms.positions
        numbers = self.atoms.numbers
        scale = ATOM_SCALE * (VOLUME_ATOM_FACTOR if self.isosurfaces else 1.0)

        for z in np.unique(numbers):
            mask = numbers == z
            sphere = pv.Sphere(
                radius=scale * covalent_radii[z], theta_resolution=32, phi_resolution=32
            )
            glyphs = pv.PolyData(positions[mask]).glyph(geom=sphere, scale=False, orient=False)
            p.add_mesh(
                glyphs,
                color=jmol_colors[z],
                smooth_shading=True,
                ambient=0.15,
                diffuse=0.85,
                specular=0.35,
                specular_power=30,
            )

        if self.show_bonds and len(self.atoms) > 1:
            self._add_bonds(pv)
        if self.show_cell and self.atoms.cell.rank == 3:
            self._add_cell(pv)
        if self.volume is not None:
            self._add_volume(pv)
        self._selection_actor = None  # cleared with the other actors
        self._draw_selection()
        self._measure_actors = []
        self._draw_measurement()
        self._centre_actors = []
        self._draw_centres()
        if reset_camera:
            self.reset_camera()
        else:
            p.reset_camera_clipping_range()  # moved atoms must not be clipped
        p.render()

    def _add_volume(self, pv: Any) -> None:
        volume = self.volume
        assert volume is not None
        if self._grid is None:
            points, values = periodic_grid(volume)
            grid = pv.StructuredGrid(points[..., 0], points[..., 1], points[..., 2])
            grid.point_data["values"] = values.ravel(order="F")  # VTK: x runs fastest
            self._grid = grid
        for surface in self.isosurfaces:
            mesh = self._grid.contour([surface.level], scalars="values")
            if mesh.n_points == 0:
                continue  # the level is outside the data
            self._plotter.add_mesh(
                mesh,
                color=surface.color,
                opacity=surface.opacity,
                smooth_shading=True,
                pickable=False,
                render=False,
            )
        if self.plane is not None:
            axis, fraction = self.plane
            cell = volume.cell
            a, b = (cell[i] for i in range(3) if i != axis)
            o = volume.origin + fraction * cell[axis]
            corners = np.array([o, o + a, o + a + b, o + b])
            lines = np.array([2, 0, 1, 2, 1, 2, 2, 2, 3, 2, 3, 0])
            self._plotter.add_mesh(
                pv.PolyData(corners, lines=lines),
                color=tokens().accent,
                line_width=2.5,
                pickable=False,
                render=False,
            )

    def _add_bonds(self, pv: Any) -> None:
        from ase.neighborlist import natural_cutoffs, neighbor_list

        cutoffs = natural_cutoffs(self.atoms, mult=BOND_TOLERANCE)
        i, d = neighbor_list("iD", self.atoms, cutoffs)
        if len(i) == 0:
            return
        # Each atom draws half of each of its bonds, in its own color. This handles bonds that
        # cross the periodic boundary without drawing them across the whole cell.
        start = self.atoms.positions[i]
        end = start + 0.5 * d
        for z in np.unique(self.atoms.numbers[i]):
            mask = self.atoms.numbers[i] == z
            n = int(mask.sum())
            points = np.empty((2 * n, 3))
            points[0::2] = start[mask]
            points[1::2] = end[mask]
            lines = np.column_stack([np.full(n, 2), np.arange(0, 2 * n, 2), np.arange(1, 2 * n, 2)])
            mesh = pv.PolyData(points, lines=lines.ravel())
            self._plotter.add_mesh(
                mesh.tube(radius=BOND_RADIUS, n_sides=16), color=jmol_colors[z], smooth_shading=True
            )

    def _add_cell(self, pv: Any) -> None:
        a, b, c = self.atoms.cell[:]
        o = np.zeros(3)
        corners = [o, a, b, c, a + b, a + c, b + c, a + b + c]
        edges = [
            (0, 1),
            (0, 2),
            (0, 3),
            (1, 4),
            (1, 5),
            (2, 4),
            (2, 6),
            (3, 5),
            (3, 6),
            (4, 7),
            (5, 7),
            (6, 7),
        ]
        lines = np.array([[2, s, e] for s, e in edges]).ravel()
        color = "#9CA3AF" if tokens().dark else "#4B5563"
        self._plotter.add_mesh(
            pv.PolyData(np.array(corners), lines=lines), color=color, line_width=1.5
        )

    # ------------------------------------------------------------------ camera
    def reset_camera(self) -> None:
        if self._plotter is None:
            return
        self._auto_frame = True
        direction, up = default_view(self.atoms)
        self._plotter.view_vector(direction, viewup=up)
        self._plotter.reset_camera()
        self._plotter.render()

    def view_along(self, axis: int) -> None:
        if self._plotter is None:
            return
        cell = self.atoms.cell[:]
        direction = cell[axis] / np.linalg.norm(cell[axis])
        up = cell[(axis + 2) % 3]
        up = up - np.dot(up, direction) * direction
        self._plotter.view_vector(-direction, viewup=up / np.linalg.norm(up))
        self._plotter.reset_camera()
        self._plotter.render()

    def save_screenshot(self) -> None:
        if self._plotter is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save screenshot", "structure.png", "PNG image (*.png)"
        )
        if path:
            self._plotter.screenshot(path, transparent_background=False)
            log.info("Saved screenshot to %s", path)

    def dispose(self) -> None:
        if self._plotter is not None:
            self._plotter.close()
            self._plotter = None
