# SPDX-License-Identifier: GPL-3.0-or-later
"""Ball-and-stick structure view on top of VTK (pyvistaqt).

If VTK/OpenGL is unavailable (CI, remote sessions) or ``PWGUI_NO_3D=1`` is set, the view degrades
to a text placeholder so the rest of the application keeps working.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import numpy as np
from ase import Atoms
from ase.data import covalent_radii
from ase.data.colors import jmol_colors
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QFileDialog, QLabel, QToolBar, QVBoxLayout, QWidget

from pwgui.gui.theme import tokens

log = logging.getLogger(__name__)

ATOM_SCALE = 0.45  # fraction of the covalent radius drawn as a sphere
BOND_TOLERANCE = 1.15  # bond if d < tol * (r_cov_i + r_cov_j)
BOND_RADIUS = 0.09  # Å


def three_d_disabled() -> bool:
    return os.environ.get("PWGUI_NO_3D", "") not in ("", "0")


class StructureView(QWidget):
    """Shows one structure. ``dispose()`` must be called before the widget is discarded."""

    def __init__(self, atoms: Atoms, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.atoms = atoms
        self.show_cell = True
        self.show_bonds = True
        self._plotter: Any = None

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
            except Exception as exc:  # no OpenGL, missing VTK, ...
                log.warning("3D view unavailable (%s); showing a placeholder.", exc)
                self._plotter = None
        if self._plotter is None:
            self.placeholder = QLabel(self)
            self.placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.placeholder.setProperty("role", "muted")
            layout.addWidget(self.placeholder, 1)

        self._build_toolbar()
        self.redraw()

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
    def set_atoms(self, atoms: Atoms) -> None:
        self.atoms = atoms
        self.redraw(reset_camera=True)

    def redraw(self, reset_camera: bool = True) -> None:
        if self._plotter is None:
            self.placeholder.setText(
                f"{self.atoms.get_chemical_formula()} · {len(self.atoms)} atoms\n\n"
                "3D view disabled (no OpenGL or PWGUI_NO_3D is set)."
            )
            return
        import pyvista as pv

        p = self._plotter
        p.clear_actors()  # clear() would also drop the lights and leave the scene flat
        p.set_background(tokens().viewer_background)
        positions = self.atoms.positions
        numbers = self.atoms.numbers

        for z in np.unique(numbers):
            mask = numbers == z
            sphere = pv.Sphere(
                radius=ATOM_SCALE * covalent_radii[z], theta_resolution=32, phi_resolution=32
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
        if reset_camera:
            self.reset_camera()
        p.render()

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
        self._plotter.view_isometric()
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
