# SPDX-License-Identifier: GPL-3.0-or-later
"""The Fermi surface in the first Brillouin zone, in 3D (pyvistaqt/VTK). Call :meth:`dispose`
before discarding the view, as for ``StructureView``."""

from __future__ import annotations

import logging
from collections.abc import Collection
from typing import Any

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QLabel, QToolBar, QVBoxLayout, QWidget

from pwgui.core.workflow.fermi_data import FermiData, Sheet
from pwgui.gui.theme import series_color, tokens
from pwgui.gui.viewer3d.structure_view import three_d_disabled

log = logging.getLogger(__name__)
SPEED_TITLE = "Speed (1e5 m/s)"  # VTK's own font has no superscripts and no Γ


class FermiView(QWidget):
    """``drawn`` are the shown sheets with their color: a name, or "speed" for the color map."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.data: FermiData | None = None
        self.drawn: list[tuple[Sheet, str]] = []
        self.color_by = "speed"
        self.hidden: frozenset[tuple[int, int]] = frozenset()  # (spin, band)
        self._plotter: Any = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.toolbar = QToolBar("View", self)
        layout.addWidget(self.toolbar)
        if not three_d_disabled():
            try:
                from pyvistaqt import QtInteractor

                self._plotter = QtInteractor(self, auto_update=False)
                layout.addWidget(self._plotter.interactor, 1)
            except Exception as exc:  # no OpenGL, missing VTK, ...
                log.warning("3D view unavailable (%s); showing a placeholder.", exc)
                self._plotter = None
        self.placeholder = QLabel(self)
        self.placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.placeholder.setProperty("role", "muted")
        self.placeholder.setVisible(self._plotter is None)
        layout.addWidget(self.placeholder, 0 if self._plotter is not None else 1)
        for text, tip, slot in (
            ("Reset", "Show the whole zone again", self.reset_camera),
            ("Along x", "Look along x", lambda: self.look_along(0)),
            ("Along y", "Look along y", lambda: self.look_along(1)),
            ("Along z", "Look along z", lambda: self.look_along(2)),
            ("Screenshot…", "Save the view as a PNG image", self.save_screenshot),
        ):
            action = self.toolbar.addAction(text)
            action.setToolTip(tip)
            action.setEnabled(self._plotter is not None)
            action.triggered.connect(slot)

    def show_surface(
        self,
        data: FermiData,
        color_by: str = "speed",
        hidden: Collection[tuple[int, int]] = (),
    ) -> None:
        """Draw ``data`` without the bands ``hidden``; the camera stays for the same zone."""
        new_zone = self.data is None or not (
            self.data.zone.shape == data.zone.shape and np.allclose(self.data.zone, data.zone)
        )
        self.data, self.color_by, self.hidden = data, color_by, frozenset(hidden)
        self.redraw(reset_camera=new_zone)

    def redraw(self, reset_camera: bool = False) -> None:
        data = self.data
        if data is None:
            return
        rows = [(b.spin, b.band) for b in data.bands()]
        self.drawn = []
        for sheet in data.sheets:
            key = (sheet.spin, sheet.band)
            if key in self.hidden:
                continue
            index = {"band": rows.index(key), "spin": sheet.spin}.get(self.color_by)
            self.drawn.append((sheet, "speed" if index is None else series_color(index)))
        if self._plotter is None:
            self.placeholder.setText(
                f"{len(self.drawn)} pieces of the Fermi surface\n\n"
                "3D view disabled (no OpenGL or PWGUI_NO_3D is set)."
            )
            return
        import pyvista as pv

        p = self._plotter
        p.clear_actors()  # clear() would also drop the lights
        p.set_background(tokens().viewer_background)
        ink = "#E5E7EB" if tokens().dark else "#1F2937"
        speeds = np.concatenate([s.speed for s in data.sheets]) / 1e5 if data.sheets else None
        limits = (0.0, 1.0) if speeds is None else (float(np.min(speeds)), float(np.max(speeds)))
        for sheet, color in self.drawn:
            faces = np.hstack([np.full((len(sheet.faces), 1), 3), sheet.faces]).ravel()
            mesh = pv.PolyData(sheet.vertices, faces)
            style: dict[str, Any] = {"color": color}
            if color == "speed":
                mesh.cell_data[SPEED_TITLE] = sheet.speed / 1e5
                mesh = mesh.cell_data_to_point_data()
                style = {
                    "scalars": SPEED_TITLE,
                    "clim": limits,
                    "cmap": "viridis",
                    "scalar_bar_args": {"color": ink, "title": SPEED_TITLE},
                }
            p.add_mesh(mesh, smooth_shading=True, ambient=0.25, render=False, **style)
        if len(data.zone):
            points = data.zone.reshape(-1, 3)
            lines = np.array([[2, 2 * i, 2 * i + 1] for i in range(len(data.zone))]).ravel()
            p.add_mesh(pv.PolyData(points, lines=lines), color=ink, line_width=2, render=False)
        if data.points:
            p.add_point_labels(
                np.array(list(data.points.values())),
                ["Gamma" if name == "Γ" else name for name in data.points],
                text_color=ink,
                point_color=ink,
                point_size=8,
                font_size=16,
                shape=None,
                always_visible=True,
                render=False,
            )
        if reset_camera:
            self.reset_camera()
        p.render()

    def reset_camera(self) -> None:
        if self._plotter is not None:
            self._plotter.view_vector((1.0, 0.45, 0.35), viewup=(0, 0, 1))
            self._plotter.reset_camera()
            self._plotter.render()

    def look_along(self, axis: int) -> None:
        if self._plotter is not None:
            direction = np.eye(3)[axis]
            self._plotter.view_vector(direction, viewup=np.eye(3)[1 if axis == 2 else 2])
            self._plotter.reset_camera()
            self._plotter.render()

    def save_screenshot(self) -> None:
        if self._plotter is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save screenshot", "fermi-surface.png", "PNG image (*.png)"
        )
        if path:
            self._plotter.screenshot(path, transparent_background=False)

    def restyle(self) -> None:
        self.redraw()

    def dispose(self) -> None:
        if self._plotter is not None:
            self._plotter.close()
            self._plotter = None


__all__ = ["FermiView"]
