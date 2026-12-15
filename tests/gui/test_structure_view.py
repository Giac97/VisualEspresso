# SPDX-License-Identifier: GPL-3.0-or-later
"""The 3D view's camera: new geometries of the same structure (trajectory steps, live relax
updates, edits) keep the user's camera, and the default view does not hide atoms behind each
other (diamond Si's second atom lies exactly along the isometric (1,1,1) direction)."""

from typing import Any

import numpy as np
import pytest
from ase.build import bulk, molecule
from ase.data import covalent_radii

from pwgui.gui.viewer3d.structure_view import ATOM_SCALE, StructureView, default_view

pytestmark = pytest.mark.gui


class RecordingPlotter:
    """Stands in for pyvistaqt's QtInteractor (offscreen tests have no OpenGL): records the
    camera calls, accepts everything else."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def __getattr__(self, name: str) -> Any:
        def record(*_args: Any, **_kwargs: Any) -> None:
            self.calls.append(name)

        return record

    def camera_calls(self) -> list[str]:
        moves = {"view_isometric", "view_vector", "reset_camera", "camera_position"}
        return [c for c in self.calls if c in moves]


def screen_clearance(atoms, direction: np.ndarray) -> float:
    """The smallest empty space between two drawn spheres, seen along ``direction`` (Å)."""
    d = direction / np.linalg.norm(direction)
    flat = atoms.positions - np.outer(atoms.positions @ d, d)
    radii = ATOM_SCALE * covalent_radii[atoms.numbers]
    i, j = np.triu_indices(len(atoms), 1)
    return float((np.linalg.norm(flat[i] - flat[j], axis=1) - radii[i] - radii[j]).min())


@pytest.mark.parametrize(
    "atoms",
    [
        bulk("Si", "diamond", a=5.431),  # primitive: (0,0,0) and (¼,¼,¼)a, along (1,1,1)
        bulk("Si", "diamond", a=5.431, cubic=True),
        bulk("NaCl", "rocksalt", a=5.64, cubic=True),
        bulk("Fe", "bcc", a=2.87, cubic=True),
        molecule("CH4"),
    ],
    ids=["si-primitive", "si-cubic", "nacl", "fe-bcc", "ch4"],
)
def test_default_view_keeps_atoms_apart(atoms) -> None:
    direction, up = default_view(atoms)
    assert screen_clearance(atoms, direction) > 0.2  # the drawn spheres do not touch
    if len(atoms) == 2:  # primitive diamond: the isometric view hid the second atom
        assert screen_clearance(atoms, np.ones(3) / np.sqrt(3)) < 0
        assert screen_clearance(atoms, direction) >= 0.4 - 1e-9
    assert abs(np.dot(direction, up)) < 1e-9
    assert np.isclose(np.linalg.norm(direction), 1.0)
    assert np.isclose(np.linalg.norm(up), 1.0)


def test_default_view_single_atom() -> None:
    direction, up = default_view(bulk("Cu", "fcc", a=3.6))
    assert np.isclose(np.linalg.norm(direction), 1.0)
    assert abs(np.dot(direction, up)) < 1e-9


def test_new_geometry_keeps_the_camera(qtbot) -> None:
    si = bulk("Si", "diamond", a=5.431)
    view = StructureView(si)
    qtbot.addWidget(view)
    plotter = RecordingPlotter()
    view._plotter = plotter
    moved = si.copy()
    moved.positions[1] += (0.1, 0.0, 0.0)
    view.set_atoms(moved)  # a trajectory step or a live relax update
    assert plotter.camera_calls() == []
    assert "reset_camera_clipping_range" in plotter.calls  # moved atoms are never clipped
    view.reset_camera()  # the Reset button
    assert plotter.camera_calls() == ["view_vector", "reset_camera"]
    view._plotter = None  # nothing real to dispose
