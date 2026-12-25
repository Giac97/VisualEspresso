# SPDX-License-Identifier: GPL-3.0-or-later
"""Real Packmol and tblite (M9 WP3): boxes without contacts, forces that fit the energy."""

import os
from pathlib import Path

import numpy as np
import pytest
from ase.build import fcc111
from ase.neighborlist import neighbor_list

from pwgui.config import Config
from pwgui.core.codes.detect import probe_version
from pwgui.core.structure import packing, tightbinding
from pwgui.core.structure.model import Structure
from pwgui.errors import StructureError

pytestmark = pytest.mark.molecules
WATER = packing.molecule("H2O")


@pytest.fixture
def cfg() -> Config:
    where = os.environ.get("PWGUI_TEST_MOLECULES")
    found = Config(
        packmol_bin_dir=Path(where) if where else None,
        tblite_bin_dir=Path(where) if where else None,
    )
    for name in ("packmol", "tblite"):
        if found.find_executable(name) is None:
            pytest.skip(f"{name} is not installed")
    return found


def closest(structure: Structure, sizes: list[int]) -> float:
    """Between atoms of different molecules, periodic images included."""
    molecule = np.repeat(np.arange(len(sizes)), sizes)
    i, j, d = neighbor_list("ijd", structure.to_ase(), 4.0)
    return float(d[molecule[i] != molecule[j]].min())


def test_versions(cfg) -> None:
    for name in ("packmol", "tblite"):
        path = cfg.find_executable(name)
        assert path is not None
        assert probe_version(name, path).version


def test_water_box_is_reproducible(cfg) -> None:
    spec = packing.PackSpec((packing.Component(WATER, 32),), density=1.0)
    box = packing.pack(spec, cfg)
    assert closest(box, [3] * 32) > 1.85  # Packmol keeps the 2 Å to a few percent
    assert packing.pack(spec, cfg).id == box.id


def test_water_on_a_slab_outside_its_cell(cfg) -> None:
    atoms = fcc111("Pt", (2, 2, 3), vacuum=7, orthogonal=True)
    atoms.pbc = True
    atoms.positions += (-3.0, 0, -6.0)
    slab = Structure.from_ase(atoms)
    out = packing.pack(packing.PackSpec((packing.Component(WATER, 8),), around=slab), cfg)
    assert closest(out, [12] + [3] * 8) > 1.85
    assert np.array_equal(out.positions[:12], slab.positions)


def test_a_full_box_is_an_error(cfg) -> None:
    spec = packing.PackSpec((packing.Component(WATER, 100),), box=(9, 9, 9), tolerance=2.5)
    with pytest.raises(StructureError, match="no room"):
        packing.pack(spec, cfg, timeout_s=5)


@pytest.mark.parametrize("method", ["gfn1", "gfn2"])
def test_forces_fit_the_energy(cfg, tmp_path, method) -> None:
    box = packing.pack(packing.PackSpec((packing.Component(WATER, 4),), density=0.6), cfg)
    options = tightbinding.XtbOptions(method=method)
    program = cfg.find_executable("tblite")
    assert program is not None

    def run(shift: float) -> tuple[float, np.ndarray]:
        positions = box.positions.copy()
        positions[1, 1] += shift
        moved = box.replace(op="move", positions=positions)
        return tightbinding.energy_and_forces(moved, options, program, tmp_path)

    slope = (run(0.005)[0] - run(-0.005)[0]) / 0.01
    assert run(0.0)[1][1, 1] == pytest.approx(-slope, abs=0.005)


def test_water_relaxes_to_gfn2s_geometry(cfg) -> None:
    options = tightbinding.XtbOptions(method="gfn2", fmax_ev_ang=0.01)
    result = tightbinding.relax(WATER, options, cfg)
    atoms = result.structure.to_ase()
    assert result.converged
    assert atoms.get_distance(0, 1) == pytest.approx(0.959, abs=0.003)
    assert atoms.get_angle(1, 0, 2) == pytest.approx(107.2, abs=0.5)


def test_uranium_is_refused(cfg, tmp_path) -> None:
    atoms = Structure.from_ase(WATER.to_ase())
    heavy = atoms.with_element([0], "U")
    with pytest.raises(StructureError, match="parameters for U"):
        tightbinding.relax(heavy, tightbinding.XtbOptions(), cfg)
    path = cfg.find_executable("tblite")
    assert path is not None
    with pytest.raises(StructureError, match="Z >86"):
        tightbinding.energy_and_forces(heavy, tightbinding.XtbOptions(), path, tmp_path)
