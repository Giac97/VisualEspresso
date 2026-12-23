# SPDX-License-Identifier: GPL-3.0-or-later
import warnings

import numpy as np
import pytest
from ase.build import bulk

from pwgui.core.structure.model import Structure
from pwgui.core.structure.symmetry import (
    crystal_rotations,
    crystal_system,
    internal_degrees_of_freedom,
    standardize,
    symmetry_info,
)


@pytest.mark.parametrize(
    ("atoms", "number", "symbol", "system"),
    [
        (bulk("Si", "diamond", a=5.431), 227, "Fd-3m", "cubic"),
        (bulk("Al", "fcc", a=4.05), 225, "Fm-3m", "cubic"),
        (bulk("Mg", "hcp", a=3.21, c=5.21), 194, "P6_3/mmc", "hexagonal"),
        (bulk("NaCl", "rocksalt", a=5.64, cubic=True), 225, "Fm-3m", "cubic"),
    ],
)
def test_space_groups(atoms, number, symbol, system) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no spglib deprecation warnings
        info = symmetry_info(Structure.from_ase(atoms))
    assert (info.number, info.international, info.crystal_system) == (number, symbol, system)
    assert str(info) == f"{symbol} (#{number})"


def test_kinds_and_moments_lower_symmetry() -> None:
    fe = Structure.from_ase(bulk("Fe", "bcc", a=2.87, cubic=True))
    assert symmetry_info(fe).number == 229  # Im-3m
    by_kind = fe.with_kinds(["Fe1", "Fe2"])
    assert symmetry_info(by_kind).number == 221  # CsCl-like Pm-3m
    by_moment = fe.with_magmoms([2.0, -2.0])
    assert symmetry_info(by_moment).number == 221
    fm = fe.with_magmoms([2.0, 2.0])
    assert symmetry_info(fm).number == 229


def test_standardize_conventional_and_primitive() -> None:
    prim = Structure.from_ase(bulk("Si", "diamond", a=5.431))
    conv = standardize(prim, to_primitive=False)
    assert conv.nat == 8
    assert conv.cellpar()[:3] == pytest.approx((5.431,) * 3)
    assert conv.provenance == {"parent": prim.id, "op": "standardize_conventional"}
    back = standardize(conv, to_primitive=True)
    assert back.nat == 2
    assert back.volume == pytest.approx(prim.volume)


def test_standardize_keeps_kinds_and_moments() -> None:
    fe = Structure.from_ase(bulk("Fe", "bcc", a=2.87, cubic=True)).with_magmoms([2.0, -2.0])
    fe = fe.with_kinds_from_magmoms()
    std = standardize(fe, to_primitive=True)
    assert sorted(std.kinds) == ["Fe1", "Fe2"]
    assert std.magmoms is not None
    assert sorted(std.magmoms.tolist()) == [-2.0, 2.0]


def test_crystal_system_bounds() -> None:
    assert crystal_system(1) == "triclinic"
    assert crystal_system(168) == "hexagonal"
    with pytest.raises(ValueError, match="231"):
        crystal_system(231)


@pytest.mark.parametrize(
    ("atoms", "free"),
    [
        (lambda: bulk("Si", "diamond", a=5.43), 0),
        (lambda: bulk("Si", "diamond", a=5.43, cubic=True), 0),
        (lambda: bulk("NaCl", "rocksalt", a=5.6), 0),
        (lambda: bulk("Al", "fcc", a=4.05), 0),
        (lambda: bulk("ZnO", "wurtzite", a=3.25, c=5.2, u=0.38), 1),  # u
    ],
)
def test_internal_degrees_of_freedom(atoms, free) -> None:
    assert internal_degrees_of_freedom(Structure.from_ase(atoms())) == free


def test_degrees_of_freedom_of_a_molecule_and_a_distortion() -> None:
    from ase.build import molecule

    water = molecule("H2O")
    water.center(vacuum=5.0)
    water.pbc = True
    assert internal_degrees_of_freedom(Structure.from_ase(water)) == 2  # C2v: two A1 modes
    si = bulk("Si", "diamond", a=5.43)
    si.positions[1] += (0.01, 0.0, 0.0)  # P1-like: every coordinate but translations
    assert internal_degrees_of_freedom(Structure.from_ase(si)) > 0


def test_crystal_rotations() -> None:
    """The point group in crystal coordinates; it leaves the metric unchanged."""
    s = Structure.from_ase(bulk("Si", "diamond", a=5.43))
    rotations = crystal_rotations(s)
    assert len(rotations) == 48
    metric = np.asarray(s.cell) @ np.asarray(s.cell).T
    for w in rotations:
        assert w.T @ metric @ w == pytest.approx(metric)
    atoms = bulk("Si", "diamond", a=5.43)
    atoms.set_cell(atoms.cell.array @ np.diag([1.0, 1.02, 1.05]), scale_atoms=True)
    assert len(crystal_rotations(Structure.from_ase(atoms))) == 8
