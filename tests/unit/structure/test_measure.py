# SPDX-License-Identifier: GPL-3.0-or-later
"""Measurements and the 3D view's edits (add an atom, move atoms): core only."""

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, molecule

from pwgui.core.structure import edit
from pwgui.core.structure.measure import image_chain, measure
from pwgui.core.structure.model import Structure
from pwgui.errors import StructureError


def box(positions, symbols="Pt", size=10.0, pbc=True) -> Structure:
    n = len(positions)
    return Structure.from_ase(
        Atoms(
            symbols if len(symbols) > 2 else symbols * n,
            positions=positions,
            cell=np.eye(3) * size,
            pbc=pbc,
        )
    )


SI = Structure.from_ase(bulk("Si", "diamond", a=5.431))


# ----------------------------------------------------------------------------- measuring
def test_distance_uses_the_closest_image() -> None:
    s = box([[0.5, 5, 5], [9.5, 5, 5]])
    m = measure(s, [0, 1])
    assert m.kind == "distance"
    assert m.value == pytest.approx(1.0)
    np.testing.assert_allclose(m.points, [[0.5, 5, 5], [-0.5, 5, 5]])
    assert str(m) == "Pt1–Pt2: 1.000 Å"
    # not periodic along x: no image
    assert measure(box([[0.5, 5, 5], [9.5, 5, 5]], pbc=(False, True, True)), [0, 1]).value == (
        pytest.approx(9.0)
    )


def test_silicon_bond_and_angle() -> None:
    assert measure(SI, [0, 1]).value == pytest.approx(5.431 * np.sqrt(3) / 4)
    # the two atoms of the primitive cell: the tetrahedral angle through images
    big = Structure.from_ase(bulk("Si", "diamond", a=5.431, cubic=True))
    atoms = big.to_ase()
    neighbours = [j for j in range(8) if j != 0 and atoms.get_distance(0, j, mic=True) < 2.5]
    angle = measure(big, [neighbours[0], 0, neighbours[1]])
    assert angle.kind == "angle"
    assert angle.value == pytest.approx(109.4712, abs=1e-3)
    assert str(angle).endswith(": 109.47°")


def test_angle_and_dihedral_match_ase() -> None:
    atoms = molecule("CH3CH2OH")
    atoms.center(vacuum=5.0)
    atoms.pbc = True
    s = Structure.from_ase(atoms)
    assert measure(s, [1, 0, 2]).value == pytest.approx(atoms.get_angle(1, 0, 2))
    for quad in ([3, 0, 1, 5], [4, 0, 1, 6], [2, 0, 1, 8]):
        ours = measure(s, quad)
        assert ours.kind == "dihedral"
        assert -180 < ours.value <= 180
        assert ours.value % 360 == pytest.approx(atoms.get_dihedral(*quad) % 360, abs=1e-6)


def test_dihedral_across_the_cell_boundary() -> None:
    atoms = molecule("CH3CH2OH")
    atoms.center(vacuum=5.0)
    atoms.pbc = True
    whole = measure(Structure.from_ase(atoms), [3, 0, 1, 5]).value
    shifted = atoms.copy()
    shifted.translate([-atoms.positions[0, 0] + 0.1, 0, 0])  # atom 1 next to the boundary
    shifted.wrap()  # the molecule is now split by the cell boundary
    s = Structure.from_ase(shifted)
    assert np.ptp(s.positions[:, 0]) > atoms.cell[0, 0] / 2
    assert measure(s, [3, 0, 1, 5]).value == pytest.approx(whole, abs=1e-8)


@pytest.mark.parametrize(
    ("indices", "message"),
    [
        ([0], "Pick 2, 3 or 4 atoms"),
        ([0, 1, 2, 3, 0], "Pick 2, 3 or 4 atoms"),
        ([0, 0], "one atom appears twice"),
        ([0, 7], "Atom 8 does not exist"),
    ],
)
def test_what_cannot_be_measured(indices, message) -> None:
    with pytest.raises(StructureError, match=message):
        measure(SI, indices)


def test_collinear_dihedral() -> None:
    s = box([[1, 5, 5], [2, 5, 5], [3, 5, 5], [4, 6, 5]])
    with pytest.raises(StructureError, match="on one line"):
        measure(s, [0, 1, 2, 3])


def test_image_chain_order() -> None:
    s = box([[0.5, 5, 5], [9.5, 5, 5], [8.5, 5, 5]])
    np.testing.assert_allclose(image_chain(s, [0, 1, 2])[:, 0], [0.5, -0.5, -1.5])


# ----------------------------------------------------------------------------- editing
def test_add_atom() -> None:
    s = box([[5, 5, 5]]).with_magmoms([1.0]).with_fixed([[True, True, True]])
    added = edit.add_atom(s, "o", [0.5, 0.5, 0.7], fractional=True)
    assert added.symbols == ["Pt", "O"]
    np.testing.assert_allclose(added.positions[1], [5, 5, 7])
    assert added.kinds == ("Pt", "O")
    assert added.fixed.tolist() == [[True] * 3, [False] * 3]
    assert added.magmoms.tolist() == [1.0, 0.0]
    assert added.provenance == {"parent": s.id, "op": "add_atoms:O"}
    near = edit.add_atom(s, "H", [0, 0, 1.5], near=0)
    np.testing.assert_allclose(near.positions[1], [5, 5, 6.5])
    with pytest.raises(StructureError, match="'Xx' is not a chemical element"):
        edit.add_atom(s, "Xx", [0, 0, 0])
    with pytest.raises(StructureError, match="Atom 3 does not exist"):
        edit.add_atom(s, "H", [0, 0, 1], near=2)


def test_with_atoms_added_keeps_kinds() -> None:
    s = box([[5, 5, 5], [7, 5, 5]], symbols="FeFe").with_kinds(["Fe1", "Fe2"])
    added = s.with_atoms_added(["Fe"], [[6, 6, 6]], kinds=["Fe2"])
    assert added.kinds == ("Fe1", "Fe2", "Fe2")
    with pytest.raises(StructureError, match="2 elements for 1 positions"):
        s.with_atoms_added(["Fe", "O"], [[6, 6, 6]])


def test_move() -> None:
    s = box([[1, 1, 1], [2, 2, 2], [3, 3, 3]])
    moved = edit.translate(s, [0, 2], [0.1, 0, 0], fractional=True)
    np.testing.assert_allclose(moved.positions, [[2, 1, 1], [2, 2, 2], [4, 3, 3]])
    assert moved.provenance["op"] == "set_positions"
    placed = edit.set_position(s, 1, [5, 6, 7])
    np.testing.assert_allclose(placed.positions[1], [5, 6, 7])
    np.testing.assert_allclose(
        edit.set_position(s, 1, [0.5, 0, 0], fractional=True).positions[1], [5, 0, 0]
    )
    with pytest.raises(StructureError, match="Select the atoms to move"):
        edit.translate(s, [], [1, 0, 0])


def test_overlap_warnings() -> None:
    s = box([[0.2, 5, 5], [9.9, 5, 5], [5, 5, 5]])
    issues = edit.placement_issues(s, [1])
    assert [i.code for i in issues] == ["edit.overlap"]
    assert issues[0].level == "warning"
    assert "Pt2 is 0.30 Å from Pt1" in issues[0].message
    assert edit.placement_issues(s, [2]) == []
    tiny = Structure.from_ase(Atoms("H", cell=np.eye(3) * 0.4, pbc=True))
    (issue,) = edit.placement_issues(tiny, [0])
    assert "its own periodic image" in issue.message
    lone = Structure.from_ase(Atoms("H", cell=np.eye(3) * 0.4, pbc=False))
    assert edit.placement_issues(lone, [0]) == []
