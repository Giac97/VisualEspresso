# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pytest
from ase.build import bulk

from pwgui.core.structure.compare import geometry_change
from pwgui.core.structure.model import Structure
from pwgui.errors import StructureError


def si() -> Structure:
    return Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")


def test_displacement_and_cell_change() -> None:
    before = si()
    positions = before.positions.copy()
    positions[1] += (0.1, 0.0, 0.0)
    after = before.replace(op="test", cell=before.cell * 1.01, positions=positions)
    change = geometry_change(before, after)
    assert change.max_displacement_atom == 1
    assert change.max_displacement == pytest.approx(0.1, abs=1e-9)
    assert change.displacements[0] == pytest.approx(0.0)
    assert change.before[0] == pytest.approx(5.431 / np.sqrt(2))
    assert change.after[0] == pytest.approx(1.01 * 5.431 / np.sqrt(2))
    assert change.after[3:] == pytest.approx(change.before[3:])
    assert change.volume_change == pytest.approx(1.01**3 - 1)


def test_wrapped_atom_is_not_a_big_move() -> None:
    """pw.x may put an atom back into the cell: a lattice vector is not a displacement."""
    before = si()
    positions = before.positions.copy()
    positions[1] += before.cell[0] + (0.02, 0.0, 0.0)
    after = before.replace(op="test", positions=positions)
    assert geometry_change(before, after).max_displacement == pytest.approx(0.02, abs=1e-9)
    # ...but not along a non-periodic direction
    slab = before.replace(op="test", pbc=(True, True, False))
    moved = slab.replace(op="test", positions=slab.positions + slab.cell[2])
    assert geometry_change(slab, moved).max_displacement == pytest.approx(
        np.linalg.norm(slab.cell[2])
    )


def test_different_atoms_are_refused() -> None:
    other = Structure.from_ase(bulk("Ge", "diamond", a=5.66))
    with pytest.raises(StructureError, match="not the same atoms"):
        geometry_change(si(), other)
