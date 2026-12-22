# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pytest

from pwgui.core.structure.build import MIN_BOX_VACUUM, molecule_in_box, molecule_issues
from pwgui.errors import StructureError


def test_o2_is_a_cubic_box_with_vacuum_and_a_triplet() -> None:
    s = molecule_in_box("O2")
    assert s.formula == "O2"
    side = s.cell[0, 0]
    assert np.allclose(s.cell, np.eye(3) * side)
    bond = np.linalg.norm(s.positions[0] - s.positions[1])
    assert side == pytest.approx(bond + 2 * MIN_BOX_VACUUM, abs=1e-9)
    assert s.magmoms is not None
    assert s.magmoms.tolist() == [1.0, 1.0]
    assert all(s.pbc)
    assert s.provenance["params"] == {"name": "O2", "vacuum": MIN_BOX_VACUUM}


def test_closed_shell_has_no_moments_and_is_centred() -> None:
    s = molecule_in_box("H2O", vacuum=14.0)
    assert s.magmoms is None
    assert s.nat == 3
    assert np.allclose(s.positions.mean(axis=0), s.cell[0, 0] / 2, atol=1.5)
    assert np.all(s.positions > 13.9)
    assert np.all(s.positions < s.cell[0, 0] - 13.9)


def test_issues() -> None:
    assert [i.code for i in molecule_issues("Xx9")] == ["build.molecule"]
    assert [i.code for i in molecule_issues("O2", 8.0)] == ["build.vacuum"]
    assert molecule_issues("CO2") == []
    with pytest.raises(StructureError):
        molecule_in_box("Xx9")
