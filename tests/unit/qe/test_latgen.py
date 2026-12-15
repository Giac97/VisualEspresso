# SPDX-License-Identifier: GPL-3.0-or-later
"""ibrav lattices (port of QE's latgen) and the rewrite of ibrav ≠ 0 inputs."""

import math

import numpy as np
import pytest

from pwgui.core.qe.kpoints import KList
from pwgui.core.qe.latgen import (
    IBRAVS,
    LatticeError,
    abc_to_celldm,
    celldm_of,
    input_alat_bohr,
    latgen,
    to_ibrav0,
)
from pwgui.core.qe.pw_read import read_pw_input
from pwgui.core.structure.io import read_structure
from pwgui.units import BOHR_ANG

#: crystal axes (units of alat) printed by a real pw.x 7.5 for each ibrav and celldm(1..6)
#: (header "crystal axes", 6 decimals); reproduce with a one-atom input per case
PW_X_AXES = {
    1: ([10.0], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
    2: ([10.26], [[-0.5, 0.0, 0.5], [0.0, 0.5, 0.5], [-0.5, 0.5, 0.0]]),
    3: ([5.42], [[0.5, 0.5, 0.5], [-0.5, 0.5, 0.5], [-0.5, -0.5, 0.5]]),
    -3: ([5.42], [[-0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, -0.5]]),
    4: ([4.65, 0, 1.63], [[1.0, 0.0, 0.0], [-0.5, 0.866025, 0.0], [0.0, 0.0, 1.63]]),
    5: (
        [9.0, 0, 0, 0.3],
        [
            [0.591608, -0.341565, 0.730297],
            [0.0, 0.68313, 0.730297],
            [-0.591608, -0.341565, 0.730297],
        ],
    ),
    -5: (
        [9.0, 0, 0, 0.3],
        [
            [-0.136136, 0.700524, 0.700524],
            [0.700524, -0.136136, 0.700524],
            [0.700524, 0.700524, -0.136136],
        ],
    ),
    6: ([7.0, 0, 1.4], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.4]]),
    7: ([7.0, 0, 1.4], [[0.5, -0.5, 0.7], [0.5, 0.5, 0.7], [-0.5, -0.5, 0.7]]),
    8: ([7.0, 1.2, 1.5], [[1.0, 0.0, 0.0], [0.0, 1.2, 0.0], [0.0, 0.0, 1.5]]),
    9: ([7.0, 1.2, 1.5], [[0.5, 0.6, 0.0], [-0.5, 0.6, 0.0], [0.0, 0.0, 1.5]]),
    -9: ([7.0, 1.2, 1.5], [[0.5, -0.6, 0.0], [0.5, 0.6, 0.0], [0.0, 0.0, 1.5]]),
    91: ([7.0, 1.2, 1.5], [[1.0, 0.0, 0.0], [0.0, 0.6, -0.75], [0.0, 0.6, 0.75]]),
    10: ([7.0, 1.2, 1.5], [[0.5, 0.0, 0.75], [0.5, 0.6, 0.0], [0.0, 0.6, 0.75]]),
    11: ([7.0, 1.2, 1.5], [[0.5, 0.6, 0.75], [-0.5, 0.6, 0.75], [-0.5, -0.6, 0.75]]),
    12: ([7.0, 1.2, 1.5, 0.2], [[1.0, 0.0, 0.0], [0.24, 1.175755, 0.0], [0.0, 0.0, 1.5]]),
    -12: ([7.0, 1.2, 1.5, 0, -0.25], [[1.0, 0.0, 0.0], [0.0, 1.2, 0.0], [-0.375, 0.0, 1.452369]]),
    13: ([7.0, 1.2, 1.5, 0.2], [[0.5, 0.0, -0.75], [0.24, 1.175755, 0.0], [0.5, 0.0, 0.75]]),
    -13: ([7.0, 1.2, 1.5, 0, -0.25], [[0.5, 0.6, 0.0], [-0.5, 0.6, 0.0], [-0.375, 0.0, 1.452369]]),
    14: (
        [7.0, 1.2, 1.5, 0.1, -0.2, 0.3],
        [[1.0, 0.0, 0.0], [0.36, 1.144727, 0.0], [-0.3, 0.251588, 1.448]],
    ),
}


def test_every_ibrav_has_a_reference() -> None:
    assert set(PW_X_AXES) == IBRAVS - {0}


@pytest.mark.parametrize("ibrav", sorted(PW_X_AXES))
def test_latgen_matches_pw_x(ibrav) -> None:
    celldm, axes = PW_X_AXES[ibrav]
    cell = latgen(ibrav, celldm)
    assert np.allclose(cell / celldm[0], axes, atol=6e-7)  # pw.x prints 6 decimals
    assert np.linalg.det(cell) > 0  # QE's axes are all right-handed


def test_lattice_properties() -> None:
    a = 10.0
    assert np.linalg.det(latgen(2, [a])) == pytest.approx(a**3 / 4)
    assert np.linalg.det(latgen(3, [a])) == pytest.approx(a**3 / 2)
    tri = latgen(14, [a, 1.2, 1.5, 0.1, -0.2, 0.3])
    lengths = np.linalg.norm(tri, axis=1)
    assert lengths == pytest.approx([a, 1.2 * a, 1.5 * a])
    cos = lambda i, j: tri[i] @ tri[j] / lengths[i] / lengths[j]  # noqa: E731
    assert (cos(1, 2), cos(0, 2), cos(0, 1)) == pytest.approx((0.1, -0.2, 0.3))
    hexagonal = latgen(4, [a, 0, 1.6])
    assert math.degrees(math.acos(cos_of(hexagonal, 0, 1))) == pytest.approx(120.0, abs=1e-6)


def cos_of(cell, i, j) -> float:
    return float(cell[i] @ cell[j] / np.linalg.norm(cell[i]) / np.linalg.norm(cell[j]))


@pytest.mark.parametrize(
    ("ibrav", "celldm", "match"),
    [
        (2, [0.0], "celldm\\(1\\)"),
        (4, [5.0], "celldm\\(3\\)"),
        (5, [5.0, 0, 0, 1.0], "celldm\\(4\\)"),
        (14, [5.0, 1, 1, 0.9, 0.9, -0.9], "triclinic"),
        (15, [5.0], "ibrav = 15"),
    ],
)
def test_invalid_lattices(ibrav, celldm, match) -> None:
    with pytest.raises(LatticeError, match=match):
        latgen(ibrav, celldm)


def test_abc_and_celldm() -> None:
    celldm = abc_to_celldm(-12, {"a": 5.0, "b": 6.0, "c": 7.0, "cosac": -0.25, "cosab": 0.4})
    assert celldm == pytest.approx([5.0 / BOHR_ANG, 1.2, 1.4, 0.0, -0.25, 0.0])
    assert celldm_of({"ibrav": 2, "celldm(1)": 10.26}) == [10.26, 0, 0, 0, 0, 0]
    assert celldm_of({"ibrav": 0}) is None
    with pytest.raises(LatticeError, match="only one"):
        celldm_of({"ibrav": 2, "celldm(1)": 10.0, "a": 5.4})


SI_IBRAV2 = """&CONTROL
  calculation = 'scf'
/
&SYSTEM
  ibrav = 2, celldm(1) = 10.2631, nat = 2, ntyp = 1   ! one line, as in QE's examples
  ecutwfc = 20.0, occupations = 'fixed'
/
&ELECTRONS
/
ATOMIC_SPECIES
  Si 28.086 Si.pbe-n-kjpaw_psl.1.0.0.UPF
ATOMIC_POSITIONS alat
  Si 0.00 0.00 0.00
  Si 0.25 0.25 0.25  0 0 1
K_POINTS tpiba
  2
  0.0 0.0 0.0 1.0
  0.5 0.5 0.5 1.0
"""


def test_rewrite_to_ibrav0() -> None:
    text = to_ibrav0(SI_IBRAV2)
    assert "celldm" not in text
    assert "ibrav = 0" in text
    assert "ibrav = 2" not in text
    assert "nat = 2" in text  # the other values on the line stay
    assert "ecutwfc = 20.0, occupations = 'fixed'" in text
    assert "ATOMIC_POSITIONS angstrom" in text
    assert text.rstrip().splitlines()[-4] == "CELL_PARAMETERS angstrom"
    assert to_ibrav0(text) == text  # already ibrav = 0
    assert input_alat_bohr(SI_IBRAV2) == 10.2631


def test_ibrav_input_reads_as_the_same_crystal(tmp_path) -> None:
    path = tmp_path / "si.in"
    path.write_text(SI_IBRAV2)
    s = read_structure(path)
    alat = 10.2631 * BOHR_ANG
    assert np.allclose(s.cell, latgen(2, [10.2631]) * BOHR_ANG, atol=1e-10)  # QE's own axes
    assert np.allclose(s.positions, [[0, 0, 0], [alat / 4] * 3], atol=1e-10)  # alat units
    assert list(s.kinds) == ["Si", "Si"]
    assert s.fixed is not None
    assert s.fixed[1].tolist() == [True, True, False]  # if_pos columns survive the rewrite


def test_tpiba_kpoints_follow_the_written_alat(tmp_path) -> None:
    """pw.x takes alat = |a1| for PWGui's ibrav = 0 inputs (|a1| = a/√2 for fcc), so tpiba
    lists become crystal lists with the same points."""
    path = tmp_path / "si.in"
    path.write_text(SI_IBRAV2)
    calc, notes = read_pw_input(path)
    assert notes == [
        "No pseudopotential file Si.pbe-n-kjpaw_psl.1.0.0.UPF for Si in the input's "
        "pseudo_dir or the library; choose one, or add its directory in Preferences."
    ]
    k = calc.kpoints
    assert isinstance(k, KList)
    assert k.units == "crystal"
    # crystal component i = k_tpiba · a_i / alat
    expected = np.array([[0, 0, 0], [0.5, 0.5, 0.5]]) @ (latgen(2, [10.2631]) / 10.2631).T
    assert np.allclose(k.kpts, expected)
    assert np.allclose(k.weights, [1.0, 1.0])
