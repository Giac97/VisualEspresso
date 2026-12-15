# SPDX-License-Identifier: GPL-3.0-or-later
"""k-spacing → mesh, VASP KSPACING convention (2π included). Expected values computed by hand."""

import math

import numpy as np
import pytest
from ase.build import bulk

from pwgui.core.qe.kpoints import KMesh, effective_spacing, mesh_from_spacing, reciprocal_lengths
from pwgui.errors import StructureError


@pytest.mark.parametrize(
    ("cell", "spacing", "expected"),
    [
        # simple cubic a=4: 2π/4 = 1.5708 Å⁻¹
        (np.eye(3) * 4.0, 0.2, (8, 8, 8)),  # 7.85 → 8
        (np.eye(3) * 4.0, 0.5, (4, 4, 4)),  # 3.14 → 4
        # fcc a=4.05 (primitive): |b| = √3/a → 2π|b| = 2.6871
        (bulk("Al", "fcc", a=4.05).cell[:], 0.2, (14, 14, 14)),  # 13.44 → 14
        (bulk("Al", "fcc", a=4.05).cell[:], 0.3, (9, 9, 9)),  # 8.96 → 9
        # hexagonal a=3, c=5: |b1| = 2/(√3·a) → 2.4184; |b3| = 1/c → 1.2566
        (bulk("Mg", "hcp", a=3.0, c=5.0).cell[:], 0.25, (10, 10, 6)),  # 9.67, 5.03
        # exact multiple must not round up because of float noise: a = 2π → 2π|b| = 1
        (np.eye(3) * 2 * math.pi, 0.5, (2, 2, 2)),
        (np.eye(3) * 100.0, 0.2, (1, 1, 1)),  # huge cell
    ],
)
def test_mesh_from_spacing(cell, spacing, expected) -> None:
    assert mesh_from_spacing(cell, spacing) == expected


def test_non_periodic_directions_get_one() -> None:
    cell = np.diag([4.0, 4.0, 30.0])
    assert mesh_from_spacing(cell, 0.2, pbc=(True, True, False)) == (8, 8, 1)
    assert mesh_from_spacing(cell, 0.2, pbc=(False, False, False)) == (1, 1, 1)


def test_effective_spacing() -> None:
    cell = np.eye(3) * 4.0
    mesh = mesh_from_spacing(cell, 0.2)
    assert effective_spacing(cell, mesh) == pytest.approx(2 * math.pi / 4 / 8)
    assert effective_spacing(cell, mesh) <= 0.2
    assert effective_spacing(cell, (1, 1, 1), pbc=(False,) * 3) == math.inf


def test_reciprocal_lengths_have_no_two_pi() -> None:
    assert reciprocal_lengths(np.eye(3) * 4.0) == pytest.approx([0.25] * 3)


def test_errors() -> None:
    with pytest.raises(ValueError, match="positive"):
        mesh_from_spacing(np.eye(3), 0.0)
    with pytest.raises(StructureError, match="non-singular"):
        mesh_from_spacing(np.zeros((3, 3)), 0.2)
    with pytest.raises(ValueError, match="≥ 1"):
        KMesh((0, 1, 1))
    with pytest.raises(ValueError, match="0/1"):
        KMesh((2, 2, 2), (2, 0, 0))
    assert KMesh((2, 3, 4)).nk == 24
