# SPDX-License-Identifier: GPL-3.0-or-later
"""Frames of a phonon in a supercell (M6 WP3)."""

import numpy as np
import pytest
from ase.build import bulk

from pwgui.core.structure.model import Structure
from pwgui.core.structure.modes import MAX_ATOMS, mode_animation


def si() -> Structure:
    return Structure.from_ase(bulk("Si", "diamond", a=5.431))


def test_gamma_needs_one_cell() -> None:
    u = np.array([[1.0, 0, 0], [-1.0, 0, 0]]) * 0.2
    mode = mode_animation(si(), (0, 0, 0), u)
    assert mode.repeat == (1, 1, 1)
    assert mode.commensurate
    moved = mode.frame(0.0, 0.5).positions - mode.atoms.positions
    assert moved == pytest.approx(np.array([[0.5, 0, 0], [-0.5, 0, 0]]))
    assert mode.frame(np.pi / 2).positions == pytest.approx(mode.atoms.positions)


def test_a_wave_repeats_in_its_supercell() -> None:
    u = np.array([[1.0, 0, 0], [0, 1j, 0]])
    mode = mode_animation(si(), (0.5, 0.0, 1 / 3), u)
    assert mode.repeat == (2, 1, 3)
    assert mode.commensurate
    assert len(mode.atoms) == 12
    assert mode.atoms.cell[0] == pytest.approx(2 * si().cell[0])
    d = mode.displacements.reshape(2, 3, 2, 3)
    assert d[1, 0] == pytest.approx(-d[0, 0])  # half a period along a
    assert d[0, 1] == pytest.approx(np.exp(2j * np.pi / 3) * d[0, 0])


def test_long_waves_are_cut() -> None:
    mode = mode_animation(si(), (0.0123, 0.31, 0.27), np.ones((2, 3)))
    assert not mode.commensurate
    assert len(mode.atoms) <= MAX_ATOMS
    with pytest.raises(ValueError, match="2 atoms"):
        mode_animation(si(), (0, 0, 0), np.ones((3, 3)))
