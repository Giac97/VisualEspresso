# SPDX-License-Identifier: GPL-3.0-or-later
"""Pairing the atoms of a path's two ends, and its first guess (M6 WP5)."""

import numpy as np
import pytest
from ase import Atoms
from ase.build import add_adsorbate, fcc111

from pwgui.core.structure.model import Structure
from pwgui.core.structure.path import closest_contact, interpolate, match_final
from pwgui.errors import StructureError


def box(symbols, positions, size=8.0, **kw) -> Structure:
    return Structure.from_ase(Atoms(symbols, positions, cell=[size] * 3, pbc=True, **kw))


def test_scrambled_atoms_are_paired_by_distance() -> None:
    first = box("OHH", [(1, 1, 1), (2, 1, 1), (1, 2, 1)])
    last = box("HOH", [(1, 2.3, 1), (1, 1, 1.1), (2.2, 1, 1)])
    matched = match_final(first, last)
    assert matched.symbols == first.symbols
    np.testing.assert_allclose(matched.positions, [(1, 1, 1.1), (2.2, 1, 1), (1, 2.3, 1)])
    assert matched.provenance["params"]["order"] == [1, 2, 0]


def test_atoms_move_to_the_nearest_periodic_image() -> None:
    first = box("H", [(7.8, 1, 1)])
    matched = match_final(first, box("H", [(0.3, 1, 1)]))
    np.testing.assert_allclose(matched.positions, [(8.3, 1, 1)])


def test_not_across_a_direction_without_periodicity() -> None:
    first, last = (
        Structure.from_ase(Atoms("H", [(1, 1, z)], cell=[8] * 3, pbc=(True, True, False)))
        for z in (7.8, 0.3)
    )
    np.testing.assert_allclose(match_final(first, last).positions, last.positions)


def test_keep_order_lets_equal_atoms_swap() -> None:
    first = box("HH", [(1, 1, 1), (3, 1, 1)])
    last = box("HH", [(3, 1, 1), (1, 1, 1)])
    np.testing.assert_allclose(match_final(first, last).positions, first.positions)
    np.testing.assert_allclose(match_final(first, last, keep_order=True).positions, last.positions)


def test_the_initial_end_gives_labels_moments_and_constraints() -> None:
    first = box("FeFe", [(1, 1, 1), (3, 1, 1)]).with_kinds(["Fe1", "Fe2"]).with_magmoms([1, -1])
    first = first.with_fixed([[True] * 3, [False] * 3])
    matched = match_final(first, box("FeFe", [(1, 1, 1), (3.5, 1, 1)]))
    assert matched.kinds == ("Fe1", "Fe2")
    assert list(matched.magmoms) == [1, -1]
    assert matched.fixed.tolist() == first.fixed.tolist()


@pytest.mark.parametrize(
    ("last", "keep_order", "message"),
    [
        (box("HO", [(1, 1, 1), (2, 1, 1)]), False, "same atoms"),
        (box("HH", [(1, 1, 1), (2, 1, 1)], size=8.1), False, "different cells"),
    ],
)
def test_ends_that_no_path_joins(last, keep_order, message) -> None:
    with pytest.raises(StructureError, match=message):
        match_final(box("HH", [(1, 1, 1), (2, 1, 1)]), last, keep_order)


def test_keep_order_needs_the_same_order() -> None:
    first, last = box("HO", [(1, 1, 1), (2, 1, 1)]), box("OH", [(2, 1, 1), (1, 1, 1)])
    with pytest.raises(StructureError, match="same order"):
        match_final(first, last, keep_order=True)
    assert match_final(first, last).symbols == ["H", "O"]


def test_idpp_keeps_atoms_apart_where_a_line_does_not() -> None:
    # an atom passes another one that stays: the straight line runs through it
    first = box("HeNe", [(2, 4.05, 4), (4, 4, 4)])
    last = box("HeNe", [(6, 4.05, 4), (4, 4, 4)])
    line = interpolate(first, last, 7, "linear")
    guess = interpolate(first, last, 7, "idpp")
    np.testing.assert_allclose(line[3, 0], (4, 4.05, 4))
    assert closest_contact(first, line)[0] == 3
    assert closest_contact(first, line)[1] < 0.1
    assert closest_contact(first, guess)[1] > 0.6
    for path in (line, guess):
        np.testing.assert_allclose(path[0], first.positions)
        np.testing.assert_allclose(path[-1], last.positions)


def test_images_are_evenly_spaced_and_fixed_coordinates_stay() -> None:
    def slab(site):
        atoms = fcc111("Pt", (2, 2, 3), vacuum=6)
        atoms.pbc = True
        add_adsorbate(atoms, "O", 1.2, site)
        return Structure.from_ase(atoms)

    first = slab("fcc")
    fixed = np.zeros((first.nat, 3), bool)
    fixed[:4] = True
    first = first.with_fixed(fixed)
    path = interpolate(first, match_final(first, slab("hcp")), 6)
    steps = np.linalg.norm(np.diff(path, axis=0).reshape(5, -1), axis=1)
    np.testing.assert_allclose(steps, steps[0], rtol=0.05)
    np.testing.assert_allclose(path[:, :4], np.broadcast_to(first.positions[:4], (6, 4, 3)))


def test_the_guess_is_a_copy() -> None:
    first, last = box("HeNe", [(2, 4, 4), (4, 4, 4)]), box("HeNe", [(2, 5, 4), (4, 4, 4)])
    interpolate(first, last, 5)[:] = 0
    assert interpolate(first, last, 5)[0, 0, 0] == 2
