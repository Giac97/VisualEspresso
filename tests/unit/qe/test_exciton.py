# SPDX-License-Identifier: GPL-3.0-or-later
"""ypp's inputs and results for one exciton (M6 WP14). Real files: the ``si-exciton`` fixture (ypp
5.3.0)."""

import math

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from pwgui.core.qe import exciton
from pwgui.core.qe.exciton import ExcitonError
from pwgui.core.structure.model import Structure
from pwgui.units import BOHR_ANG


def silicon() -> Structure:
    return Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")


def test_weights_input_keeps_every_pair() -> None:
    lines = exciton.weights_text(7).splitlines()
    assert lines[:3] == ["excitons", "amplitude", 'States= "7 - 7"']
    assert "Weight_treshold= 0.0" in lines


def test_wavefunction_input() -> None:
    s = silicon()
    text = exciton.wavefunction_text(s, 2, (-0.3, 0.2, 0.1), (3, 4, 1), 60.0)
    assert 'States= "2 - 2"' in text
    assert " 3 | 5 | 1 |" in text  # ypp takes odd numbers of cells only
    hole = text.split("% Hole\n")[1].split("|")[:3]
    found = np.array([float(x) for x in hole]) * BOHR_ANG
    assert (found >= 0).all()  # ypp stops at negative coordinates
    shift = (found - [-0.3, 0.2, 0.1]) @ np.linalg.inv(np.asarray(s.cell))
    assert shift == pytest.approx(np.round(shift), abs=1e-5)  # the same place in another cell
    assert text == exciton.wavefunction_text(s, 2, (-0.3, 0.2, 0.1), (3, 4, 1), 60.0)


def test_grid_is_limited() -> None:
    s = silicon()
    assert exciton.cutoff_ry(s, (3, 3, 3), 20.0) == 20.0
    assert exciton.cutoff_ry(s, (3, 3, 3), 90.0) == exciton.CUTOFF_RY
    assert exciton.cutoff_ry(s, (25, 25, 25), 90.0) < exciton.CUTOFF_RY


def test_hole_goes_towards_the_nearest_neighbour() -> None:
    s = silicon()
    hole = np.array(exciton.hole_position(s, 1, 0.5))
    assert np.linalg.norm(hole - s.positions[1]) == pytest.approx(0.5)
    others = (np.array(np.meshgrid(*[[-1, 0, 1]] * 3)).reshape(3, -1).T) @ np.asarray(s.cell)
    distance = np.linalg.norm(s.positions[0] + others - hole, axis=1).min()
    assert distance == pytest.approx(5.431 * math.sqrt(3) / 4 - 0.5, abs=1e-6)  # on a bond
    alone = Structure.from_ase(Atoms("He", positions=[[1, 1, 1]], cell=[5, 5, 5], pbc=False))
    assert exciton.hole_position(alone, 0, 0.5) == (1, 1, 1)
    with pytest.raises(ExcitonError, match="no atom 3"):
        exciton.hole_position(s, 2, 0.5)


def test_real_weights(post_run) -> None:
    path = post_run("si-exciton") / "weights" / "o-weights.exc_qpt1_weights_at_1"
    pairs = exciton.read_weights(path)
    assert pairs.share.sum() == pytest.approx(1.0)  # ypp's sum to the three states averaged
    assert (np.diff(pairs.share) <= 0).all()
    assert set(pairs.valence) == {2, 3, 4}
    assert set(pairs.conduction) == {5, 6, 7}
    assert len(pairs.share) == 4 * 3 * 3  # irreducible k-points, not the 27 of the mesh
    by_k = pairs.by_kpoint()
    # ypp's own sums, relative to the largest
    header = [line.split()[-1] for line in path.read_text().splitlines() if line[:3] == "# :"]
    relative = [float(x) for x in header if x[0].isdigit()][-4:]
    largest = max(by_k.values())
    assert [by_k[k] / largest for k in range(4)] == pytest.approx(relative, abs=1e-3)
    for conduction in (False, True):
        assert sum(pairs.by_band(conduction).values()) == pytest.approx(1.0)


def test_weights_that_are_zero(tmp_path) -> None:
    path = tmp_path / "weights"
    path.write_text("# comment\n 1 2 1 1 1 1 0.0 2.0\n")
    with pytest.raises(ExcitonError, match="zero"):
        exciton.read_weights(path)


def test_real_wavefunction(post_run) -> None:
    path = post_run("si-exciton") / "wave" / "o-wave.exc_qpt1_3d_1.cube"
    wave = exciton.read_wavefunction(path, (3, 3, 3))
    assert wave.cells == (3, 3, 3)
    assert wave.volume.values.max() == 1.0
    assert set(wave.volume.numbers) == {14}  # the hole is not an atom
    assert len(wave.volume.numbers) == 54
    # near the first atom of the central cell, on the grid
    centre = np.asarray(silicon().cell).sum(axis=0)
    offsets = (wave.hole - centre) @ np.linalg.inv(np.asarray(silicon().cell))
    offsets = (offsets - np.round(offsets)) @ np.asarray(silicon().cell)
    assert np.linalg.norm(offsets) == pytest.approx(0.5, abs=0.25)
    assert not wave.node
    assert wave.spread is not None
    assert 0.7 < wave.spread < 1.0  # silicon's excitons are far larger than three cells


def cube(path, sigma_ang, *, mesh=(5, 5, 5), cells=(5, 5, 5), hole=True, scale=1.0):
    """A Gaussian electron around a hole at the centre of a cubic supercell (a = 3 Å), as ypp
    writes it: periodic with the mesh."""
    a, n = 3.0 / BOHR_ANG, 6
    axes = [np.arange(c * n) / n * a for c in cells]
    centre = [(c // 2) * a for c in cells]
    values = np.ones([c * n for c in cells])
    for axis, (x, x0, m) in enumerate(zip(axes, centre, mesh, strict=True)):
        d = x - x0
        d -= np.round(d / (m * a)) * m * a
        shape = [1, 1, 1]
        shape[axis] = -1
        values = values * np.exp(-(d**2) / (2 * (sigma_ang / BOHR_ANG) ** 2)).reshape(shape)
    lines = ["CUBE FILE", "Generated with YPP", f"{1 + hole} 0.0 0.0 0.0"]
    for axis, c in enumerate(cells):
        step = [0.0] * 3
        step[axis] = a / n
        lines.append(f"{c * n} " + " ".join(f"{x:.8f}" for x in step))
    if hole:
        lines.append("-1 -1 " + " ".join(f"{x:.6f}" for x in centre))
    lines.append("2 2 0.0 0.0 0.0")
    lines += [f"{v * scale:.6e}" for v in values.ravel()]
    path.write_text("\n".join([*lines, "#", "# | Cells 5 | 5 | 5"]) + "\n")
    return path


def test_size_of_an_exciton(tmp_path) -> None:
    small = exciton.read_wavefunction(cube(tmp_path / "a", 1.5), (5, 5, 5))
    # the mean of |r| of a Gaussian: 2 sigma sqrt(2/pi)
    assert small.distance_ang == pytest.approx(2 * 1.5 * math.sqrt(2 / math.pi), rel=0.02)
    assert small.spread is not None
    assert small.spread < 0.5
    wide = exciton.read_wavefunction(cube(tmp_path / "b", 50.0), (5, 5, 5))
    assert wide.spread == pytest.approx(1.0, abs=0.01)


def test_even_meshes_are_measured_over_their_period(tmp_path) -> None:
    path = cube(tmp_path / "a", 1.0, mesh=(4, 4, 1), cells=(5, 5, 1))
    wave = exciton.read_wavefunction(path, (4, 4, 1))
    assert wave.cells == (5, 5, 1)
    whole = exciton.read_wavefunction(
        cube(tmp_path / "b", 1.0, mesh=(5, 5, 1), cells=(5, 5, 1)), (5, 5, 1)
    )
    assert wave.distance_ang == pytest.approx(whole.distance_ang, rel=0.01)


def test_one_kpoint_has_no_spread(tmp_path) -> None:
    path = cube(tmp_path / "a", 1.0, mesh=(1, 1, 1), cells=(1, 1, 1))
    assert exciton.read_wavefunction(path, (1, 1, 1)).spread is None


def test_a_hole_where_the_valence_states_vanish(tmp_path) -> None:
    dark = exciton.read_wavefunction(cube(tmp_path / "a", 1.5, scale=1e-7), (5, 5, 5))
    assert dark.node
    assert not exciton.read_wavefunction(cube(tmp_path / "b", 1.5), (5, 5, 5)).node


def test_cubes_that_are_no_wavefunction(tmp_path) -> None:
    with pytest.raises(ExcitonError, match="not an exciton"):
        exciton.read_wavefunction(cube(tmp_path / "a", 1.5, hole=False), (5, 5, 5))
    with pytest.raises(ExcitonError, match="not an exciton"):
        exciton.read_wavefunction(cube(tmp_path / "b", 1.5, scale=0.0), (5, 5, 5))
    (tmp_path / "c").write_text("nothing\n")
    with pytest.raises(ExcitonError):
        exciton.read_wavefunction(tmp_path / "c", (5, 5, 5))
