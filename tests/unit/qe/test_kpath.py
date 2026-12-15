# SPDX-License-Identifier: GPL-3.0-or-later
"""High-symmetry k-paths on the user's cell (ASE's bandpath): labels and points compared with ASE,
point counts from the density, pw.x's crystal_b expansion, distances and ticks."""

import math

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, fcc111

from pwgui.core.qe.kpath import (
    DEFAULT_PATH_DENSITY,
    KPath,
    KPathError,
    kpath,
    kpath_issues,
    pretty_label,
)
from pwgui.core.structure.model import Structure


def si() -> Structure:
    return Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")


def ase_cartesian(atoms: Atoms, pbc=True) -> dict[str, np.ndarray]:
    """ASE's special points in Cartesian Å⁻¹ (with 2π, as PWGui's k-spacing)."""
    bp = atoms.cell.bandpath(npoints=0, pbc=pbc)
    icell = atoms.cell.reciprocal()
    return {k: 2 * math.pi * np.asarray(v) @ icell for k, v in bp.special_points.items()}


@pytest.mark.parametrize(
    ("atoms", "segments", "lattice"),
    [
        (bulk("Si", "diamond", a=5.431), "GXWKGLUWLK,UX", "FCC"),
        (bulk("Si", "diamond", a=5.431, cubic=True), "GXMGRX,MR", "CUB"),
        (bulk("Fe", "bcc", a=2.87), "GHNGPH,PN", "BCC"),
        (bulk("Mg", "hcp", a=3.21, c=5.21), "GMKGALHA,LM,KH", "HEX"),
        (bulk("Sn", "bct", a=5.83, c=3.18), "GXMGZPNZ1M,XP", "BCT"),
    ],
)
def test_paths_match_ase(atoms, segments, lattice) -> None:
    path = kpath(Structure.from_ase(atoms))
    assert ",".join("".join(seg) for seg in path.segments) == segments
    assert path.lattice == lattice
    expected = ase_cartesian(atoms)
    for label, frac in path.special_points.items():
        assert np.allclose(path.cartesian(frac), expected[label], atol=1e-8), label


def test_rotated_cell_keeps_the_path_on_the_cell() -> None:
    from scipy.spatial.transform import Rotation

    atoms = bulk("Si", "diamond", a=5.431)
    rot = Rotation.from_euler("zyx", [20, 30, 40], degrees=True).as_matrix()
    turned = atoms.copy()
    turned.set_cell(atoms.cell.array @ rot.T, scale_atoms=True)
    a, b = kpath(Structure.from_ase(atoms)), kpath(Structure.from_ase(turned))
    assert a.segments == b.segments
    for label in a.special_points:
        assert np.allclose(a.special_points[label], b.special_points[label])
        assert np.allclose(
            rot @ a.cartesian(a.special_points[label]), b.cartesian(b.special_points[label])
        )
    assert np.allclose(
        b.special_points["X"], ase_cartesian(turned)["X"] @ turned.cell.array.T / (2 * math.pi)
    )


def test_slab_path_stays_in_the_plane() -> None:
    atoms = fcc111("Al", size=(1, 1, 3), vacuum=5.0)
    slab = Structure.from_ase(atoms)
    assert list(slab.pbc) == [True, True, False]
    path = kpath(slab)
    assert path.lattice == "HEX2D"
    assert np.allclose(path.kpoints()[:, 2], 0.0)
    expected = ase_cartesian(atoms, pbc=[True, True, False])
    for label, frac in path.special_points.items():
        assert np.allclose(path.cartesian(frac), expected[label]), label


def test_molecule_has_no_band_structure() -> None:
    molecule = Structure.from_ase(Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[8, 8, 8]))
    assert list(molecule.pbc) == [False, False, False]
    assert [i.code for i in kpath_issues(molecule)] == ["kpath.not_periodic"]
    assert kpath_issues(si()) == []
    with pytest.raises(KPathError, match="periodic"):
        kpath(molecule)


def test_counts_follow_the_density() -> None:
    path = kpath(si(), density=20.0)
    gx = np.linalg.norm(path.cartesian(path.special_points["X"]))
    assert gx == pytest.approx(2 * math.pi / 5.431)  # Γ–X of FCC: 2π/a
    assert path.counts[0][0] == math.ceil(gx * 20.0)
    denser = kpath(si(), density=40.0)
    assert sum(map(sum, denser.counts)) > 1.9 * sum(map(sum, path.counts))
    assert all(n >= 1 for seg in kpath(si(), density=0.1).counts for n in seg)
    assert kpath(si()).density == DEFAULT_PATH_DENSITY
    with pytest.raises(KPathError, match="density"):
        kpath(si(), density=0.0)


def test_klist_and_its_expansion() -> None:
    """crystal_b: each vertex's weight is its number of points up to the next vertex; segment ends
    get 1, so the next segment starts right after (a break). pw.x adds the last vertex."""
    path = kpath(si(), density=10.0)
    klist = path.to_klist()
    assert klist.path
    assert klist.units == "crystal"
    first, second = path.segments
    assert len(klist.kpts) == len(first) + len(second)
    weights = klist.weights.astype(int).tolist()
    assert weights[: len(first) - 1] == list(path.counts[0])
    assert weights[len(first) - 1] == 1  # K, end of the first segment: jump to U
    assert weights[-1] == 1
    points = path.kpoints()
    assert len(points) == int(klist.weights[:-1].sum()) + 1
    assert np.allclose(points[0], 0.0)
    assert np.allclose(points[-1], path.special_points["X"])
    # the jump K → U: consecutive points, the second one is U
    k_index = sum(path.counts[0])
    assert np.allclose(points[k_index], path.special_points["K"])
    assert np.allclose(points[k_index + 1], path.special_points["U"])


def test_distances_and_ticks() -> None:
    path = kpath(si(), density=10.0)
    x = path.distances()
    assert len(x) == len(path.kpoints())
    assert x[0] == 0.0
    assert np.all(np.diff(x) >= -1e-12)
    k_index = sum(path.counts[0])
    assert x[k_index + 1] == pytest.approx(x[k_index])  # no distance across a break
    ticks = path.ticks()
    labels = [label for _, label in ticks]
    assert labels == ["Γ", "X", "W", "K", "Γ", "L", "U", "W", "L", "K|U", "X"]
    gx = np.linalg.norm(path.cartesian(path.special_points["X"]))
    assert ticks[1][0] == pytest.approx(gx)
    assert ticks[-1][0] == pytest.approx(x[-1])


def test_custom_path() -> None:
    path = kpath(si(), path="GXL")
    assert path.segments == (("G", "X", "L"),)
    split = kpath(si(), path="GX,LG")
    assert split.segments == (("G", "X"), ("L", "G"))
    with pytest.raises(KPathError, match="Q") as err:
        kpath(si(), path="GQ")
    assert "G, K, L, U, W, X" in str(err.value)
    with pytest.raises(KPathError, match="two points"):
        kpath(si(), path="G")


def test_serialization_round_trip() -> None:
    path = kpath(si(), density=15.0)
    data = path.to_dict()
    assert data["format"] == 1
    again = KPath.from_dict(data)
    assert again.segments == path.segments
    assert again.counts == path.counts
    assert np.allclose(again.kpoints(), path.kpoints())
    assert np.allclose(again.distances(), path.distances())


@pytest.mark.parametrize(
    ("label", "pretty"), [("G", "Γ"), ("X", "X"), ("Z1", "Z₁"), ("S0", "S₀"), ("K|U", "K|U")]
)
def test_pretty_labels(label, pretty) -> None:
    assert pretty_label(label) == pretty
