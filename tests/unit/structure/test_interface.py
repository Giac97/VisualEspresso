# SPDX-License-Identifier: GPL-3.0-or-later
"""Interfaces (M7 WP6), against lattice matches known from arithmetic and the literature."""

import dataclasses
import math

import numpy as np
import pytest
from ase.build import fcc100, fcc110, fcc111, graphene, mx2

from pwgui.core.structure.interface import (
    InterfaceSpec,
    build_interface,
    find_matches,
    interface_issues,
)
from pwgui.core.structure.model import Structure
from pwgui.errors import StructureError


def sheet(a: float, vacuum: float = 8.0) -> Structure:
    return Structure.from_ase(graphene(a=a, vacuum=vacuum), label=f"C {a}")


GRAPHENE = sheet(2.46)
MOS2 = Structure.from_ase(mx2("MoS2", a=3.16, thickness=3.17, vacuum=8.0), label="MoS2")
PT = Structure.from_ase(fcc111("Pt", (1, 1, 3), a=3.97, vacuum=7.5), label="Pt(111)")
PT110 = Structure.from_ase(fcc110("Pt", (1, 1, 3), a=3.97, vacuum=7.5), label="Pt(110)")
AU100 = Structure.from_ase(fcc100("Au", (1, 1, 3), a=4.08, vacuum=7.5), label="Au(100)")


def codes(issues) -> list[str]:
    return [i.code for i in issues]


def closest(s: Structure, n_low: int) -> float:
    """Shortest distance between the two slabs' atoms."""
    d = s.to_ase().get_all_distances(mic=True)
    return float(d[:n_low, n_low:].min())


def in_plane(s: Structure) -> tuple[float, float]:
    a, b = s.cell[0, :2], s.cell[1, :2]
    return float(np.linalg.norm(a)), float(np.linalg.norm(b))


# ------------------------------------------------------------------ matches
def test_equal_lattices() -> None:
    first = find_matches(GRAPHENE, GRAPHENE, 60, 0.01)[0]
    assert abs(np.linalg.det(first.substrate)) == 1
    assert first.strain == pytest.approx(0, abs=1e-9)
    assert first.twist == pytest.approx(0, abs=1e-6)
    assert first.nat == 4


def test_twisted_bilayer_graphene() -> None:
    """The commensurate cells of two graphene sheets: cos θ = (n² + 4nm + m²) / 2(n² + nm + m²)."""
    found = find_matches(GRAPHENE, GRAPHENE, 5.25 * 20, 1e-6)
    got = {(round(m.area / 5.2408), round(m.twist, 1)) for m in found}
    known = set()
    for m, n in [(1, 2), (1, 3), (2, 3)]:
        cos = (n * n + 4 * n * m + m * m) / (2 * (n * n + n * m + m * m))
        theta = math.degrees(math.acos(cos))
        size = (n * n + n * m + m * m) // (3 if (n - m) % 3 == 0 else 1)
        known.add((size, round(theta, 1)))
    assert (7, 21.8) in known
    for size, theta in known:
        assert any(s == size and t in (theta, round(60 - theta, 1)) for s, t in got), (size, theta)
    assert {s for s, _ in got} == {1, 7, 13, 19}
    assert all(m.nat == 4 * round(m.area / 5.2408) for m in found)


def test_graphene_on_mos2() -> None:
    """5 × 5 graphene on 4 × 4 MoS₂: 12.64 against 12.30 Å."""
    found = find_matches(MOS2, GRAPHENE, 150, 0.03)
    aligned = [m for m in found if m.twist < 0.01]
    best = aligned[0]
    assert round(best.area / (3.16**2 * math.sqrt(3) / 2)) == 16
    assert best.strain == pytest.approx(12.64 / 12.30 - 1, abs=1e-6)
    assert best.nat == 16 * 3 + 25 * 2
    assert found == sorted(found, key=lambda m: m.area)
    assert all(m.strain <= 0.03 + 1e-9 for m in found)


def test_square_on_hexagonal_has_two_strains() -> None:
    found = find_matches(PT, AU100, 120, 0.05)
    assert found
    assert any(abs(m.strains[0] - m.strains[1]) > 0.005 for m in found)


@pytest.mark.parametrize(
    ("pair", "strain"), [((MOS2, GRAPHENE), 0.04), ((PT, GRAPHENE), 0.04), ((PT110, AU100), 0.09)]
)
def test_matches_against_brute_force(pair, strain) -> None:
    """Every supercell pair of a plain search over integer vectors is in the list, or is a
    multiple or an equivalent of one that is; none of the list is missing there."""
    from pwgui.core.structure.interface import _plate

    limit = 45.0
    b, f = (_plate(s).basis for s in pair)
    found = find_matches(*pair, limit, strain)
    span = range(-5, 6)
    vectors = np.array([(i, j) for i in span for j in span if (i, j) != (0, 0)])

    def cells(basis, area):
        u = vectors @ basis
        det = u[:, None, 0] * u[None, :, 1] - u[:, None, 1] * u[None, :, 0]
        i, j = np.nonzero((det > 0.1) & (det < area * 1.0001))
        long = np.maximum(np.linalg.norm(u[i], axis=1), np.linalg.norm(u[j], axis=1))
        keep = long < 8.6
        return np.stack([u[i[keep]], u[j[keep]]], axis=1)

    own, other = cells(b, limit), cells(f, limit * (1 + strain) ** 2)
    seen = set()
    for s in own:
        d = np.linalg.inv(other) @ s
        stretch = np.sort(np.linalg.svd(d, compute_uv=False), axis=1) - 1
        good = np.abs(stretch).max(axis=1) <= strain
        seen |= {tuple(x) for x in np.round(stretch[good], 4)}
    mine = np.array([m.strains for m in found])
    assert len(seen) > 0
    for x in seen:
        assert np.abs(mine - x).max(axis=1).min() < 2e-4, x
    for m in found:
        ends = np.vstack([np.array(m.substrate) @ b, np.array(m.film) @ f])
        if np.linalg.norm(ends, axis=1).max() < 8.5:  # within the plain search's reach
            assert min(np.abs(np.array(x) - m.strains).max() for x in seen) < 2e-4


# ------------------------------------------------------------------ building
def test_build_graphene_on_mos2() -> None:
    spec = InterfaceSpec(distance=3.4, vacuum=15)
    matches = find_matches(MOS2, GRAPHENE)
    match = next(m for m in matches if m.twist < 0.01)
    spec = dataclasses.replace(spec, match=match.index)
    s = build_interface(MOS2, GRAPHENE, spec)
    n = 48
    assert s.nat == match.nat == 98
    assert s.formula == "C50Mo16S32"
    assert in_plane(s) == pytest.approx((12.64, 12.64))
    z = s.positions[:, 2]
    assert z[n:].min() - z[:n].max() == pytest.approx(3.4)
    assert s.cell[2, 2] == pytest.approx(3.17 + 3.4 + 15)
    assert z.min() == pytest.approx(7.5)
    # each sheet keeps its own neighbours: C–C bonds stretched by the strain, Mo–S as before
    d = s.to_ase().get_all_distances(mic=True)
    np.fill_diagonal(d, 99)
    assert d[n:, n:].min(axis=1) == pytest.approx(np.full(50, 2.46 / 3**0.5 * 12.64 / 12.30))
    mo = [i for i, x in enumerate(s.symbols) if x == "Mo"]
    sulphur = [i for i, x in enumerate(s.symbols) if x == "S"]
    bond = math.hypot(3.16 / 3**0.5, 3.17 / 2)
    assert np.sort(d[np.ix_(mo, sulphur)], axis=1)[:, :6] == pytest.approx(np.full((16, 6), bond))
    assert s.provenance["parent"] == MOS2.id
    assert s.provenance["params"]["film"] == GRAPHENE.id
    assert s.provenance["op"] == "interface"


@pytest.mark.parametrize(
    ("strained", "length"), [("film", 12.64), ("substrate", 12.30), ("both", 12.47)]
)
def test_who_takes_the_strain(strained, length) -> None:
    matches = find_matches(MOS2, GRAPHENE)
    index = next(m.index for m in matches if m.twist < 0.01)
    spec = InterfaceSpec(index, strained=strained, distance=3.4)
    assert in_plane(build_interface(MOS2, GRAPHENE, spec, matches)) == pytest.approx(
        (length, length)
    )


def test_twisted_cells_keep_both_lattices() -> None:
    """In every match, the atoms have the neighbours that they have in their own slab."""
    matches = find_matches(PT, GRAPHENE, 60, 0.03)
    assert len({round(m.twist, 1) for m in matches}) > 1
    for m in matches:
        s = build_interface(PT, GRAPHENE, InterfaceSpec(m.index, 60, distance=3.0), matches)
        n = s.symbols.index("C")
        assert s.nat == m.nat
        d = s.to_ase().repeat((3, 3, 1)).get_all_distances(mic=True)
        np.fill_diagonal(d, 99)
        first = d[: s.nat].min(axis=1)
        assert first[:n] == pytest.approx(np.full(n, 3.97 / 2**0.5))
        assert np.abs(first[n:] / (2.46 / 3**0.5) - 1).max() <= m.strain + 1e-6


def test_automatic_distance_is_covalent_contact() -> None:
    from ase.data import covalent_radii

    s = build_interface(PT, AU100, InterfaceSpec(max_area=120, max_strain=0.05))
    n = s.symbols.index("Au")
    assert closest(s, n) == pytest.approx(covalent_radii[78] + covalent_radii[79], abs=1e-6)


def test_shift_changes_the_registry_only() -> None:
    film = PT
    top = build_interface(PT, film, InterfaceSpec(distance=2.3))
    moved = build_interface(PT, film, InterfaceSpec(distance=2.3, shift=(1 / 3, 1 / 3)))
    whole = build_interface(PT, film, InterfaceSpec(distance=2.3, shift=(1.0, 0.0)))
    assert np.allclose(top.positions[:3], moved.positions[:3])
    assert not np.allclose(top.positions[3:], moved.positions[3:])
    third = build_interface(PT, film, InterfaceSpec(distance=2.3, shift=(2 / 3, 2 / 3)))
    apart = sorted(closest(s, 3) for s in (top, moved, third))
    hollow = math.hypot(2.3, 3.97 / 6**0.5)
    assert apart == pytest.approx([2.3, hollow, hollow])  # on top, and the two hollows
    assert closest(top, 3) == pytest.approx(closest(whole, 3))


def test_flip_turns_the_film_over() -> None:
    """Janus-like film: the other side faces the substrate."""
    film = MOS2.with_element([2], "Se")
    z = film.positions[:, 2]
    lower = film.symbols[int(np.argmin(z))]
    upper = film.symbols[int(np.argmax(z))]
    for flip, facing in ((False, lower), (True, upper)):
        s = build_interface(MOS2, film, InterfaceSpec(distance=3.0, flip=flip))
        above = [i for i in range(3, s.nat)]
        assert s.symbols[min(above, key=lambda i: s.positions[i, 2])] == facing


def test_superlattice_touches_on_both_sides() -> None:
    s = build_interface(PT, AU100, InterfaceSpec(max_strain=0.05, superlattice=True))
    n = s.symbols.index("Au")
    z = s.positions[:, 2]
    gap = z[n:].min() - z[:n].max()
    assert s.cell[2, 2] - (z.max() - z.min()) == pytest.approx(gap, abs=1.0)
    fixed = build_interface(
        PT, AU100, InterfaceSpec(max_strain=0.05, superlattice=True, distance=2.5)
    )
    z = fixed.positions[:, 2]
    assert fixed.cell[2, 2] - (z.max() - z.min()) == pytest.approx(2.5)


def test_a_layer_across_the_cell_boundary() -> None:
    ase = MOS2.to_ase()
    ase.pbc = True
    ase.positions[:, 2] -= ase.positions[:, 2].mean()
    ase.wrap()
    split = Structure.from_ase(ase, label="MoS2")
    assert np.ptp(split.positions[:, 2]) > 10
    a = build_interface(PT, split, InterfaceSpec(distance=3.0))
    b = build_interface(PT, MOS2, InterfaceSpec(distance=3.0))
    assert a.cell[2, 2] == pytest.approx(b.cell[2, 2])
    assert np.ptp(a.positions[:, 2]) == pytest.approx(np.ptp(b.positions[:, 2]))


def test_moments_and_fixed_atoms() -> None:
    low = PT.with_fixed([[True] * 3, [False] * 3, [False] * 3]).with_magmoms([0.0, 0.0, 0.0])
    high = PT.with_fixed([[True] * 3] * 3).with_magmoms([1.0, 1.0, 1.0])
    s = build_interface(low, high, InterfaceSpec(distance=2.3))
    assert s.fixed is not None
    assert s.fixed.any(axis=1).tolist() == [True] + [False] * 5
    assert s.kinds == ("Pt1",) * 3 + ("Pt2",) * 3
    assert build_interface(low, PT, InterfaceSpec(distance=2.3)).kinds == ("Pt",) * 6


def test_the_result_is_reproducible() -> None:
    spec = InterfaceSpec(match=1)
    assert build_interface(MOS2, GRAPHENE, spec).id == build_interface(MOS2, GRAPHENE, spec).id


def test_two_halves_make_the_whole_slab() -> None:
    """Three layers on three, one bulk step further, are six layers of the crystal."""
    step = 3.97 / 3**0.5
    whole = Structure.from_ase(fcc111("Pt", (1, 1, 6), a=3.97, vacuum=7.5))

    def distances(s: Structure) -> np.ndarray:
        d = s.to_ase().repeat((4, 4, 1)).get_all_distances(mic=True)
        return np.sort(np.sort(d, axis=1)[:, :40], axis=0)

    same = [
        np.allclose(
            distances(build_interface(PT, PT, InterfaceSpec(distance=step, shift=(x, x)))),
            distances(whole),
            atol=1e-6,
        )
        for x in (0.0, 1 / 3, 2 / 3)
    ]
    assert same.count(True) == 1  # the others: a stacking fault, and atoms on top of atoms


def test_a_pwscf_input_can_be_made_of_it() -> None:
    from pwgui.core.qe.options import CalcOptions, build_pw
    from pwgui.core.qe.pseudos import PseudoLibrary
    from pwgui.core.qe.validate import has_errors

    from ...conftest import DATA

    library = PseudoLibrary([DATA / "pseudos"])
    library.refresh()
    s = build_interface(
        Structure.from_ase(graphene("CC", a=2.5, vacuum=8), label="a").with_element([0, 1], "Si"),
        Structure.from_ase(graphene("CC", a=2.46, vacuum=8), label="b").with_element([0, 1], "Si"),
        InterfaceSpec(distance=3.4),
    )
    calc = build_pw(s, {"Si": library.choose("Si")}, CalcOptions())
    assert not has_errors(calc.validate())


# ------------------------------------------------------------------ checks
def test_a_good_interface_has_no_complaints() -> None:
    assert codes(interface_issues(MOS2, GRAPHENE, InterfaceSpec(distance=3.4))) == []
    assert codes(interface_issues(MOS2, GRAPHENE, InterfaceSpec())) == ["interface.contact"]


@pytest.mark.parametrize(
    ("changes", "code"),
    [
        ({"max_area": 0.0}, "interface.max_area"),
        ({"max_area": 5000.0}, "interface.max_area"),
        ({"max_strain": 0.5}, "interface.max_strain"),
        ({"strained": "none"}, "interface.strained"),
        ({"max_area": 20.0, "max_strain": 0.001}, "interface.no_match"),
        ({"match": 10_000}, "interface.match"),
        ({"distance": -1.0}, "interface.distance"),
        ({"vacuum": 0.0}, "interface.vacuum"),
    ],
)
def test_errors(changes, code) -> None:
    spec = InterfaceSpec(**{"distance": 3.4, **changes})
    assert code in codes(interface_issues(MOS2, GRAPHENE, spec))
    with pytest.raises(StructureError):
        build_interface(MOS2, GRAPHENE, spec)


def test_a_bulk_crystal_is_no_slab() -> None:
    bulk = Structure.from_ase(fcc111("Pt", (1, 1, 3), a=3.97, periodic=True, vacuum=None))
    spec = InterfaceSpec()
    found = interface_issues(MOS2, bulk, spec)
    assert codes(found) == ["interface.not_slab"]
    assert found[0].where == "film"
    assert interface_issues(bulk, MOS2, spec)[0].where == "substrate"


def test_warnings() -> None:
    def found(spec: InterfaceSpec) -> list[str]:
        return codes(interface_issues(MOS2, GRAPHENE, spec))

    assert "interface.thin_vacuum" in found(InterfaceSpec(distance=3.4, vacuum=5))
    assert "interface.too_close" in found(InterfaceSpec(distance=0.6))
    wide = find_matches(MOS2, GRAPHENE, 150, 0.1)
    index = next(m.index for m in wide if m.strain > 0.05)
    spec = InterfaceSpec(index, max_strain=0.1, distance=3.4)
    assert "interface.strain" in found(spec)
    thick = Structure.from_ase(fcc111("Pt", (3, 3, 12), a=3.97, vacuum=7.5))
    large = InterfaceSpec(distance=3.4, max_area=700, max_strain=0.05)
    matches = find_matches(thick, thick, 700, 0.01)
    big = next(m for m in matches if m.nat > 500)
    spec = dataclasses.replace(large, match=big.index)
    assert "interface.large" in codes(interface_issues(thick, thick, spec, matches))
