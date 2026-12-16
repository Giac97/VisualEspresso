# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pytest
from ase.build import bulk

from pwgui.core.structure.build import (
    CrystalSite,
    CrystalSpec,
    build_crystal,
    cell_parameters,
    conventional_cell,
    crystal_issues,
    free_parameters,
    primitive_cell,
    provenance_params,
    site_list,
    spacegroup_number,
    standardize_issues,
    supercell,
    supercell_issues,
)
from pwgui.core.structure.model import Structure
from pwgui.core.structure.symmetry import symmetry_info
from pwgui.errors import StructureError


def codes(issues) -> list[str]:
    return [i.code for i in issues]


def sorted_distances(s: Structure) -> np.ndarray:
    from ase.geometry import get_distances

    _, d = get_distances(s.positions, cell=s.cell, pbc=True)
    return np.sort(d[np.triu_indices(s.nat, 1)])


ROCKSALT = CrystalSpec(225, site_list([("Na", 0, 0, 0), ("Cl", 0.5, 0.5, 0.5)]), {"a": 5.64})
WURTZITE = CrystalSpec(
    "P6_3mc",
    site_list([("Zn", 1 / 3, 2 / 3, 0), ("O", 1 / 3, 2 / 3, 0.382)]),
    {"a": 3.25, "c": 5.21},
)


@pytest.mark.parametrize(
    ("given", "number"),
    [(225, 225), ("225", 225), ("Fm-3m", 225), ("F m -3 m", 225), ("P6_3mc", 186),
     ("P63mc", 186), ("P 63 m c", 186), ("R-3m", 166)],
)  # fmt: skip
def test_space_group_by_number_or_symbol(given, number) -> None:
    assert spacegroup_number(given) == number


@pytest.mark.parametrize("given", [0, 231, "Xyz", "Fm3m"])
def test_unknown_space_groups(given) -> None:
    with pytest.raises(StructureError, match=r"1 to 230|Hermann"):
        spacegroup_number(given)


def test_free_parameters_follow_the_crystal_system() -> None:
    assert free_parameters(225) == ("a",)
    assert free_parameters("P6_3mc") == ("a", "c")
    assert free_parameters(14) == ("a", "b", "c", "beta")
    assert free_parameters(1) == ("a", "b", "c", "alpha", "beta", "gamma")
    assert cell_parameters(186, {"a": 3.0, "c": 5.0}) == (3.0, 3.0, 5.0, 90.0, 90.0, 120.0)
    assert cell_parameters(225, {"a": 4.0, "c": 9.0}) == (4.0, 4.0, 4.0, 90.0, 90.0, 90.0)


def test_rock_salt_matches_ase() -> None:
    s = build_crystal(ROCKSALT)
    ref = Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64, cubic=True))
    assert (s.nat, s.formula) == (8, ref.formula)
    assert s.volume == pytest.approx(ref.volume)
    assert sorted_distances(s) == pytest.approx(sorted_distances(ref))
    assert symmetry_info(s).number == 225
    assert s.label == "NaCl (Fm-3m)"


def test_wurtzite_matches_ase() -> None:
    s = build_crystal(WURTZITE)
    ref = Structure.from_ase(bulk("ZnO", "wurtzite", a=3.25, c=5.21, u=0.382))
    assert s.nat == 4
    assert s.volume == pytest.approx(ref.volume)
    assert sorted_distances(s) == pytest.approx(sorted_distances(ref), abs=1e-6)
    assert symmetry_info(s).number == 186


def test_kinds_and_moments_follow_their_sites() -> None:
    spec = CrystalSpec(
        221,
        (
            CrystalSite("Fe", (0, 0, 0), kind="Fe1", moment=2.0),
            CrystalSite("Fe", (0.5, 0.5, 0.5), kind="Fe2", moment=-2.0),
        ),
        {"a": 2.87},
    )
    s = build_crystal(spec)
    assert s.kinds == ("Fe1", "Fe2")
    assert list(s.magmoms) == [2.0, -2.0]


def test_provenance_rebuilds_the_crystal() -> None:
    s = build_crystal(WURTZITE)
    params = provenance_params(s)
    assert s.provenance["op"] == "crystal"
    assert params["spacegroup"] == 186
    rebuilt = build_crystal(
        CrystalSpec(
            params["spacegroup"],
            tuple(CrystalSite(d["element"], tuple(d["position"])) for d in params["sites"]),
            params["lattice"],
        )
    )
    assert rebuilt.id == s.id


@pytest.mark.parametrize(
    ("spec", "code"),
    [
        (CrystalSpec(225, site_list([("Na", 0, 0, 0), ("Na", 0.5, 0.5, 0)]), {"a": 5.6}),
         "build.equivalent_sites"),
        (CrystalSpec(225, site_list([("Na", 0, 0, 0), ("Cl", 0.05, 0, 0)]), {"a": 5.6}),
         "build.overlap"),
        (CrystalSpec(186, WURTZITE.sites, {"a": 3.25}), "build.lattice"),
        (CrystalSpec(225, site_list([("Xx", 0, 0, 0)]), {"a": 5.6}), "build.element"),
        (CrystalSpec(225, (), {"a": 5.6}), "build.no_sites"),
        (CrystalSpec(225, ROCKSALT.sites, {"a": -1.0}), "build.lattice"),
        (CrystalSpec(1, site_list([("H", 0, 0, 0)]),
                     {"a": 3, "b": 3, "c": 3, "alpha": 60, "beta": 60, "gamma": 120}),
         "build.lattice"),
        (CrystalSpec("Fm3m", ROCKSALT.sites, {"a": 5.6}), "build.spacegroup"),
        (CrystalSpec(225, (CrystalSite("Na", (0, 0, 0), kind="Cl1"),), {"a": 5.6}), "build.kind"),
    ],
)  # fmt: skip
def test_crystal_errors(spec, code) -> None:
    issues = crystal_issues(spec)
    assert code in codes(issues)
    assert all(i.level == "error" for i in issues if i.code == code)
    with pytest.raises(StructureError):
        build_crystal(spec)


def test_valid_crystals_have_no_issues() -> None:
    assert crystal_issues(ROCKSALT) == []
    assert crystal_issues(WURTZITE) == []


def magnetic_silicon() -> Structure:
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431))
    return Structure(
        cell=s.cell,
        positions=s.positions,
        numbers=s.numbers,
        kinds=("Si1", "Si2"),
        magmoms=[1.0, -1.0],
        fixed=[[True, True, True], [False, False, False]],
    )


def test_supercell_carries_per_atom_data() -> None:
    s = magnetic_silicon()
    big = supercell(s, [2, 2, 1])
    assert big.nat == 8
    assert big.volume == pytest.approx(4 * s.volume)
    assert big.cell == pytest.approx(np.diag([2, 2, 1]) @ s.cell)
    assert sorted(big.kinds) == ["Si1"] * 4 + ["Si2"] * 4
    for kind, moment, fixed in zip(big.kinds, big.magmoms, big.fixed, strict=True):
        assert moment == (1.0 if kind == "Si1" else -1.0)
        assert fixed.all() == (kind == "Si1")
    assert big.provenance["parent"] == s.id
    assert big.provenance["op"] == "supercell"
    assert provenance_params(big)["matrix"] == [[2, 0, 0], [0, 2, 0], [0, 0, 1]]


def test_fcc_primitive_to_cube() -> None:
    al = Structure.from_ase(bulk("Al", "fcc", a=4.05))
    cube = supercell(al, [[-1, 1, 1], [1, -1, 1], [1, 1, -1]])
    assert cube.nat == 4
    assert cube.cellpar() == pytest.approx((4.05, 4.05, 4.05, 90, 90, 90))


@pytest.mark.parametrize(
    ("matrix", "code", "level"),
    [
        ([1, 1, 0], "build.matrix", "error"),
        ([[1, 0, 0], [0, 1, 0], [0, 0, -1]], "build.matrix", "error"),
        ([1.5, 1, 1], "build.matrix", "error"),
        ([1, 2], "build.matrix", "error"),
        ([10, 10, 11], "build.large", "warning"),
    ],
)
def test_supercell_issues(matrix, code, level) -> None:
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431))
    [issue] = supercell_issues(s, matrix)
    assert (issue.code, issue.level) == (code, level)
    if level == "error":
        with pytest.raises(StructureError):
            supercell(s, matrix)


def test_supercell_without_issues() -> None:
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431))
    assert supercell_issues(s, [2, 2, 2]) == []


def test_primitive_and_conventional_round_trip() -> None:
    si = Structure.from_ase(bulk("Si", "diamond", a=5.431))
    conv = conventional_cell(si)
    assert conv.nat == 8
    assert conv.cellpar() == pytest.approx((5.431, 5.431, 5.431, 90, 90, 90))
    prim = primitive_cell(conv)
    assert prim.nat == 2
    assert prim.volume == pytest.approx(si.volume)
    assert symmetry_info(prim).number == 227
    assert provenance_params(prim) == {"symprec": 1e-5}
    assert prim.provenance["parent"] == conv.id


def test_standardize_notes() -> None:
    si = Structure.from_ase(bulk("Si", "diamond", a=5.431))
    assert standardize_issues(si) == []
    shaken = si.replace(op="shake", positions=si.positions + np.array([[0, 0, 0], [0.01, 0, 0]]))
    assert codes(standardize_issues(shaken)) == ["build.tolerance"]
    fixed = si.with_fixed([[True] * 3, [False] * 3])
    assert codes(standardize_issues(fixed)) == ["build.constraints_dropped"]


def test_symbols_match_spglib() -> None:
    import spglib

    from pwgui.core.structure.build import spacegroup_symbol

    short: dict[int, str] = {}
    for hall in range(1, 531):
        t = spglib.get_spacegroup_type(hall)
        short.setdefault(t.number, t.international_short)
    assert {n: spacegroup_symbol(n) for n in range(1, 231)} == short
    assert all(spacegroup_number(symbol) == n for n, symbol in short.items())
