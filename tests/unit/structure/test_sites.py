# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pytest
from ase.build import add_adsorbate as ase_add_adsorbate
from ase.build import bulk, fcc111

from pwgui.core.structure.build import CrystalSite, CrystalSpec, build_crystal, supercell
from pwgui.core.structure.model import Structure
from pwgui.core.structure.sites import (
    AdsorbateSpec,
    add_adsorbate,
    adsorbate_geometry,
    adsorbate_issues,
    adsorption_sites,
    defect_issues,
    inequivalent_sites,
    slab_frame,
    substitution,
    vacancy,
)
from pwgui.core.structure.surface import SlabSpec, build_slab
from pwgui.errors import StructureError

pytest.importorskip("pymatgen")

PT = Structure.from_ase(bulk("Pt", "fcc", a=3.97))
SI = Structure.from_ase(bulk("Si", "diamond", a=5.431))


def codes(issues) -> list[str]:
    return [i.code for i in issues]


def slab(miller="111", layers=3, vacuum=14.0) -> Structure:
    return build_slab(PT, SlabSpec(miller, layers=layers, vacuum=vacuum))


# ----------------------------------------------------------------------------- defects
def test_inequivalent_sites() -> None:
    [si] = inequivalent_sites(SI)
    assert (si.multiplicity, si.kind) == (2, "Si")
    wurtzite = Structure.from_ase(bulk("ZnO", "wurtzite", a=3.25, c=5.21, u=0.382))
    assert [(o.kind, o.multiplicity, o.wyckoff) for o in inequivalent_sites(wurtzite)] == [
        ("Zn", 2, "b"),
        ("O", 2, "b"),
    ]
    afm = build_crystal(
        CrystalSpec(
            221,
            (
                CrystalSite("Fe", (0, 0, 0), kind="Fe1", moment=2.0),
                CrystalSite("Fe", (0.5, 0.5, 0.5), kind="Fe2", moment=-2.0),
            ),
            {"a": 2.87},
        )
    )
    assert [o.kind for o in inequivalent_sites(afm)] == ["Fe1", "Fe2"]
    assert inequivalent_sites(SI)[0].description == "Si 1 (2 sites, Wyckoff b)"


def test_vacancy_and_substitution() -> None:
    big = supercell(SI, [2, 2, 2])
    v = vacancy(big, 3)
    assert (v.nat, v.provenance["op"], v.provenance["params"]) == (15, "vacancy", {"site": 3})
    assert v.provenance["parent"] == big.id
    assert v.label.endswith("vacancy at Si 4")
    sub = substitution(big, 0, "P")
    assert sub.symbols[0] == "P"
    assert sub.provenance["params"] == {"site": 0, "element": "P"}
    assert sub.label.endswith("P on Si 1")
    with pytest.raises(StructureError, match="already Si"):
        substitution(big, 0, "Si")
    with pytest.raises(StructureError, match="does not exist"):
        vacancy(big, 99)
    with pytest.raises(StructureError, match="only atom"):
        vacancy(Structure.from_ase(bulk("Al", "fcc", a=4.05)), 0)


def test_defects_want_a_large_cell() -> None:
    assert codes(defect_issues(SI)) == ["defect.small_cell"]
    assert defect_issues(supercell(SI, [3, 3, 3])) == []


# ----------------------------------------------------------------------------- sites
@pytest.mark.parametrize(
    ("miller", "expected"),
    [
        ("111", [("top", 1), ("bridge", 3), ("hollow (fcc)", 1), ("hollow (hcp)", 1)]),
        ("100", [("top", 1), ("bridge", 2), ("hollow (4-fold)", 1)]),
        ("110", [("top", 1), ("bridge (2.81 Å)", 1), ("bridge (3.97 Å)", 1),
                 ("hollow (4-fold)", 1)]),
    ],
)  # fmt: skip
def test_sites_of_fcc_surfaces(miller, expected) -> None:
    s = slab(miller, layers=4)
    assert [(x.label, x.multiplicity) for x in adsorption_sites(s)] == expected
    assert [x.label for x in adsorption_sites(s, "bottom")] == [x for x, _ in expected]


def test_multiplicities_in_a_supercell() -> None:
    big = supercell(slab(), [2, 2, 1])
    sites = adsorption_sites(big)
    assert [(x.label, x.multiplicity) for x in sites] == [
        ("top", 4),
        ("bridge", 12),
        ("hollow (fcc)", 4),
        ("hollow (hcp)", 4),
    ]


@pytest.mark.parametrize("name", ["fcc", "hcp", "ontop", "bridge"])
def test_sites_match_ase_on_its_own_slab(name) -> None:
    atoms = fcc111("Pt", (1, 1, 3), a=3.97, vacuum=7.0)
    ours = {"fcc": "hollow (fcc)", "hcp": "hollow (hcp)", "ontop": "top", "bridge": "bridge"}
    [site] = [x for x in adsorption_sites(Structure.from_ase(atoms)) if x.label == ours[name]]
    ase_add_adsorbate(atoms, "O", 1.0, name)
    expected = atoms.positions[-1]
    cell = Structure.from_ase(atoms).cell
    delta = np.linalg.solve(cell.T, np.asarray(site.point) - expected)[:2]
    delta -= np.round(delta)
    if name == "bridge":  # ASE puts one of the three equivalent bridges
        return
    assert delta == pytest.approx([0, 0], abs=1e-6)


def test_not_a_slab() -> None:
    with pytest.raises(StructureError, match="not a slab"):
        slab_frame(PT)
    assert codes(adsorbate_issues(PT, AdsorbateSpec("O"))) == ["adsorbate.not_slab"]


def test_slab_across_the_cell_boundary() -> None:
    s = slab()
    shifted = s.replace(op="shift", positions=s.positions + np.array([0, 0, 0.45 * s.cell[2, 2]]))
    wrapped = shifted.replace(op="wrap", positions=shifted.to_ase().get_positions(wrap=True))
    assert [x.label for x in adsorption_sites(wrapped)] == [x.label for x in adsorption_sites(s)]
    o = add_adsorbate(wrapped, AdsorbateSpec("O", 0))
    d = o.to_ase().get_distances(o.nat - 1, list(range(s.nat)), mic=True)
    assert d.min() == pytest.approx(2.02, abs=1e-3)


# ----------------------------------------------------------------------------- adsorbates
def test_adsorbate_geometries() -> None:
    symbols, positions = adsorbate_geometry("CO")
    assert symbols == ["C", "O"]
    assert positions[0] == pytest.approx([0, 0, 0])
    assert positions[1] == pytest.approx([0, 0, 1.150], abs=1e-3)
    symbols, positions = adsorbate_geometry("H2O")
    assert symbols[0] == "O"
    assert (positions[1:, 2] > 0).all()
    assert adsorbate_geometry("Pt")[0] == ["Pt"]
    with pytest.raises(StructureError, match="Unknown adsorbate"):
        adsorbate_geometry("XYZ")


def test_oxygen_in_the_fcc_hollow() -> None:
    s = supercell(slab(), [2, 2, 1])  # three distinct neighbours, not images of one
    sites = adsorption_sites(s)
    fcc = next(i for i, x in enumerate(sites) if x.label == "hollow (fcc)")
    spec = AdsorbateSpec("O", fcc)
    assert adsorbate_issues(s, spec) == []
    o = add_adsorbate(s, spec)
    assert o.nat == s.nat + 1
    assert o.kinds[-1] == "O"
    assert not o.fixed[-1].any()
    assert o.positions[-1, 2] - s.positions[:, 2].max() == pytest.approx(1.206, abs=1e-3)
    d = o.to_ase().get_distances(o.nat - 1, list(range(s.nat)), mic=True)
    assert np.sort(d)[:3] == pytest.approx([2.02] * 3, abs=1e-3)  # covalent radii
    assert o.label == "Pt(111), 3 layers + O at hollow (fcc)"
    assert o.nat == 13
    assert o.provenance["parent"] == s.id
    assert o.provenance["params"]["site_label"] == "hollow (fcc)"


def test_bottom_side_and_moments() -> None:
    s = slab().with_magmoms([0.5, 0.5, 0.5])
    o = add_adsorbate(s, AdsorbateSpec("H", 0, side="bottom"))
    assert o.positions[-1, 2] < s.positions[:, 2].min()
    assert list(o.magmoms) == [0.5, 0.5, 0.5, 0.0]


def test_rotation_about_the_normal() -> None:
    s = slab()
    straight = add_adsorbate(s, AdsorbateSpec("H2O", 0)).positions[-2:]
    turned = add_adsorbate(s, AdsorbateSpec("H2O", 0, rotation=90)).positions[-2:]
    assert turned[:, 2] == pytest.approx(straight[:, 2])
    assert not np.allclose(turned, straight)


@pytest.mark.parametrize(
    ("spec", "vacuum", "code", "level"),
    [
        (AdsorbateSpec("O", 0, height=0.3), 14.0, "adsorbate.overlap", "error"),
        (AdsorbateSpec("O", 0, height=-1), 14.0, "adsorbate.height", "error"),
        (AdsorbateSpec("O", 9), 14.0, "adsorbate.site", "error"),
        (AdsorbateSpec("Xx"), 14.0, "adsorbate.unknown", "error"),
        (AdsorbateSpec("CO", 0), 9.0, "adsorbate.vacuum", "warning"),
        (AdsorbateSpec("CO", 0, height=3.0), 6.0, "adsorbate.vacuum", "error"),
    ],
)
def test_adsorbate_issues(spec, vacuum, code, level) -> None:
    s = slab(vacuum=vacuum)
    issues = [i for i in adsorbate_issues(s, spec) if i.code == code]
    assert [i.level for i in issues] == [level]
    if level == "error":
        with pytest.raises(StructureError):
            add_adsorbate(s, spec)
