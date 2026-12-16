# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pytest
from ase.build import bulk, fcc100, fcc110, fcc111

from pwgui.core.structure import surface
from pwgui.core.structure.build import CrystalSite, CrystalSpec, build_crystal
from pwgui.core.structure.model import Structure
from pwgui.core.structure.surface import (
    SlabSpec,
    build_slab,
    is_symmetric_slab,
    miller_indices,
    reduce_2d,
    slab_issues,
    slab_layers,
    terminations,
)
from pwgui.errors import StructureError

pytest.importorskip("pymatgen")

PT = Structure.from_ase(bulk("Pt", "fcc", a=3.97))
NACL = Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64))
SI = Structure.from_ase(bulk("Si", "diamond", a=5.431))


def codes(issues) -> list[str]:
    return [i.code for i in issues]


def layer_heights(s: Structure) -> list[float]:
    return [float(s.positions[layer, 2].mean()) for layer in slab_layers(s)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [("111", (1, 1, 1)), ("1,1,0", (1, 1, 0)), ("1 -1 0", (1, -1, 0)), ("10-10", (1, 0, 0)),
     ("0001", (0, 0, 1)), ((2, 2, 2), (1, 1, 1)), ((1, 1, -2, 0), (1, 1, 0))],
)  # fmt: skip
def test_miller_indices(text, expected) -> None:
    assert miller_indices(text) == expected


@pytest.mark.parametrize("bad", [(1, 1, 1, 0), (0, 0, 0), (1, 1)])
def test_bad_miller_indices(bad) -> None:
    with pytest.raises(StructureError):
        miller_indices(bad)


@pytest.mark.parametrize(
    ("miller", "reference"),
    [("111", fcc111), ("100", fcc100), ("110", fcc110)],
)
def test_fcc_surfaces_match_ase(miller, reference) -> None:
    [t] = terminations(PT, SlabSpec(miller, layers=4))
    ref = Structure.from_ase(reference("Pt", (1, 1, 4), a=3.97, vacuum=7.5))
    s = t.structure
    assert s.nat == ref.nat == 4
    assert [len(layer) for layer in slab_layers(s)] == [1, 1, 1, 1]
    assert np.diff(layer_heights(s)) == pytest.approx(np.diff(layer_heights(ref)))
    area = np.linalg.norm(np.cross(s.cell[0], s.cell[1]))
    assert area == pytest.approx(np.linalg.norm(np.cross(ref.cell[0], ref.cell[1])))
    assert t.symmetric
    assert t.description == "Pt (symmetric)"


def test_standard_frame_and_vacuum() -> None:
    s = build_slab(PT, SlabSpec("111", layers=3, vacuum=12.0))
    assert s.cell[0] == pytest.approx([2.807, 0, 0], abs=1e-3)
    assert s.cell[1, 2] == 0
    assert s.cell[2, :2] == pytest.approx([0, 0])
    assert s.cellpar()[5] == pytest.approx(120)
    z = s.positions[:, 2]
    assert s.cell[2, 2] - (z.max() - z.min()) == pytest.approx(12.0)
    assert (z.min() + z.max()) / 2 == pytest.approx(s.cell[2, 2] / 2)


def test_square_surface_is_reduced() -> None:
    s = build_slab(PT, SlabSpec("100", layers=2))
    assert s.cellpar()[:2] == pytest.approx((2.807, 2.807), abs=1e-3)
    assert s.cellpar()[5] == pytest.approx(90)


def test_polar_terminations() -> None:
    [even] = terminations(NACL, SlabSpec("111", layers=4))
    assert (even.symmetric, even.stoichiometric) == (False, True)
    assert even.description == "Cl top, Na bottom (asymmetric)"
    odd = terminations(NACL, SlabSpec("111", layers=5))
    assert sorted(t.top for t in odd) == ["Cl", "Na"]
    assert all(t.symmetric and not t.stoichiometric for t in odd)
    assert "slab.stoichiometry" in codes(slab_issues(NACL, SlabSpec("111", layers=5)))
    assert "slab.stoichiometry" not in codes(slab_issues(NACL, SlabSpec("111", layers=4)))


def test_terminations_told_apart_by_spacing() -> None:
    ts = terminations(SI, SlabSpec("111", layers=6))
    assert sorted(t.top_spacing for t in ts) == pytest.approx([0.784, 2.352], abs=1e-3)
    assert all("top layer" in t.description for t in ts)


def test_hexagonal_miller_bravais() -> None:
    mg = Structure.from_ase(bulk("Mg", "hcp", a=3.21, c=5.21))
    s = build_slab(mg, SlabSpec("0001", layers=4))
    assert len(slab_layers(s)) == 4
    assert np.diff(layer_heights(s)) == pytest.approx([5.21 / 2] * 3)


def test_kinds_and_moments_follow_atoms() -> None:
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
    s = build_slab(afm, SlabSpec("001", layers=4))
    kinds = [s.kinds[layer[0]] for layer in slab_layers(s)]
    assert kinds in (["Fe1", "Fe2"] * 2, ["Fe2", "Fe1"] * 2)
    for kind, moment in zip(s.kinds, s.magmoms, strict=True):
        assert moment == (2.0 if kind == "Fe1" else -2.0)


def test_fixed_bottom_layers_and_provenance() -> None:
    s = build_slab(PT, SlabSpec("111", layers=4, fix_bottom=2))
    layers = slab_layers(s)
    assert [bool(s.fixed[layer].all()) for layer in layers] == [True, True, False, False]
    assert not s.fixed[layers[2] + layers[3]].any()
    assert s.provenance["parent"] == PT.id
    assert s.provenance["op"] == "slab"
    assert s.provenance["params"] == {
        "miller": [1, 1, 1],
        "layers": 4,
        "vacuum": 15.0,
        "termination": 0,
        "fix_bottom": 2,
        "tolerance": 0.3,
    }
    assert s.label == "Pt(111), 4 layers"


def test_symmetry_of_slabs() -> None:
    assert is_symmetric_slab(build_slab(PT, SlabSpec("111", layers=3)))
    assert not is_symmetric_slab(build_slab(NACL, SlabSpec("111", layers=4)))


@pytest.mark.parametrize(
    ("spec", "code", "level"),
    [
        (SlabSpec("111", layers=0), "slab.layers", "error"),
        (SlabSpec("111", layers=3, fix_bottom=3), "slab.fix_bottom", "error"),
        (SlabSpec("111", vacuum=0), "slab.vacuum", "error"),
        (SlabSpec("111", vacuum=5), "slab.thin_vacuum", "warning"),
        (SlabSpec("000"), "slab.miller", "error"),
        (SlabSpec("111", termination=1), "slab.termination", "error"),
        (SlabSpec("111", tolerance=0), "slab.tolerance", "error"),
    ],
)
def test_slab_issues(spec, code, level) -> None:
    issues = [i for i in slab_issues(PT, spec) if i.code == code]
    assert [i.level for i in issues] == [level]
    if level == "error":
        with pytest.raises(StructureError):
            build_slab(PT, spec)


def test_valid_slab_has_no_issues() -> None:
    assert slab_issues(PT, SlabSpec("111", layers=3)) == []


def test_a_slab_is_not_a_bulk() -> None:
    slab = build_slab(PT, SlabSpec("111", layers=3))
    assert "slab.not_bulk" in codes(slab_issues(slab, SlabSpec("111")))


def test_without_pymatgen(monkeypatch) -> None:
    monkeypatch.setattr(surface, "builders_available", lambda: False)
    assert "slab.no_pymatgen" in codes(slab_issues(PT, SlabSpec("111")))
    with pytest.raises(StructureError, match="pymatgen"):
        build_slab(PT, SlabSpec("111"))


def test_reduce_2d_keeps_orientation() -> None:
    a, b = np.array([1.0, 0, 0]), np.array([0.5, np.sqrt(3) / 2, 0])
    ra, rb = reduce_2d(a, b)
    assert np.degrees(np.arccos(ra @ rb)) == pytest.approx(120)
    assert np.cross(ra, rb)[2] > 0
    ra, rb = reduce_2d(np.array([1.0, 0, 0]), np.array([3.0, 1.0, 0]))
    assert (ra @ ra, rb @ rb, ra @ rb) == pytest.approx((1, 1, 0))
    assert np.cross(ra, rb)[2] > 0
