# SPDX-License-Identifier: GPL-3.0-or-later
"""Structure edits and set-up helpers for relaxations (WP7)."""

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, fcc111

from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.structure import edit
from pwgui.core.structure.io import read_structure
from pwgui.core.structure.model import Structure
from pwgui.errors import StructureError


def fe_bcc() -> Structure:
    return Structure.from_ase(bulk("Fe", "bcc", a=2.87, cubic=True), label="Fe")


def feo() -> Structure:
    """Rock salt FeO, conventional cell: 4 Fe, 4 O."""
    return Structure.from_ase(bulk("FeO", "rocksalt", a=4.33, cubic=True), label="FeO")


def assert_child(new: Structure, parent: Structure, op: str) -> None:
    assert new.id != parent.id
    assert new.provenance["parent"] == parent.id
    assert new.provenance["op"] == op


# ---------------------------------------------------------------- Structure methods
def test_with_element_keeps_other_sites() -> None:
    s = edit.set_antiferromagnetic_sublattice(fe_bcc(), 2.0)
    co = s.with_element([1], "co")
    assert co.symbols == ["Fe", "Co"]
    assert co.kinds == ("Fe1", "Co")
    assert co.magmoms is not None
    assert co.magmoms.tolist() == [2.0, -2.0]
    assert_child(co, s, "substitute:Co")
    with pytest.raises(StructureError, match="not a chemical element"):
        s.with_element([0], "Xx")
    with pytest.raises(StructureError, match="Atom 3 does not exist"):
        s.with_element([2], "Co")


def test_without_atoms() -> None:
    s = feo().with_fixed(np.eye(8, 3, dtype=bool))
    out = s.without_atoms([0, 5])
    assert out.nat == 6
    assert out.formula == "Fe3O3"
    keep = [1, 2, 3, 4, 6, 7]
    assert np.allclose(out.positions, s.positions[keep])
    assert s.fixed is not None
    assert out.fixed is not None
    assert out.fixed.tolist() == s.fixed[keep].tolist()
    assert_child(out, s, "delete_atoms")
    with pytest.raises(StructureError, match="every atom"):
        s.without_atoms(range(8))


def test_with_fixed() -> None:
    s = fe_bcc()
    fixed = s.with_fixed([[True, False, True], [False] * 3])
    assert fixed.fixed is not None
    assert fixed.fixed.tolist() == [[True, False, True], [False] * 3]
    assert_child(fixed, s, "set_fixed")
    assert fixed.with_fixed(None).id == s.id


def test_kinds_from_magmoms_only_for_chosen_elements() -> None:
    s = feo().with_kinds(["Fe", "O1", "Fe", "O2", "Fe", "O1", "Fe", "O2"])
    s = s.with_magmoms([2, 0, -2, 0, 2, 0, -2, 0])
    out = s.with_kinds_from_magmoms(elements=["Fe"])
    assert out.kinds == ("Fe1", "O1", "Fe2", "O2", "Fe1", "O1", "Fe2", "O2")  # O kept


# ---------------------------------------------------------------- magnetism
def test_ferromagnetic_defaults_to_magnetic_elements() -> None:
    s = edit.set_antiferromagnetic_layers(feo(), 3.0, axis=2)
    fm = edit.set_ferromagnetic(s, 4.0)
    assert fm.magmoms is not None
    assert fm.magmoms.tolist() == [4.0, 0, 4.0, 0, 4.0, 0, 4.0, 0]
    assert fm.kinds == tuple(fm.symbols)  # Fe1/Fe2 merged again
    assert_child(fm, s, "ferromagnetic")
    only_first = edit.set_ferromagnetic(feo(), 1.0, indices=[0])
    assert only_first.magmoms is not None
    assert only_first.magmoms[0] == 1.0
    assert only_first.kinds[:3] == ("Fe1", "O", "Fe2")  # 1 vs 0 μB: distinct kinds
    nothing_magnetic = edit.set_ferromagnetic(Structure.from_ase(bulk("Si")), 0.5)
    assert nothing_magnetic.magmoms is not None
    assert nothing_magnetic.magmoms.tolist() == [0.5, 0.5]


def test_set_moment_splits_kinds_only_when_needed() -> None:
    s = fe_bcc().with_magmoms(None)
    up = edit.set_moment(s, [0], 2.0)
    assert up.magmoms is not None
    assert up.magmoms.tolist() == [2.0, 0.0]
    assert up.kinds == ("Fe1", "Fe2")  # one kind would carry two moments
    both = edit.set_moment(up, [1], 2.0)
    assert both.kinds == ("Fe1", "Fe2")  # distinct kinds with equal moments are fine
    hand_made = s.with_kinds(["Fe1", "Fe2"])
    afm = edit.set_moment(edit.set_moment(hand_made, [0], 2.0), [1], -2.0)
    assert afm.kinds == ("Fe1", "Fe2")
    assert edit.set_moment(up, [0], 0.0).magmoms is None  # all zero: no moments at all
    assert edit.set_moment(up, [0], 0.0).provenance["op"] == "set_moment:atom 1"


def test_nonmagnetic() -> None:
    s = edit.set_antiferromagnetic_sublattice(fe_bcc(), 2.0)
    plain = edit.set_nonmagnetic(s)
    assert plain.magmoms is None
    assert plain.kinds == ("Fe", "Fe")
    assert plain.id == fe_bcc().with_magmoms(None).id
    assert edit.set_nonmagnetic(plain) is plain


def test_afm_sublattice_bcc_is_g_type() -> None:
    s = edit.set_antiferromagnetic_sublattice(fe_bcc(), 2.2)
    assert s.magmoms is not None
    assert s.magmoms.tolist() == [2.2, -2.2]
    assert s.kinds == ("Fe1", "Fe2")


def test_afm_sublattice_refuses_frustrated_networks() -> None:
    with pytest.raises(StructureError, match="odd rings"):
        edit.set_antiferromagnetic_sublattice(Structure.from_ase(bulk("Fe", "bcc", a=2.87)), 2)
    with pytest.raises(StructureError, match="odd rings"):  # fcc Fe sublattice of rock salt
        edit.set_antiferromagnetic_sublattice(feo(), 2)


def test_afm_sublattice_two_dimensional_checkerboard() -> None:
    square = Atoms("Ni4", scaled_positions=[(0, 0, 0), (0.5, 0, 0), (0, 0.5, 0), (0.5, 0.5, 0)],
                   cell=(5, 5, 12), pbc=True)  # fmt: skip
    s = edit.set_antiferromagnetic_sublattice(Structure.from_ase(square), 1.0)
    assert s.magmoms is not None
    assert s.magmoms.tolist() == [1.0, -1.0, -1.0, 1.0]


def test_afm_layers_rocksalt_along_c() -> None:
    s = edit.set_antiferromagnetic_layers(feo(), 3.0, axis=2)
    assert s.magmoms is not None
    z = s.scaled_positions[:, 2] % 1
    for i, symbol in enumerate(s.symbols):
        if symbol == "Fe":
            assert s.magmoms[i] == (3.0 if z[i] < 0.25 else -3.0)
    assert_child(s, feo(), "afm_layers:c")


def test_afm_layers_needs_an_even_count_unless_vacuum() -> None:
    three = Atoms("Fe3", positions=[(0, 0, 0), (0, 0, 2), (0, 0, 4)], cell=(2.5, 2.5, 6), pbc=True)
    with pytest.raises(StructureError, match="odd number"):
        edit.set_antiferromagnetic_layers(Structure.from_ase(three), 2.0)
    slab = Atoms("Fe3", positions=[(0, 0, 0), (0, 0, 2), (0, 0, 4)], cell=(2.5, 2.5, 14), pbc=True)
    s = edit.set_antiferromagnetic_layers(Structure.from_ase(slab), 2.0)
    assert s.magmoms is not None
    assert s.magmoms.tolist() == [2.0, -2.0, 2.0]  # bottom up, below the vacuum
    with pytest.raises(StructureError, match="single layer"):
        edit.set_antiferromagnetic_layers(Structure.from_ase(three), 2.0, axis=0)


def test_afm_layers_wrap_across_the_boundary() -> None:
    """A layer split by the periodic boundary (z ≈ 0 and z ≈ c) is one layer."""
    atoms = Atoms("Ni4", positions=[(0, 0, 0.05), (1.5, 1.5, 5.95), (0, 0, 3.0), (1.5, 1.5, 3.1)],
                  cell=(3, 3, 6), pbc=True)  # fmt: skip
    s = edit.set_antiferromagnetic_layers(Structure.from_ase(atoms), 1.0)
    assert s.magmoms is not None
    m = s.magmoms.tolist()
    assert m[0] == m[1]
    assert m[2] == m[3] == -m[0]


def test_afm_layers_single_layer_across_the_boundary() -> None:
    atoms = Atoms("Ni2", positions=[(0, 0, 0.05), (1.5, 1.5, 5.95)], cell=(3, 3, 6), pbc=True)
    with pytest.raises(StructureError, match="single layer"):
        edit.set_antiferromagnetic_layers(Structure.from_ase(atoms), 1.0)


def test_afm_kinds_reach_the_writer(tmp_path) -> None:
    s = edit.set_antiferromagnetic_sublattice(fe_bcc(), 2.0)
    text = PwCalculation.default_scf(s, {}, kspacing=0.5).to_text(force=True)
    assert "starting_magnetization(1)" in text
    assert "starting_magnetization(2)" in text
    path = tmp_path / "pw.in"
    path.write_text(text)
    back = read_structure(path)
    assert back.kinds == ("Fe1", "Fe2")
    assert np.allclose(back.positions, s.positions)


# ---------------------------------------------------------------- constraints
def slab() -> Structure:
    return Structure.from_ase(fcc111("Pt", size=(1, 1, 4), vacuum=6.0), label="Pt(111)")


def test_fix_below() -> None:
    s = slab()
    z = s.positions[:, 2]
    fixed = edit.fix_below(s, float(np.sort(z)[1]) + 0.1)  # bottom two layers
    assert fixed.fixed is not None
    assert fixed.fixed.all(axis=1).tolist() == (z < np.sort(z)[1] + 0.1).tolist()
    assert fixed.fixed.any(axis=1).sum() == 2
    assert_child(fixed, s, f"fix_below:{float(np.sort(z)[1]) + 0.1:g}")
    with pytest.raises(StructureError, match="No atom is below"):
        edit.fix_below(s, float(z.min()) - 1)


def test_fix_all_but_and_set_fixed(tmp_path) -> None:
    s = slab()
    top = int(np.argmax(s.positions[:, 2]))
    only_top = edit.fix_all_but(s, [top])
    assert only_top.fixed is not None
    assert only_top.fixed.sum() == 3 * (s.nat - 1)
    assert not only_top.fixed[top].any()
    with pytest.raises(StructureError, match="Select"):
        edit.fix_all_but(s, [])
    freed = edit.set_fixed(only_top, range(s.nat), False)
    assert freed.id == s.id
    # if_pos round trip: pw.x input → ase → our reader
    text = PwCalculation.default_scf(only_top, {}, kspacing=0.5).to_text(force=True)
    path = tmp_path / "pw.in"
    path.write_text(text)
    back = read_structure(path)
    assert back.fixed is not None
    assert back.fixed.tolist() == only_top.fixed.tolist()
