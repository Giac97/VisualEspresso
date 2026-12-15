# SPDX-License-Identifier: GPL-3.0-or-later
import logging

import numpy as np
import pytest
from ase.build import bulk, fcc111
from ase.constraints import FixedLine

from pwgui.core.structure.io import qe_position_labels, read_structure, write_structure
from pwgui.core.structure.model import Structure
from pwgui.errors import StructureError


def test_read_cif(data_dir) -> None:
    s = read_structure(data_dir / "structures" / "si-diamond.cif")
    assert s.formula == "Si8"
    assert s.label == "si-diamond"
    assert s.provenance["source"] == "file"
    assert s.volume == pytest.approx(5.431**3)


def test_read_pw_input_keeps_kinds_and_fixed(data_dir) -> None:
    s = read_structure(data_dir / "structures" / "fe-afm.pw.in")
    assert s.kinds == ("Fe1", "Fe2")
    assert s.provenance["format"] == "espresso-in"
    assert s.fixed is not None
    assert s.fixed.tolist() == [[True, True, True], [False, True, False]]
    # starting_magnetization is a calculation parameter, not a structure property
    assert s.magmoms is None


def test_qe_position_labels() -> None:
    text = "ATOMIC_POSITIONS {crystal}\n Fe1 0 0 0\n\n O_a 0.5 0.5 0.5 ! c\nK_POINTS gamma\n"
    assert qe_position_labels(text) == ["Fe1", "O_a"]


def test_molecule_without_cell(data_dir) -> None:
    path = data_dir / "structures" / "h2o.xyz"
    with pytest.raises(StructureError, match="vacuum"):
        read_structure(path)
    s = read_structure(path, vacuum=5.0)
    assert s.pbc == (False, False, False)
    assert s.provenance["boxed_vacuum"] == 5.0
    assert s.cellpar()[2] == pytest.approx(10.0 + 0.596, abs=1e-3)  # 5 Å each side + extent


def test_missing_and_garbage_files(tmp_path) -> None:
    with pytest.raises(StructureError, match="not found"):
        read_structure(tmp_path / "nope.cif")
    bad = tmp_path / "bad.cif"
    bad.write_text("this is not a cif\n")
    with pytest.raises(StructureError, match=r"bad\.cif"):
        read_structure(bad)


def test_extxyz_is_lossless(tmp_path) -> None:
    atoms = bulk("Fe", "bcc", a=2.87, cubic=True)
    atoms.set_initial_magnetic_moments([2.2, -2.2])
    s = Structure.from_ase(atoms, label="Fe AFM").with_kinds_from_magmoms()
    s = s.replace(op="fix", fixed=[[True, False, True], [False, False, False]])
    path = write_structure(s, tmp_path / "fe.xyz")
    back = read_structure(path)
    assert back == s
    assert back.kinds == ("Fe1", "Fe2")
    assert back.label == "Fe AFM"
    assert back.magmoms is not None
    assert back.magmoms.tolist() == [2.2, -2.2]


def test_same_structure_from_cif_and_extxyz(tmp_path, data_dir) -> None:
    cif = read_structure(data_dir / "structures" / "si-diamond.cif")
    again = read_structure(write_structure(cif, tmp_path / "si.extxyz"))
    assert again.id == cif.id


def test_unsupported_constraint_is_logged(caplog) -> None:
    slab = fcc111("Al", size=(1, 1, 2), vacuum=5.0)
    slab.set_constraint(FixedLine(0, [0, 0, 1]))
    with caplog.at_level(logging.WARNING):
        s = Structure.from_ase(slab)
    assert "FixedLine" in caplog.text
    assert s.fixed is not None
    assert not s.fixed.any()


def test_noncollinear_moments_rejected() -> None:
    atoms = bulk("Fe", "bcc", a=2.87)
    atoms.set_initial_magnetic_moments(None)
    atoms.new_array("initial_magmoms", np.array([[0.0, 0.0, 2.0]]))
    with pytest.raises(StructureError, match="Non-collinear"):
        Structure.from_ase(atoms)
