# SPDX-License-Identifier: GPL-3.0-or-later
import json
import time

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, graphene

from pwgui.config import Config
from pwgui.core.structure import packing, tightbinding
from pwgui.core.structure._program import Cancelled
from pwgui.core.structure.model import Structure
from pwgui.core.structure.tightbinding import XtbOptions, relax, xtb_issues
from pwgui.errors import StructureError

WATER = packing.molecule("H2O")
BOX = Structure.from_ase(Atoms("He2", [[2, 2, 4.0], [6, 6, 7.0]], cell=[10] * 3, pbc=True))


@pytest.fixture
def cfg(fake_builders) -> Config:
    return Config(tblite_bin_dir=fake_builders)


def codes(structure, **options) -> list[str]:
    return [i.code for i in xtb_issues(structure, XtbOptions(**options))]


def test_issues() -> None:
    assert codes(WATER) == []
    assert codes(BOX) == []
    assert codes(Structure.from_ase(bulk("Si"))) == ["xtb.gamma"]
    assert codes(Structure.from_ase(Atoms("Pu", cell=[10] * 3))) == ["xtb.element"]
    assert codes(WATER, unpaired=1) == ["xtb.unpaired"]
    assert codes(WATER, unpaired=2) == []
    assert codes(WATER, charge=1, unpaired=1) == ["xtb.charge"]
    assert codes(WATER, fmax_ev_ang=0) == ["xtb.settings"]
    assert codes(WATER.with_fixed(np.ones((3, 3), bool))) == ["xtb.fixed"]


def test_gamma_warning_needs_bonds_across_a_narrow_cell() -> None:
    """A molecule or a liquid has flat bands: the Γ point is enough in a small cell."""
    water = Structure.from_ase(Atoms("OH2", WATER.positions, cell=[4] * 3, pbc=True))
    assert codes(water) == []
    chain = Structure.from_ase(Atoms("C2", [[0, 0, 0], [0, 0, 1.3]], cell=[9, 9, 2.6], pbc=True))
    assert codes(chain) == ["xtb.gamma"]
    sheet = Structure.from_ase(graphene(size=(4, 4, 1), vacuum=2.0))
    assert codes(sheet) == []  # narrow only along the vacuum


def test_relax_moves_free_atoms_in_a_fixed_cell(cfg) -> None:
    start = BOX.with_fixed([[True] * 3, [False] * 3])
    seen = []
    result = relax(start, XtbOptions(fmax_ev_ang=0.02), cfg, seen.append)
    out = result.structure
    assert result.converged
    assert result.issues() == []
    assert np.array_equal(out.positions[0], start.positions[0])
    assert out.positions[1] == pytest.approx([6, 6, 5], abs=0.01)
    assert np.array_equal(out.cell, start.cell)
    assert out.fixed is not None
    assert out.fixed[0].all()
    assert result.largest_move == pytest.approx(2.0, abs=0.01)
    assert seen
    assert out.provenance["parent"] == start.id
    # decision G4: no xTB energy is kept with the structure
    assert "energy" not in json.dumps(out.to_dict())


def test_relax_reports_that_it_did_not_converge(cfg) -> None:
    result = relax(BOX, XtbOptions(fmax_ev_ang=0.001, max_steps=2), cfg)
    assert not result.converged
    assert result.steps <= 2
    assert [i.code for i in result.issues()] == ["xtb.not_converged"]


def test_errors(cfg, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE_FAIL", "tblite")
    with pytest.raises(StructureError, match="Z >86"):
        relax(BOX, XtbOptions(), cfg)
    with pytest.raises(StructureError, match="conda-forge tblite"):
        relax(BOX, XtbOptions(), Config(tblite_bin_dir=tmp_path))
    with pytest.raises(StructureError, match="unpaired"):
        relax(BOX, XtbOptions(unpaired=1), cfg)


def test_stop_ends_the_program(cfg, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE_SLEEP", "30")
    start = time.monotonic()
    with pytest.raises(Cancelled):
        relax(BOX, XtbOptions(), cfg, cancelled=lambda: True)
    assert time.monotonic() - start < 10


def test_input_keeps_order_and_cell() -> None:
    lines = tightbinding._gen(WATER.replace(op="t", pbc=(True,) * 3)).splitlines()
    assert lines[0] == "3 S"
    assert lines[1] == "O H"
    assert [line.split()[1] for line in lines[2:5]] == ["1", "2", "2"]
    assert len(lines) == 9
    assert tightbinding._gen(WATER.replace(op="t", pbc=(False,) * 3)).splitlines()[0] == "3 C"
