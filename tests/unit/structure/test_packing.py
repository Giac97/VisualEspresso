# SPDX-License-Identifier: GPL-3.0-or-later
import time

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, fcc111

from pwgui.config import Config
from pwgui.core.structure import packing
from pwgui.core.structure._program import Cancelled
from pwgui.core.structure.model import Structure
from pwgui.core.structure.packing import Component, PackSpec, pack, pack_issues
from pwgui.errors import StructureError

WATER = packing.molecule("H2O")
CUT = Structure.from_ase(Atoms("H2", [[0, 0, 0], [0, 0, 8]], cell=[9] * 3))


def slab() -> Structure:
    atoms = fcc111("Pt", (2, 2, 2), vacuum=6, orthogonal=True)
    atoms.pbc = True
    atoms.positions[:, 0] -= 3.0  # partly outside the cell
    return Structure.from_ase(atoms, label="Pt slab")


@pytest.fixture
def cfg(fake_builders) -> Config:
    return Config(packmol_bin_dir=fake_builders, tblite_bin_dir=fake_builders)


def codes(spec: PackSpec) -> list[str]:
    return [i.code for i in pack_issues(spec)]


def test_density_gives_the_box() -> None:
    cell = packing.cell_of(PackSpec((Component(WATER, 32),), density=1.0))
    assert cell is not None
    assert cell[0, 0] == pytest.approx(9.855, abs=1e-3)  # 32 × 18.015 u at 1 g/cm³


@pytest.mark.parametrize(
    ("spec", "code"),
    [
        (PackSpec((), density=1.0), "pack.empty"),
        (PackSpec((Component(WATER, 0),), density=1.0), "pack.empty"),
        (PackSpec((Component(WATER, 3), Component(WATER, -1)), density=0.3), "pack.count"),
        (PackSpec((Component(WATER, 1),)), "pack.box"),
        (PackSpec((Component(WATER, 1),), density=-1.0), "pack.density"),
        (PackSpec((Component(WATER, 1),), box=(3, 9, 9)), "pack.box"),
        (PackSpec((Component(WATER, 1),), box=(9, 9, 9), tolerance=0), "pack.tolerance"),
        (PackSpec((Component(WATER, 101),), density=1.0), "pack.many_atoms"),
        (PackSpec((Component(WATER, 1),), around=slab(), z_range=(5, 99)), "pack.range"),
        (
            PackSpec((Component(WATER, 1),), around=Structure.from_ase(bulk("Si"))),
            "pack.cell",
        ),
        (
            PackSpec((Component(CUT, 1),), box=(20, 20, 20)),
            "pack.pieces",
        ),
    ],
)
def test_issues(spec, code) -> None:
    assert codes(spec) == [code]


def test_good_specs_have_no_issues() -> None:
    assert codes(PackSpec((Component(WATER, 32),), density=1.0)) == []
    assert codes(PackSpec((Component(WATER, 4),), around=slab(), z_range=(8, 14))) == []


def test_input_wraps_fixed_atoms_and_limits_heights() -> None:
    files = packing.packmol_input(PackSpec((Component(WATER, 4),), around=slab(), z_range=(8, 14)))
    rows = [[float(x) for x in r.split()[1:]] for r in files["around.xyz"].splitlines()[2:]]
    assert np.min(rows) >= 0  # Packmol refuses fixed atoms outside the cell
    text = files["pack.inp"]
    assert "inside box 0. 0. 8.000000" in text
    assert "fixed 0. 0. 0. 0. 0. 0." in text
    assert (
        text
        == packing.packmol_input(PackSpec((Component(WATER, 4),), around=slab(), z_range=(8, 14)))[
            "pack.inp"
        ]
    )


def test_pack_new_box(cfg) -> None:
    oxygen = packing.molecule("O2")
    out = pack(PackSpec((Component(WATER, 2), Component(oxygen, 1)), box=(9, 9, 12)), cfg)
    assert out.symbols == [*WATER.symbols, *WATER.symbols, "O", "O"]
    assert out.label == "2 H2O + 1 O2"
    assert np.allclose(np.diag(out.cell), (9, 9, 12))
    assert out.magmoms is not None
    assert out.magmoms[:6].tolist() == [0] * 6
    assert out.magmoms[6:].tolist() == list(oxygen.magmoms)
    assert out.provenance["op"] == "pack"
    assert "parent" not in out.provenance


def test_pack_around_keeps_the_structure(cfg) -> None:
    start = slab().with_fixed(np.ones((8, 3), bool))
    out = pack(PackSpec((Component(WATER, 2),), around=start), cfg)
    assert np.array_equal(out.positions[:8], start.positions)
    assert out.fixed is not None
    assert out.fixed[:8].all()
    assert not out.fixed[8:].any()
    assert out.provenance["parent"] == start.id


def test_no_room(cfg, monkeypatch) -> None:
    spec = PackSpec((Component(WATER, 2),), density=0.3)
    monkeypatch.setenv("PWGUI_FAKE_FAIL", "packmol")
    with pytest.raises(StructureError, match="no room"):
        pack(spec, cfg)
    monkeypatch.delenv("PWGUI_FAKE_FAIL")
    monkeypatch.setenv("PWGUI_FAKE_SLEEP", "30")
    start = time.monotonic()
    with pytest.raises(StructureError, match="no room"):
        pack(spec, cfg, timeout_s=0.3)
    with pytest.raises(Cancelled):
        pack(spec, cfg, cancelled=lambda: True)
    assert time.monotonic() - start < 10


def test_missing_program(tmp_path) -> None:
    with pytest.raises(StructureError, match="conda-forge packmol"):
        pack(PackSpec((Component(WATER, 2),), density=0.3), Config(packmol_bin_dir=tmp_path))


def test_components_from_text(tmp_path) -> None:
    path = tmp_path / "mine.xyz"
    path.write_text("2\n\nH 0 0 0\nF 0 0 0.92\n")
    water, mine = packing.parse_components(["H2O:3", f"{path}:2"])
    assert (water.name, water.count) == ("H2O", 3)
    assert (mine.name, mine.count, mine.molecule.symbols) == ("mine", 2, ["H", "F"])
    for wrong in ("H2O", "H2O:x"):
        with pytest.raises(StructureError, match="H2O:32"):
            packing.parse_components([wrong])
