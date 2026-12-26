# SPDX-License-Identifier: GPL-3.0-or-later
"""Phonons by finite displacements (M9 WP1): the runs, the settings of their supercells, and
the analysis with phonopy of a real calculation (fixture ``si-phonopy``)."""

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, molecule

from pwgui.config import Config
from pwgui.core.qe.kpoints import KGamma, KList, KMesh
from pwgui.core.qe.options import CalcOptions, ScanOptions, build_pw
from pwgui.core.qe.phonon import mode_thermodynamics
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.run.local import RunSpec
from pwgui.core.run.workflow import submit_workflow
from pwgui.core.structure import build
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.displacements import _load, _model, _symbols, mesh_modes, supercell_for
from pwgui.core.workflow.model import Workflow
from pwgui.core.workflow.phonon_data import load_modes, load_phonons, phonon_parents
from pwgui.core.workflow.quasiharmonic import QhaData, qha_csv
from pwgui.core.workflow.recipes import plan_from_options
from pwgui.core.workflow.render import render_all
from pwgui.core.workflow.studies import load_study
from pwgui.core.workflow.variants import (
    VariantOptions,
    describe,
    image_of,
    variant_calculation,
    variant_structure,
)
from pwgui.errors import WorkflowError

pytest.importorskip("phonopy")
DATA = Path(__file__).parents[2] / "data"
posix = pytest.mark.skipif(sys.platform == "win32", reason="fake programs are shell scripts")


@pytest.fixture(scope="module")
def lib() -> PseudoLibrary:
    library = PseudoLibrary([DATA / "pseudos"])
    library.refresh()
    return library


def si() -> Structure:
    return Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")


def options(**scan) -> CalcOptions:
    return CalcOptions(
        precision="low",
        occupations="fixed",
        kspacing=0.55,
        study="phonopy",
        scan=ScanOptions(**{"phonon_supercell": (2, 2, 2), **scan}),
        overrides={"system": {"ecutwfc": 20.0, "ecutrho": 80.0}},
    )


def plan(lib, structure=None, opts=None):
    s = structure or si()
    opts = opts or options()
    pseudos = {kind: lib.for_element(s.kind_table()[kind])[0] for kind in dict.fromkeys(s.kinds)}
    return plan_from_options(build_pw(s, pseudos, opts), opts, "Si")


def test_symmetry_decides_the_runs(lib) -> None:
    wf = plan(lib)
    assert [(s.name, s.kind, s.parent) for s in wf.steps] == [
        ("scf", "pw", None),
        ("disp_001", "variant", "scf"),
    ]
    assert wf.root.get("control", "tprnfor") is True
    assert Workflow.from_dict(wf.to_dict()).steps == wf.steps
    # without symmetry: both signs of three directions for each atom
    atoms = bulk("Si", "diamond", a=5.431)
    atoms.positions[1] += (0.1, 0.03, 0.06)
    assert len(plan(lib, Structure.from_ase(atoms)).steps) > 4


def test_a_displaced_run(lib) -> None:
    rendered = render_all(plan(lib))
    calc = rendered["disp_001"].calculation
    assert calc is not None
    assert calc.structure.nat == 16
    assert calc.kpoints == KMesh((2, 2, 2))  # the cell's 4x4x4, divided
    assert calc.get("electrons", "conv_thr") == pytest.approx(1.6e-14, abs=0)
    assert calc.get("control", "tprnfor") is True
    perfect = build.supercell(si(), (2, 2, 2))
    moved = np.linalg.norm(calc.structure.positions - perfect.positions, axis=1)
    assert sorted(moved)[-1] == pytest.approx(0.01)
    assert (moved > 1e-9).sum() == 1


def test_the_root_is_as_well_converged(lib) -> None:
    """Its forces are taken away from the displaced runs'."""
    assert plan(lib).root.get("electrons", "conv_thr") == pytest.approx(2e-15, abs=0)
    tighter = dataclasses.replace(
        options(),
        overrides={"system": {"ecutwfc": 20.0}, "electrons": {"conv_thr": 1e-16}},
    )
    assert plan(lib, opts=tighter).root.get("electrons", "conv_thr") == 1e-16
    displaced = render_all(plan(lib, opts=tighter))["disp_001"].calculation
    assert displaced is not None  # as tight for each atom
    assert displaced.get("electrons", "conv_thr") == pytest.approx(8e-16, abs=0)


def test_the_displaced_atom_is_where_the_cells_atom_is() -> None:
    big = build.supercell(si(), (2, 3, 1))
    for atom in (0, 1):
        delta = (big.positions[image_of(si(), big, atom)] - si().positions[atom]) @ np.linalg.inv(
            big.cell
        )
        assert delta - np.round(delta) == pytest.approx(0, abs=1e-9)


def test_settings_that_grow_with_the_cell(lib) -> None:
    calc = plan(lib).root
    params = calc.params()
    params["system"].update(nbnd=6, tot_charge=1, tot_magnetization=-1, nr1=24, nqx1=2, nqx3=1)
    calc = dataclasses.replace(calc, parameters=params, kpoints=KMesh((5, 4, 1), (1, 0, 0)))
    big = variant_calculation(calc, calc.structure, VariantOptions(supercell=(2, 2, 1)))
    assert big.get("system", "nbnd") == 24
    assert big.get("system", "tot_charge") == 4
    assert big.get("system", "tot_magnetization") == -1  # free, not a value
    assert big.get("system", "nr1") is None
    assert (big.get("system", "nqx1"), big.get("system", "nqx3")) == (1, 1)
    assert big.kpoints == KMesh((3, 2, 1), (1, 0, 0))
    gamma = dataclasses.replace(calc, kpoints=KGamma())
    assert (
        variant_calculation(gamma, calc.structure, VariantOptions(supercell=(2, 1, 1))).kpoints
        == KGamma()
    )
    listed = dataclasses.replace(calc, kpoints=KList(np.zeros((1, 3)), np.ones(1)))
    with pytest.raises(WorkflowError, match="mesh"):
        variant_calculation(listed, calc.structure, VariantOptions(supercell=(2, 1, 1)))


def test_variant_options_round_trip() -> None:
    move = VariantOptions(supercell=(2, 1, 1), displaced_atom=0, displacement=(0.0, 0.01, 0.0))
    assert VariantOptions.from_dict(move.to_dict()) == move
    assert describe(move) == "2×1×1 cells, atom 1 moved by (+0.0000, +0.0100, +0.0000) Å"
    for bad in ({"displaced_atom": 0}, {"displacement": [0, 0, 0.1]}, {"supercell": [2, 2]}):
        with pytest.raises(WorkflowError):
            VariantOptions.from_dict(bad)
    with pytest.raises(WorkflowError, match="no atom 3"):
        variant_structure(si(), VariantOptions(displaced_atom=2, displacement=(0, 0, 0.1)))


def test_the_supercell_follows_the_width() -> None:
    assert supercell_for(si(), 3.0) == (1, 1, 1)
    assert supercell_for(si(), 10.0) == (4, 4, 4)  # 3.14 Å between the primitive cell's faces
    slab = Atoms("Si", cell=[4, 5, 20], pbc=(True, True, False))
    assert supercell_for(Structure.from_ase(slab), 10.0) == (3, 2, 1)


def test_kinds_stay_apart() -> None:
    s = Structure.from_ase(bulk("Fe", "bcc", a=2.87, cubic=True)).with_kinds(["Fe1", "Fe2"])
    assert _symbols(s) == ["Fe1", "Fe2"]
    assert _symbols(si()) == ["Si", "Si"]


@pytest.mark.parametrize(
    ("scan", "message"),
    [
        ({"phonon_displacement": 0.0}, "displacement"),
        ({"phonon_displacement": 0.5}, "displacement"),
        ({"phonon_supercell": (0, 1, 1)}, "repeats"),
        ({"phonon_supercell": None, "phonon_width": -1.0}, "width"),
    ],
)
def test_refused_settings(lib, scan, message) -> None:
    with pytest.raises(WorkflowError, match=message):
        plan(lib, opts=options(**scan))


def test_a_supercell_that_breaks_the_symmetry_is_noted() -> None:
    notes: list[str] = []
    _model(si(), (2, 2, 2), notes)
    assert notes == []
    _model(si(), (2, 2, 1), notes)
    assert any("less symmetry" in note for note in notes)


def test_a_narrow_supercell_is_noted() -> None:
    notes: list[str] = []
    _model(si(), (1, 1, 1), notes)
    assert "only 3.1 Å wide" in notes[0]


def test_phonopy_is_optional(lib, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "phonopy", None)
    with pytest.raises(WorkflowError, match="conda install"):
        plan(lib)


def test_molecules_have_their_own_property(lib) -> None:
    atoms = molecule("H2", vacuum=4)
    atoms.symbols[:] = "Si"
    with pytest.raises(WorkflowError, match="vibrations"):
        plan(lib, Structure.from_ase(atoms))


@pytest.fixture
def replayed(lib, fake_qe, post_run, tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("si-phonopy")))
    cfg = Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"))
    job = submit_workflow(plan(lib), tmp_path / "wf", cfg, RunSpec(nprocs=2))
    assert job.wait(timeout_s=60) == "done"
    return tmp_path / "wf"


@posix
def test_a_replayed_run(replayed) -> None:
    data = load_phonons(replayed)
    assert data.error == ""
    assert data.supercell
    assert data.q_mesh == (2, 2, 2)
    assert data.notes == ()  # at a minimum, and not polar
    assert data.dispersion is not None
    assert data.dos is not None
    assert data.thermo is not None
    low, high = data.dispersion.range_cm1
    assert low == pytest.approx(0, abs=0.01)  # acoustic sum rule
    # ph.x with the same settings: 522.5; the forces need a finer density grid with a GGA (at
    # ecutrho 240 Ry the two differ by 0.5, and with an LDA by 0.02)
    assert high == pytest.approx(520.5, abs=0.5)
    assert data.dos.partial.shape[1] == 2
    # 6 modes per cell, whatever the grid
    assert np.trapezoid(data.dos.total, data.dos.frequencies) == pytest.approx(6, rel=0.02)
    assert data.thermo.zero_point == pytest.approx(0.1215, abs=0.002)
    # the sum over a mesh's modes, which thermal expansion uses, is the same
    model = _load(replayed)[3]
    modes = mode_thermodynamics(*mesh_modes(model, (24, 24, 24)), 2, data.thermo.temperatures)
    assert modes.zero_point == pytest.approx(data.thermo.zero_point, rel=2e-3)
    assert modes.free_energy == pytest.approx(data.thermo.free_energy, abs=2e-3)
    assert modes.heat_capacity[30] == pytest.approx(data.thermo.heat_capacity[30], rel=2e-3)
    assert phonon_parents(replayed) == {"scf"}  # its energy belongs to F_vib in phase diagrams


@posix
def test_modes_have_matdyns_phases(replayed) -> None:
    """At X the two atoms' cells alternate; at Γ the optical modes move the atoms apart."""
    dispersion = load_phonons(replayed).dispersion
    assert dispersion is not None
    gamma = int(np.argmin(np.abs(dispersion.q).sum(axis=1)))
    modes = load_modes(replayed, dispersion, gamma)
    assert modes.frequencies_cm1 == pytest.approx(dispersion.frequencies_cm1[gamma], abs=1e-3)
    assert modes.displacements.shape == (6, 2, 3)
    acoustic, optical = modes.displacements[0], modes.displacements[-1]
    assert acoustic[0] == pytest.approx(acoustic[1], abs=1e-6)
    assert optical[0] == pytest.approx(-optical[1], abs=1e-6)


@posix
def test_unfinished(lib, fake_qe, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE_FAIL", "scf")
    cfg = Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"))
    job = submit_workflow(plan(lib), tmp_path / "wf", cfg, RunSpec())
    assert job.wait(timeout_s=60) == "failed"
    data = load_phonons(tmp_path / "wf")
    assert data.dispersion is None
    assert "Not all runs have finished" in data.error


# ---------------------------------------------------------------------- thermal expansion
def qha_options(**scan) -> CalcOptions:
    values = {"phonon_supercell": (2, 2, 2), "volume_points": 5, "volume_range": 0.04, **scan}
    return dataclasses.replace(options(), study="qha", scan=ScanOptions(**values))


def test_every_volume_has_its_displacements(lib) -> None:
    wf = plan(lib, opts=qha_options())
    assert [(s.name, s.parent) for s in wf.steps] == [
        ("scf", None),
        ("V_0.960", "scf"),
        ("V_0.960_d001", "V_0.960"),
        ("V_0.980", "scf"),
        ("V_0.980_d001", "V_0.980"),
        ("V_1.000_d001", "scf"),
        ("V_1.020", "scf"),
        ("V_1.020_d001", "V_1.020"),
        ("V_1.040", "scf"),
        ("V_1.040_d001", "V_1.040"),
    ]
    rendered = render_all(wf)
    small, big = (rendered[n].calculation for n in ("V_1.040", "V_1.040_d001"))
    assert small is not None
    assert big is not None
    assert small.structure.volume == pytest.approx(1.04 * si().volume)
    assert big.structure.volume == pytest.approx(8 * small.structure.volume)
    # ions that symmetry leaves free are relaxed at each volume first
    relaxed = plan(lib, opts=qha_options(relax_ions=True))
    assert relaxed.step("V_1.000").options["relax_ions"] is True
    assert relaxed.step("V_1.000_d001").parent == "V_1.000"


def test_expansion_needs_a_crystal(lib) -> None:
    atoms = Atoms("Si", cell=[4, 4, 20], pbc=(True, True, False))
    with pytest.raises(WorkflowError, match="periodic in all"):
        plan(lib, Structure.from_ase(atoms), qha_options(phonon_supercell=(2, 2, 1)))


@posix
def test_thermal_expansion_of_a_replayed_run(lib, fake_qe, post_run, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("si-qha")))
    cfg = Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"))
    s = Structure.from_ase(bulk("Si", "diamond", a=5.48), label="Si")  # near PBE's minimum
    job = submit_workflow(plan(lib, s, qha_options()), tmp_path / "wf", cfg, RunSpec(nprocs=2))
    assert job.wait(timeout_s=90) == "done"
    data = load_study(tmp_path / "wf")
    assert isinstance(data, QhaData)
    assert (data.state, data.error, data.supercell) == ("done", "", (2, 2, 2))
    assert len(data.points) == 5
    # silicon's optical modes stiffen and soften with the volume
    highest = [p.max_frequency_cm1 for p in data.points]
    assert highest == sorted(highest, reverse=True)
    result = data.result
    assert result is not None
    assert result.volume[0] > result.static_volume  # zero-point motion
    assert result.expansion[result.at(100)] < 0  # silicon contracts on heating below 120 K
    # 7.8e-6 measured: this k-mesh makes the soft transverse modes react too much to the volume
    assert result.expansion[result.at(300)] == pytest.approx(2.93e-6, rel=0.05)
    assert (result.heat_capacity_p >= result.heat_capacity_v).all()
    assert qha_csv(result).splitlines()[0].startswith("T_K,V_A3")
