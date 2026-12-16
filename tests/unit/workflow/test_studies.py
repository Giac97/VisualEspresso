# SPDX-License-Identifier: GPL-3.0-or-later
"""Studies (M5 WP2): convergence tests planned from options, run with the fake programs, read
back and turned into suggested options."""

import sys
from pathlib import Path

import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.analysis.convergence import THRESHOLDS, ScanPoint, analyze_scan
from pwgui.core.qe.kpoints import mesh_from_spacing
from pwgui.core.qe.options import CalcOptions, ScanOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.run.local import RunSpec
from pwgui.core.run.workflow import submit_workflow
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.recipes import plan_from_options
from pwgui.core.workflow.render import render_all
from pwgui.core.workflow.studies import (
    ConvergenceData,
    load_convergence,
    plan_study,
    suggested_options,
)
from pwgui.errors import WorkflowError

DATA = Path(__file__).parents[2] / "data"


@pytest.fixture
def lib() -> PseudoLibrary:
    library = PseudoLibrary([DATA / "pseudos"])
    library.refresh()
    return library


def si_calc(lib, pseudo="Si.pbe-n-kjpaw_psl.1.0.0.UPF", **options):
    opts = CalcOptions(**{"study": "convergence", **options})
    s = Structure.from_ase(bulk("Si", "diamond", a=5.47), label="Si")
    return build_pw(s, {"Si": lib.get(pseudo)}, opts), opts


def test_default_convergence_test(lib) -> None:
    calc, opts = si_calc(lib, precision="low")
    wf = plan_from_options(calc, opts)
    assert wf.study is not None
    assert wf.study.kind == "convergence"
    assert wf.root_step.name == "scf"
    e0 = calc.get("system", "ecutwfc")
    dual = calc.get("system", "ecutrho") / e0
    ecut = wf.study.options["scans"]["ecutwfc"]
    assert ecut[0] == ["scf", e0, f"{e0:g} Ry"]  # the calculation itself is a point
    values = [v for _, v, _ in ecut[1:]]
    assert all(v % 5 == 0 and v != e0 for v in values)
    assert len(values) >= 5
    step = wf.step(ecut[1][0])
    assert step.kind == "variant"
    assert step.options["ecutrho_ry"] == pytest.approx(dual * step.options["ecutwfc_ry"])
    kscan = wf.study.options["scans"]["kspacing"]
    meshes = [mesh_from_spacing(calc.structure.cell, k, calc.structure.pbc) for _, k, _ in kscan]
    assert len(set(meshes)) == len(meshes) >= 4  # each mesh once, the calculation's included
    assert meshes[0] == calc.kpoints.mesh
    assert all(r.ok for r in render_all(wf).values())


def test_dual_scan_only_for_us_or_paw_files(lib) -> None:
    scan = ScanOptions(convergence=("ecutrho",))
    calc, opts = si_calc(lib, scan=scan)
    wf = plan_study(calc, opts)
    duals = [d for _, d, _ in wf.study.options["scans"]["ecutrho"]]
    assert duals[1:] == [6.0, 8.0, 10.0, 12.0]  # 4 is the calculation's own dual
    nc, nc_opts = si_calc(lib, pseudo="Si_ONCV_PBE-1.2.upf", scan=scan)
    with pytest.raises(WorkflowError, match="nothing to scan"):
        plan_study(nc, nc_opts)


def test_explicit_values(lib) -> None:
    calc, opts = si_calc(
        lib, scan=ScanOptions(convergence=("ecutwfc",), ecutwfc_ry=(30.0, 45.0, 60.0))
    )
    wf = plan_study(calc, opts)
    assert [s.name for s in wf.variants()] == ["ecutwfc_30", "ecutwfc_45", "ecutwfc_60"]


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"calculation": "relax"}, "Single point"),
        ({"properties": ("bands",)}, "untick the properties"),
        ({"scan": ScanOptions(convergence=("ecutwfc",), duals=(2.0,))}, None),
    ],
)
def test_impossible_studies(lib, changes, match) -> None:
    calc, opts = si_calc(lib, **changes)
    if match is None:  # a bad dual is ignored when the dual is not scanned
        assert plan_study(calc, opts).study is not None
        return
    with pytest.raises(WorkflowError, match=match):
        plan_study(calc, opts)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell scripts")
def test_run_and_read_back(lib, fake_qe, tmp_path) -> None:
    cfg = Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"))
    calc, opts = si_calc(
        lib,
        precision="low",
        scan=ScanOptions(convergence=("ecutwfc",), ecutwfc_ry=(20.0, 30.0)),
    )
    job = submit_workflow(plan_study(calc, opts), tmp_path / "wf", cfg, RunSpec(nprocs=1))
    assert job.wait(timeout_s=30) == "done"
    data = load_convergence(tmp_path / "wf")
    assert data.precision == "low"
    assert data.notes == ()
    scan = data.scans["ecutwfc"]
    assert [d.point.step for d in scan.deltas] == ["ecutwfc_20", "ecutwfc_30", "scf"]
    # the fake pw.x writes one XML for every run: all equal, so the cheapest value is converged
    assert scan.suggested.value == 20.0
    assert data.calculation is not None
    assert data.calculation.get("system", "ecutwfc") == calc.get("system", "ecutwfc")
    with pytest.raises(WorkflowError, match="no workflow"):
        load_convergence(tmp_path / "nothing")


def scan_of(parameter, values, energies):
    points = [ScanPoint(f"p{v}", v, "", e) for v, e in zip(values, energies, strict=True)]
    return analyze_scan(parameter, points, THRESHOLDS["normal"])


def test_suggested_options() -> None:
    data = ConvergenceData(
        "x",
        "normal",
        {
            "ecutwfc": scan_of("ecutwfc", [30, 40, 50], [-9.9, -9.9999, -10.0]),
            "kspacing": scan_of("kspacing", [0.3, 0.2, 0.1], [-9.9, -9.9999, -10.0]),
        },
        (),
        dual=8.0,
    )
    out = suggested_options(CalcOptions(study="convergence", precision="normal"), data)
    assert out.study is None
    assert out.ecutwfc_ry == 40
    assert out.ecutrho_ry == 320  # the calculation's dual kept
    assert out.kspacing == 0.2
    assert out.kpoints is None  # the suggested spacing, not an explicit mesh
    unconverged = ConvergenceData(
        "x", "normal", {"ecutwfc": scan_of("ecutwfc", [30, 40], [-9.0, -10.0])}, (), 4.0
    )
    same = suggested_options(CalcOptions(ecutwfc_ry=35.0), unconverged)
    assert same.ecutwfc_ry == 35.0
    assert same.ecutrho_ry is None


# ---------------------------------------------------------------------- equation of state
def test_eos_of_a_symmetric_scf(lib) -> None:
    calc, opts = si_calc(lib, study="eos")
    wf = plan_from_options(calc, opts)
    assert wf.name == "EOS: Si"
    assert wf.study.kind == "eos"
    assert wf.study.options["relax_ions"] is False  # Si: no free coordinates
    points = wf.study.options["points"]
    assert [scale for _, scale in points] == [0.94, 0.96, 0.98, 1.0, 1.02, 1.04, 1.06]
    assert points[3] == ["scf", 1.0]  # the calculation itself is a point
    assert [s.name for s in wf.variants()][:2] == ["V_0.940", "V_0.960"]
    assert all(not r.provisional and r.ok for r in render_all(wf).values())


def test_eos_relaxes_free_ions_and_follows_a_relaxation(lib) -> None:
    distorted = bulk("Si", "diamond", a=5.47)
    distorted.positions[1] += (0.02, 0.0, 0.0)
    s = Structure.from_ase(distorted, label="Si")
    opts = CalcOptions(study="eos")
    wf = plan_study(build_pw(s, {"Si": lib.get("Si.pbe-n-kjpaw_psl.1.0.0.UPF")}, opts), opts)
    assert wf.study.options["relax_ions"] is True
    assert len(wf.variants()) == 7  # a relaxed point at V × 1 too
    assert wf.step("V_1.000").options["relax_ions"] is True
    calc, relax_opts = si_calc(lib, study="eos", calculation="vc-relax")
    wf = plan_study(calc, relax_opts)
    assert len(wf.variants()) == 7  # the volumes scale the relaxed structure
    assert all(r.provisional for r in list(render_all(wf).values())[1:])
    forced = plan_study(*si_calc(lib, study="eos", scan=ScanOptions(relax_ions=True)))
    assert forced.study.options["relax_ions"] is True


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"scan": ScanOptions(volume_range=0.3)}, "volume range"),
        ({"scan": ScanOptions(volume_points=3)}, "5 to 15 volumes"),
        ({"calculation": "md"}, "not md"),
    ],
)
def test_impossible_eos(lib, changes, match) -> None:
    calc, opts = si_calc(lib, study="eos", **changes)
    with pytest.raises(WorkflowError, match=match):
        plan_study(calc, opts)


def bm3(volume, v0=40.9, e0=-1271.49, b0=0.57, bp=4.5):
    eta = (v0 / volume) ** (2 / 3)
    return e0 + 9 * v0 * b0 / 16 * ((eta - 1) ** 3 * bp + (eta - 1) ** 2 * (6 - 4 * eta))


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell scripts")
def test_eos_run_and_read_back(lib, fake_qe, tmp_path, monkeypatch) -> None:
    from types import SimpleNamespace

    import numpy as np

    from pwgui.core.qe import results
    from pwgui.core.structure.io import read_structure
    from pwgui.core.workflow.studies import eos_structure, load_eos, study_kind

    cfg = Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"))
    calc, opts = si_calc(lib, study="eos", precision="low")
    job = submit_workflow(plan_study(calc, opts), tmp_path / "wf", cfg, RunSpec(nprocs=1))
    assert job.wait(timeout_s=60) == "done"
    assert study_kind(tmp_path / "wf") == "eos"
    assert study_kind(tmp_path) is None

    def fake_read(xml):  # the fake pw.x writes one XML: take each step's own cell instead
        stepdir = next(p for p in Path(xml).parents if (p / "pw.in").is_file())
        s = read_structure(stepdir / "pw.in")
        return SimpleNamespace(structure=s, energy_ev=bm3(s.volume), pressure_gpa=None)

    monkeypatch.setattr(results, "read_pw_xml", fake_read)
    data = load_eos(tmp_path / "wf")
    assert data.notes == ()
    assert [p.scale for p in data.points] == [0.94, 0.96, 0.98, 1.0, 1.02, 1.04, 1.06]
    v_ref = calc.structure.volume
    for p in data.points:
        assert p.volume == pytest.approx(p.scale * v_ref, rel=1e-8)
    assert data.fit is not None
    assert data.fit.v0 == pytest.approx(40.9, rel=1e-6)
    assert data.fit.b0_gpa == pytest.approx(0.57 * 160.21766, rel=1e-5)
    at_v0 = eos_structure(data)
    assert at_v0.volume == pytest.approx(40.9, rel=1e-6)
    assert at_v0.provenance["parent"] == calc.structure.id
    assert np.allclose(at_v0.scaled_positions, calc.structure.scaled_positions)
    with pytest.raises(WorkflowError, match="not a convergence test"):
        load_convergence(tmp_path / "wf")


# ---------------------------------------------------------------------- elastic constants
def test_elastic_plan_for_si(lib) -> None:
    calc, opts = si_calc(lib, study="elastic")
    wf = plan_from_options(calc, opts)
    assert wf.name == "Elastic: Si"
    record = wf.study.options
    assert (record["laue_class"], record["space_group"]) == ("m-3m", "Fd-3m (#227)")
    assert record["relax_ions"] == {"e1": False, "e4": True}  # shear frees Si's ions
    assert [s.name for s in wf.variants()] == [
        f"{p}_{m:+.4f}" for p in ("e1", "e4") for m in (-0.01, -0.005, 0.005, 0.01)
    ]
    assert all(r.ok and not r.provisional for r in render_all(wf).values())


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"scan": ScanOptions(strain_magnitudes=(0.1,))}, "between 0 and 5%"),
        ({"scan": ScanOptions(strain_magnitudes=())}, "between 0 and 5%"),
        ({"calculation": "md"}, "not md"),
    ],
)
def test_impossible_elastic(lib, changes, match) -> None:
    calc, opts = si_calc(lib, study="elastic", **changes)
    with pytest.raises(WorkflowError, match=match):
        plan_study(calc, opts)


def test_elastic_needs_a_3d_crystal(lib) -> None:
    slab = bulk("Si", "diamond", a=5.47)
    slab.pbc = (True, True, False)
    opts = CalcOptions(study="elastic")
    calc = build_pw(Structure.from_ase(slab), {"Si": lib.get(SI_PAW)}, opts)
    with pytest.raises(WorkflowError, match="periodic in all three"):
        plan_study(calc, opts)


SI_PAW = "Si.pbe-n-kjpaw_psl.1.0.0.UPF"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell scripts")
def test_elastic_in_a_rotated_frame(lib, fake_qe, tmp_path, monkeypatch) -> None:
    """Si in an arbitrary orientation: the strains are applied in the standard frame and the
    constants come back in it."""
    from types import SimpleNamespace

    import numpy as np
    from scipy.spatial.transform import Rotation

    from pwgui.core.analysis.elastic import rotate_stiffness, strain_tensor, to_tensor
    from pwgui.core.qe import results
    from pwgui.core.structure.io import read_structure
    from pwgui.core.workflow.studies import load_elastic, load_study

    turn = Rotation.from_euler("zyx", [25, 40, -15], degrees=True).as_matrix()
    atoms = bulk("Si", "diamond", a=5.47)
    atoms.set_cell(atoms.cell[:] @ turn.T, scale_atoms=True)
    s = Structure.from_ase(atoms, label="Si")
    opts = CalcOptions(study="elastic", precision="low")
    calc = build_pw(s, {"Si": lib.get(SI_PAW)}, opts)
    wf = plan_study(calc, opts)
    rotation = np.array(wf.study.options["rotation"])
    assert not np.allclose(rotation, np.eye(3))
    cfg = Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"))
    job = submit_workflow(wf, tmp_path / "wf", cfg, RunSpec(nprocs=1))
    assert job.wait(timeout_s=60) == "done"

    c_std = np.zeros((6, 6))
    c_std[:3, :3] = 57.0
    np.fill_diagonal(c_std[:3, :3], 154.0)
    c_std[3, 3] = c_std[4, 4] = c_std[5, 5] = 74.0
    c_user = to_tensor(rotate_stiffness(c_std, rotation.T))  # in the structure's own frame
    cell0 = calc.structure.cell

    def fake_read(xml):  # each run's stress from its rendered cell and c_user
        stepdir = next(p for p in Path(xml).parents if (p / "pw.in").is_file())
        cell = read_structure(stepdir / "pw.in").cell
        deformation = np.linalg.solve(cell0, cell).T  # cell = cell0 (I + ε)ᵀ
        eps = (deformation + deformation.T) / 2 - np.eye(3)
        stress = np.einsum("ijkl,kl->ij", c_user, eps) + 0.2 * np.eye(3)
        return SimpleNamespace(structure=None, stress_gpa=stress)

    monkeypatch.setattr(results, "read_pw_xml", fake_read)
    data = load_elastic(tmp_path / "wf")
    assert data.notes == ()
    assert len(data.points) == 8
    assert data.fit is not None, data.fit_error
    assert np.allclose(data.fit.c, c_std, atol=1e-6)
    assert np.allclose(data.fit.residual_stress[:3], 0.2, atol=1e-8)
    assert isinstance(load_study(tmp_path / "wf"), type(data))
    assert strain_tensor([0, 0, 0, 0.01, 0, 0])[1, 2] == 0.005
