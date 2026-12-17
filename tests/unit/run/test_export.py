# SPDX-License-Identifier: GPL-3.0-or-later
"""Input-deck export: contents, re-import, overwrite protection, and run.sh with fake QE."""

import dataclasses
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from ase.build import bulk
from ase.io import read

from pwgui.config import Config
from pwgui.core.qe.pseudos import PseudoLibrary, file_md5
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.run.export import ExportError, export_deck, load_deck
from pwgui.core.run.local import RunSpec
from pwgui.core.structure.model import Structure
from pwgui.errors import ValidationError

DATA = Path(__file__).parents[2] / "data"
posix = pytest.mark.skipif(sys.platform == "win32", reason="bash scripts")


@pytest.fixture(scope="module")
def lib() -> PseudoLibrary:
    library = PseudoLibrary([DATA / "pseudos"])
    library.refresh()
    return library


@pytest.fixture
def calc(lib) -> PwCalculation:
    atoms = bulk("Fe", "bcc", a=2.87, cubic=True)
    atoms.set_initial_magnetic_moments([2.0, -2.0])
    s = Structure.from_ase(atoms, label="Fe AFM").with_kinds_from_magmoms()
    return PwCalculation.default_scf(s, {"Fe": lib.get("Fe.pbe-spn-rrkjus_psl.1.0.0.UPF")})


def validate_manifest(m: dict) -> None:
    """The small schema pwgui.json must satisfy (M1 re-imports decks from it)."""
    expected = {
        "format": str,
        "format_version": int,
        "pwgui_version": str,
        "created": str,
        "name": str,
        "qe_schema_version": str,
        "structure": dict,
        "calculation": dict,
        "run": dict,
        "pseudos_copied": bool,
        "files": list,
    }
    assert set(m) == set(expected)
    for key, kind in expected.items():
        assert isinstance(m[key], kind), key
    assert m["format"] == "pwgui-deck"
    calc = m["calculation"]
    assert {"format", "program", "structure_id", "pseudos", "kpoints", "parameters"} <= set(calc)
    for ref in calc["pseudos"].values():
        assert set(ref) == {"filename", "element", "md5"}
        assert len(ref["md5"]) == 32
    assert set(m["run"]) == {"nprocs", "npool", "omp_threads"}


def test_deck_contents(calc, tmp_path) -> None:
    deck = export_deck(calc, tmp_path / "deck", run_spec=RunSpec(nprocs=4, npool=2))
    names = sorted(str(p.relative_to(deck)) for p in deck.rglob("*") if p.is_file())
    assert names == [
        "README.txt",
        "job.slurm",
        "pseudo/Fe.pbe-spn-rrkjus_psl.1.0.0.UPF",  # one copy for both kinds
        "pw.in",
        "pwgui.json",
        "run.sh",
        "structure.cif",
        "structure.extxyz",
    ]
    text = (deck / "pw.in").read_text()
    assert "pseudo_dir = 'pseudo'" in text
    assert "starting_magnetization(2) = -0.125" in text
    assert os.access(deck / "run.sh", os.X_OK)
    manifest = json.loads((deck / "pwgui.json").read_text())
    validate_manifest(manifest)
    assert manifest["files"] == sorted(names)
    assert manifest["run"] == {"nprocs": 4, "npool": 2, "omp_threads": 1}
    readme = (deck / "README.txt").read_text()
    md5 = file_md5(calc.pseudos["Fe1"].path)
    assert md5 in readme
    assert "NP=4  NK=2" in readme
    slurm = (deck / "job.slurm").read_text()
    assert "#SBATCH --ntasks=4" in slurm
    assert "srun pw.x -nk 2 -in pw.in > pw.out" in slurm
    assert "EDIT_PARTITION" in slurm
    atoms = read(deck / "structure.extxyz")
    assert len(atoms) == 2
    assert read(deck / "pw.in", format="espresso-in").get_chemical_symbols() == ["Fe", "Fe"]


def test_round_trip_through_pwgui_json(calc, lib, tmp_path) -> None:
    deck = export_deck(calc, tmp_path / "deck", run_spec=RunSpec(nprocs=2))
    again, spec = load_deck(deck)  # pseudos from the deck itself
    assert again.pseudos["Fe1"].path.parent == deck / "pseudo"
    assert spec.nprocs == 2
    assert (
        dataclasses.replace(again, pseudo_dir=Path("pseudo")).to_text()
        == (deck / "pw.in").read_text()
    )
    from_lib, _ = load_deck(deck, lib)
    assert from_lib.pseudos["Fe1"].path == calc.pseudos["Fe1"].path


def test_without_copying_pseudos(calc, tmp_path) -> None:
    deck = export_deck(calc, tmp_path / "deck", copy_pseudos=False, scripts=("local",))
    assert not (deck / "pseudo").exists()
    assert not (deck / "job.slurm").exists()
    assert f"pseudo_dir = '{calc.pseudos['Fe1'].path.parent}'" in (deck / "pw.in").read_text()
    readme = (deck / "README.txt").read_text()
    assert "NOT copied" in readme
    assert file_md5(calc.pseudos["Fe1"].path) in readme


def test_overwrite_protection(calc, tmp_path) -> None:
    dest = tmp_path / "deck"
    dest.mkdir()
    (dest / "notes.txt").write_text("mine")
    with pytest.raises(ExportError, match="is not empty"):
        export_deck(calc, dest)
    assert not (dest / "pw.in").exists()
    export_deck(calc, dest, overwrite=True)
    assert (dest / "notes.txt").read_text() == "mine"  # other files are kept
    file_dest = tmp_path / "file"
    file_dest.write_text("x")
    with pytest.raises(ExportError, match="not a directory"):
        export_deck(calc, file_dest)


def test_refuses_invalid_input(calc, tmp_path) -> None:
    broken = dataclasses.replace(
        calc, parameters={**calc.params(), "system": {"ecutwfc": 30.0, "ecutrho": 50.0}}
    )
    with pytest.raises(ValidationError):
        export_deck(broken, tmp_path / "deck")
    assert not (tmp_path / "deck").exists()
    export_deck(broken, tmp_path / "forced", force=True)
    assert (tmp_path / "forced" / "pw.in").exists()


def test_load_deck_errors(tmp_path) -> None:
    with pytest.raises(ExportError, match="not a PWGui deck"):
        load_deck(tmp_path)
    (tmp_path / "pwgui.json").write_text(json.dumps({"format": "other"}))
    with pytest.raises(ExportError, match="this PWGui reads"):
        load_deck(tmp_path)


@posix
def test_run_sh_runs_with_defaults_from_config(calc, tmp_path, fake_qe) -> None:
    cfg = Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"))
    deck = export_deck(calc, tmp_path / "deck", run_spec=RunSpec(nprocs=2), config=cfg)
    assert subprocess.run(["bash", "-n", str(deck / "run.sh")], check=False).returncode == 0
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}  # no MPI dir on PATH (Fedora case)
    proc = subprocess.run(
        ["bash", str(deck / "run.sh")], cwd=tmp_path, env=env, capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr
    assert "pw.x finished" in proc.stdout
    assert (deck / "mpirun.txt").read_text().startswith("mpirun: -np 2 ")
    assert (deck / "prterun.txt").read_text().strip() == str(fake_qe / "prterun")
    assert (deck / "args.txt").read_text() == "args: -in pw.in\nomp: 1\n"


@posix
def test_run_sh_overrides_and_failure(calc, tmp_path, fake_qe) -> None:
    nothing = tmp_path / "no-qe"
    nothing.mkdir()
    cfg = Config(qe_bin_dir=nothing)  # pw.x not found here and no launcher: plain names
    deck = export_deck(calc, tmp_path / "deck", config=cfg)
    script = (deck / "run.sh").read_text()
    assert "PW=${PW:-pw.x}" in script
    assert "MPIRUN=${MPIRUN:-mpirun}" in script
    env = {"PATH": "/usr/bin:/bin", "PW": str(fake_qe / "pw.x"), "NK": "1", "HOME": str(tmp_path)}
    ok = subprocess.run(["bash", str(deck / "run.sh")], env=env, capture_output=True, text=True)
    assert ok.returncode == 0, ok.stderr
    crash = subprocess.run(
        ["bash", str(deck / "run.sh")],
        env={**env, "PWGUI_FAKE": "crash"},
        capture_output=True,
        text=True,
    )
    assert crash.returncode == 1
    assert "did not finish normally" in crash.stderr
    shutil.rmtree(deck)


# ------------------------------------------------------------------ workflow decks (M2 WP4)
def si_workflow(lib, properties=("bands", "dos", "pdos", "charge_density"), **options):
    from pwgui.core.qe.options import CalcOptions, build_pw
    from pwgui.core.workflow.recipes import plan_workflow

    s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    calc = build_pw(s, {"Si": lib.get("Si.pbe-n-kjpaw_psl.1.0.0.UPF")}, CalcOptions(**options))
    return plan_workflow(calc, properties)


def test_workflow_deck_contents_and_round_trip(lib, tmp_path) -> None:
    from pwgui.core.run.export import export_workflow_deck, load_workflow_deck

    wf = si_workflow(lib)
    deck = export_workflow_deck(wf, tmp_path / "deck", run_spec=RunSpec(nprocs=4, npool=2))
    manifest = json.loads((deck / "pwgui.json").read_text())
    assert manifest["kind"] == "workflow"
    assert manifest["workflow"] == wf.recipe()
    assert manifest["files"] == sorted(
        [
            "steps/scf/pw.in",
            "steps/bands/pw.in",
            "steps/bands/kpath.json",
            "steps/nscf/pw.in",
            "steps/dos/dos.in",
            "steps/pdos/projwfc.in",
            "steps/density/pp.in",
            "pseudo/Si.pbe-n-kjpaw_psl.1.0.0.UPF",
            "structure.cif",
            "structure.extxyz",
            "run.sh",
            "job.slurm",
            "README.txt",
            "pwgui.json",
        ]
    )
    for step in ("scf", "bands", "nscf"):
        assert "pseudo_dir = '../../pseudo'" in (deck / "steps" / step / "pw.in").read_text()
    assert "outdir = '../nscf/out'" in (deck / "steps" / "dos" / "dos.in").read_text()
    assert "K_POINTS crystal_b" in (deck / "steps" / "bands" / "pw.in").read_text()
    script = (deck / "run.sh").read_text()
    assert subprocess.run(["bash", "-n", str(deck / "run.sh")], check=False).returncode == 0
    assert "copy_outdir scf bands ./out && run_step bands" in script
    # dos.x runs on the ranks too, with pools; success is JOB DONE and no CRASH (QE's rules)
    assert """run_step dos "$DOS" dos.out 1 1 'JOB DONE' '' CRASH -in dos.in""" in script
    assert 'for exe in "$PW" "$DOS"' in script  # each program is checked before any step runs
    assert "DOS=${DOS:-${BIN:+$BIN/}dos.x}" in script
    assert "NK=${NK:-2}" in script
    slurm = (deck / "job.slurm").read_text()
    assert "MPIRUN=srun NPFLAG=-n" in slurm
    assert "#SBATCH --ntasks=4" in slurm
    readme = (deck / "README.txt").read_text()
    assert "density    pp.x       pp       reads from scf" in readme
    again, spec = load_workflow_deck(deck)  # pseudos from the deck itself
    assert again.recipe() == wf.recipe()
    assert again.root.pseudos["Si"].path.parent == deck / "pseudo"
    assert (
        dataclasses.replace(again.root, pseudo_dir=Path("../../pseudo")).to_text()
        == (deck / "steps" / "scf" / "pw.in").read_text()
    )
    assert spec == RunSpec(nprocs=4, npool=2)
    with pytest.raises(ExportError, match="holds a workflow"):
        load_deck(deck)
    single = export_deck(wf.root, tmp_path / "single")
    with pytest.raises(ExportError, match="single calculation"):
        load_workflow_deck(single)


def test_workflow_deck_refusals(lib, tmp_path) -> None:
    from pwgui.core.run.export import export_workflow_deck

    relax = si_workflow(lib, ("bands",), calculation="relax")
    with pytest.raises(ExportError, match="relaxed structure"):
        export_workflow_deck(relax, tmp_path / "relax")
    assert not (tmp_path / "relax").exists()

    from pwgui.core.workflow.recipes import plan_workflow

    bulk_si = si_workflow(lib, ())
    with pytest.raises(ValidationError, match="potential"):  # no vacuum for a work function
        export_workflow_deck(plan_workflow(bulk_si.root, ["work_function"]), tmp_path / "wf")
    assert not (tmp_path / "wf").exists()
    deck = export_workflow_deck(
        plan_workflow(bulk_si.root, ["work_function"]), tmp_path / "wf", force=True
    )
    assert (deck / "steps" / "potential" / "pp.in").is_file()


@posix
def test_workflow_run_sh_runs_steps_and_skips_after_failure(lib, tmp_path, fake_qe) -> None:
    from pwgui.core.run.export import export_workflow_deck

    cfg = Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"))
    deck = export_workflow_deck(
        si_workflow(lib), tmp_path / "deck", run_spec=RunSpec(nprocs=2), config=cfg
    )
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
    proc = subprocess.run(["bash", str(deck / "run.sh")], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert "all steps finished" in proc.stdout
    steps = deck / "steps"
    assert (steps / "dos" / "pwgui.dos").is_file()
    assert (steps / "pdos" / "pwgui.pdos_tot").is_file()
    assert (steps / "density" / "pwgui.plot0.cube").is_file()
    assert (steps / "bands" / "out" / "pwgui.save" / "data-file-schema.xml").is_file()
    assert (steps / "scf" / "mpirun.txt").read_text().startswith("mpirun: -np 2 ")
    assert (steps / "dos" / "mpirun.txt").read_text().startswith("mpirun: -np 2 ")

    again = export_workflow_deck(si_workflow(lib), tmp_path / "again", config=cfg)
    failing = subprocess.run(
        ["bash", str(again / "run.sh")],
        env={**env, "PWGUI_FAKE_FAIL": "nscf"},
        capture_output=True,
        text=True,
    )
    assert failing.returncode == 1
    assert "step nscf: failed" in failing.stderr
    assert "step dos: skipped (nscf did not finish)" in failing.stderr
    assert "step pdos: skipped" in failing.stderr
    assert "step bands: done" in failing.stdout  # another branch still runs
    assert "step density: done" in failing.stdout
    missing = subprocess.run(
        ["bash", str(again / "run.sh")],
        env={**env, "PROJWFC": str(tmp_path / "nowhere" / "projwfc.x")},
        capture_output=True,
        text=True,
    )
    assert missing.returncode == 1
    assert "nowhere/projwfc.x not found" in missing.stderr
    assert "step" not in missing.stdout  # checked before any step runs
    shutil.rmtree(deck)
    shutil.rmtree(again)
