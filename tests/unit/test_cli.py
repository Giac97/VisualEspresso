# SPDX-License-Identifier: GPL-3.0-or-later
import sys
from pathlib import Path

import pytest

from pwgui.cli.main import main
from pwgui.config import Config


def run(capsys, *args: str) -> tuple[int, str, str]:
    code = main(list(args))
    out, err = capsys.readouterr()
    return code, out, err


def test_config_set_get_show(capsys, isolated_config, monkeypatch) -> None:
    code, out, _ = run(capsys, "config", "set", "qe.default_nprocs", "8")
    assert code == 0
    assert "saved to" in out
    assert Config.load_file().default_nprocs == 8
    assert run(capsys, "config", "get", "qe.default_nprocs")[1].strip() == "8"

    monkeypatch.setenv("PWGUI_MPIRUN", "/env/mpirun")
    code, out, _ = run(capsys, "config", "show")
    assert "qe.mpirun = '/env/mpirun'   # from environment" in out
    assert "qe.default_nprocs = '8'" in out


def test_config_set_invalid(capsys, isolated_config) -> None:
    code, _, err = run(capsys, "config", "set", "qe.default_nprocs", "zero")
    assert code == 1
    assert "integer" in err
    assert not isolated_config.exists()


def test_config_unknown_key_rejected(capsys) -> None:
    with pytest.raises(SystemExit):
        main(["config", "get", "qe.nope"])


def test_config_path_and_keys(capsys, isolated_config) -> None:
    assert run(capsys, "config", "path")[1].strip() == str(isolated_config)
    assert "pseudos.dirs" in run(capsys, "config", "keys")[1]


def test_qe_version_not_found(capsys, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("PWGUI_QE_BIN_DIR", str(tmp_path))
    code, _, err = run(capsys, "qe-version")
    assert code == 1
    assert "pw.x not found in" in err


def test_qe_version_fake(capsys, tmp_path) -> None:
    exe = tmp_path / "pw.x"
    exe.write_text('#!/bin/sh\necho " Program PWSCF v.7.5 starts on"; echo " Serial version"\n')
    exe.chmod(0o755)
    code, out, _ = run(capsys, "qe-version", "--exe", str(exe))
    assert code == 0
    assert out.strip() == f"{Path(exe)}: PWSCF 7.5, serial"


def test_doc(capsys) -> None:
    code, out, _ = run(capsys, "doc", "SMEARING")
    assert code == 0
    assert out.startswith("smearing  (&SYSTEM, CHARACTER)")
    assert "marzari-vanderbilt, cold, m-v, mv" in out
    code, out, _ = run(capsys, "doc", "starting_magnetization(1)")
    assert out.startswith("starting_magnetization(1:ntyp)")
    code, out, _ = run(capsys, "doc", "ecutrho", "--qe-version", "7.6")
    assert code == 0
    assert "Units:   Ry" in out
    code, out, _ = run(capsys, "doc", "ecutrho", "--qe-version", "7.5")
    assert code == 0
    assert "Units:" not in out
    code, out, _ = run(capsys, "doc", "tr2_ph", "--program", "ph")
    assert code == 0


def test_doc_unknown_variable(capsys) -> None:
    code, _, err = run(capsys, "doc", "ecutwcf")
    assert code == 1
    assert "Did you mean ecutwfc" in err


def test_info(capsys, data_dir) -> None:
    code, out, _ = run(
        capsys, "info", str(data_dir / "structures" / "fe-afm.pw.in"), "--kspacing", "0.25"
    )
    assert code == 0
    assert "Fe2, 2 atoms" in out
    assert "species   Fe1 (Fe), Fe2 (Fe)" in out
    assert "Pm-3m (#221)" in out
    assert "fixed     2 atoms" in out
    assert "k-mesh    9×9×9 for spacing 0.25" in out  # 2π/2.87/0.25 = 8.76 → 9


def test_info_molecule(capsys, data_dir) -> None:
    path = str(data_dir / "structures" / "h2o.xyz")
    code, _, err = run(capsys, "info", path)
    assert code == 1
    assert "vacuum" in err
    code, out, _ = run(capsys, "info", path, "--vacuum", "6")
    assert code == 0
    assert "k-mesh    1×1×1" in out


def test_pseudo_scan_and_list(capsys, data_dir, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_PSEUDO_DIRS", str(data_dir / "pseudos"))
    code, out, err = run(capsys, "pseudo", "scan")
    assert code == 0
    assert "6 added" in out
    assert "Fe Na O Si" in out
    assert "broken.UPF" in err
    code, out, _ = run(capsys, "pseudo", "list", "Si")
    assert code == 0
    assert "Si.pbe-n-kjpaw_psl.1.0.0.UPF  PAW · PBE · 4 e⁻ · 44/175 Ry" in out
    assert out.strip().endswith("default: Si.pbe-n-kjpaw_psl.1.0.0.UPF")
    code, out, _ = run(capsys, "pseudo", "list", "--functional", "LDA")
    assert out.split()[:2] == ["O", "O.pz-us-v1.UPF"]
    code, _, err = run(capsys, "pseudo", "list", "Au")
    assert code == 1
    assert "No pseudopotentials for Au" in err


def test_input_writes_validated_deterministic_input(
    capsys, data_dir, monkeypatch, tmp_path
) -> None:
    from ase.io import read

    monkeypatch.setenv("PWGUI_PSEUDO_DIRS", str(data_dir / "pseudos"))
    cif = data_dir / "structures" / "si-diamond.cif"
    out = tmp_path / "pw.in"
    code, _, err = run(capsys, "input", str(cif), "-o", str(out), "--set", "system.ecutwfc=50")
    assert code == 0, err
    assert "Si: Si.pbe-n-kjpaw_psl.1.0.0.UPF (chosen;" in err
    text = out.read_text()
    assert "  ecutwfc = 50.0\n" in text
    assert "  ecutrho = 200.0\n" in text  # follows ecutwfc, keeping the default dual 4
    assert "ibrav = 0" in text
    code, stdout, _ = run(capsys, "input", str(cif), "--set", "system.ecutwfc=50")
    assert stdout == text  # deterministic
    atoms = read(out, format="espresso-in")
    assert len(atoms) == len(read(cif))


def test_input_explicit_pseudo_and_per_kind_setting(capsys, data_dir, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_PSEUDO_DIRS", str(data_dir / "pseudos"))
    pw = data_dir / "structures" / "fe-afm.pw.in"
    code, out, err = run(
        capsys,
        "input",
        str(pw),
        "--pseudo",
        "Fe=Fe.pbe-spn-rrkjus_psl.1.0.0.UPF",
        "--set",
        "nspin=2",
        "--set",
        "starting_magnetization(Fe1)=0.5",
        "--set",
        "starting_magnetization(Fe2)=-0.5",
    )
    assert code == 0, err
    assert "(given;" in err
    assert "starting_magnetization(1) = 0.5\n" in out
    assert "starting_magnetization(2) = -0.5\n" in out


def test_input_exits_nonzero_on_errors(capsys, data_dir, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("PWGUI_PSEUDO_DIRS", str(data_dir / "pseudos"))
    cif = data_dir / "structures" / "si-diamond.cif"
    out = tmp_path / "pw.in"
    args = ["input", str(cif), "-o", str(out), "--set", "ecutrho=100"]
    code, _, err = run(capsys, *args)
    assert code == 1
    assert "(cutoff.ecutrho_too_small)" in err
    assert "nothing written" in err
    assert not out.exists()
    code, _, _ = run(capsys, *args, "--force")
    assert code == 1
    assert out.exists()


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--set", "system.ecutwf=50"], "Did you mean ecutwfc"),
        (["--set", "nat=3"], "computed by PWGui"),
        (["--set", "nspin=two"], "expected an integer"),
        (["--set", "starting_magnetization(Au)=1"], "not a kind of the structure"),
        (["--set", "ecutwfc"], "expected namelist.variable=value"),
        (["--pseudo", "Si"], "expected ELEMENT=FILE"),
        (["--pseudo", "Au=x.UPF"], "not in the structure"),
        (["--pseudo", "Si=Na.pbe-spn-kjpaw_psl.1.0.0.UPF"], "is a Na pseudopotential"),
    ],
)
def test_input_reports_bad_options(capsys, data_dir, monkeypatch, args, message) -> None:
    monkeypatch.setenv("PWGUI_PSEUDO_DIRS", str(data_dir / "pseudos"))
    code, _, err = run(capsys, "input", str(data_dir / "structures" / "si-diamond.cif"), *args)
    assert code == 1
    assert message in err


def test_input_without_pseudos(capsys, data_dir, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("PWGUI_PSEUDO_DIRS", str(tmp_path))
    code, _, err = run(capsys, "input", str(data_dir / "structures" / "si-diamond.cif"))
    assert code == 1
    assert "No pseudopotential for Si" in err
    assert "--pseudo EL=FILE" in err


def test_input_notes_functional_fallback(capsys, data_dir, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_PSEUDO_DIRS", str(data_dir / "pseudos"))
    cif = data_dir / "structures" / "si-diamond.cif"
    _, _, err = run(capsys, "input", str(cif), "--functional", "PBEsol")
    assert "note: no PBEsol pseudopotential for Si; using PBE" in err
    _, _, err = run(capsys, "input", str(cif))
    assert "note:" not in err


@pytest.mark.skipif(__import__("sys").platform == "win32", reason="fake pw.x is a POSIX script")
def test_run_summarizes_results(capsys, data_dir, monkeypatch, tmp_path, fake_qe) -> None:
    monkeypatch.setenv("PWGUI_PSEUDO_DIRS", str(data_dir / "pseudos"))
    monkeypatch.setenv("PWGUI_QE_BIN_DIR", str(fake_qe))
    cif = data_dir / "structures" / "si-diamond.cif"
    code, out, err = run(capsys, "run", str(cif), str(tmp_path / "w"), "--np", "1", "-q")
    assert code == 0, err
    assert "Total energy   -1271.46962" in out
    assert "gap 0.7087 eV" in out
    assert (tmp_path / "w" / "pw.in").exists()
    assert "JOB DONE" not in err  # -q
    assert f"command: {fake_qe / 'pw.x'} -in pw.in" in err


@pytest.mark.skipif(__import__("sys").platform == "win32", reason="fake pw.x is a POSIX script")
def test_run_failure(capsys, data_dir, monkeypatch, tmp_path, fake_qe) -> None:
    monkeypatch.setenv("PWGUI_PSEUDO_DIRS", str(data_dir / "pseudos"))
    monkeypatch.setenv("PWGUI_QE_BIN_DIR", str(fake_qe))
    monkeypatch.setenv("PWGUI_FAKE", "crash")
    cif = data_dir / "structures" / "si-diamond.cif"
    code, _, err = run(capsys, "run", str(cif), str(tmp_path / "w"))
    assert code == 1
    assert "error: pw.x failed: Error in routine cdiaghg" in err
    assert "Program PWSCF" in err  # output echoed without -q
    assert "[scf.cholesky]" in err  # diagnosis from the CRASH file
    assert "fix: " in err


def test_run_refuses_errors_and_missing_pw_x(capsys, data_dir, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("PWGUI_PSEUDO_DIRS", str(data_dir / "pseudos"))
    monkeypatch.setenv("PWGUI_QE_BIN_DIR", str(tmp_path / "none"))
    cif = data_dir / "structures" / "si-diamond.cif"
    code, _, err = run(capsys, "run", str(cif), str(tmp_path / "w"), "--set", "ecutrho=10")
    assert code == 1
    assert "not running" in err
    code, _, err = run(capsys, "run", str(cif), str(tmp_path / "w"))
    assert code == 1
    assert "pw.x not found" in err


def test_export_writes_deck(capsys, data_dir, monkeypatch, tmp_path) -> None:
    import json

    monkeypatch.setenv("PWGUI_PSEUDO_DIRS", str(data_dir / "pseudos"))
    cif = data_dir / "structures" / "si-diamond.cif"
    deck = tmp_path / "deck"
    code, out, err = run(capsys, "export", str(cif), str(deck), "--np", "4", "--nk", "2")
    assert code == 0, err
    assert f"deck written to {deck}" in out
    assert (deck / "pseudo" / "Si.pbe-n-kjpaw_psl.1.0.0.UPF").exists()
    assert json.loads((deck / "pwgui.json").read_text())["run"]["npool"] == 2
    code, _, err = run(capsys, "export", str(cif), str(deck))
    assert code == 1
    assert "is not empty" in err
    code, out, _ = run(
        capsys, "export", str(cif), str(deck), "--overwrite", "--no-slurm", "--no-copy-pseudos"
    )
    assert code == 0
    assert "Slurm" not in out
    code, _, err = run(capsys, "export", str(cif), str(tmp_path / "bad"), "--set", "ecutrho=10")
    assert code == 1
    assert "no deck written" in err
    assert not (tmp_path / "bad").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="fake pw.x is a POSIX script")
def test_run_into_project(capsys, data_dir, monkeypatch, tmp_path, fake_qe) -> None:
    from pwgui.core.project.store import Project

    monkeypatch.setenv("PWGUI_PSEUDO_DIRS", str(data_dir / "pseudos"))
    monkeypatch.setenv("PWGUI_QE_BIN_DIR", str(fake_qe))
    cif = data_dir / "structures" / "si-diamond.cif"
    code, _, err = run(capsys, "run", str(cif))
    assert code == 2
    assert "WORKDIR or --project" in err
    code, _, err = run(
        capsys, "run", str(cif), str(tmp_path / "w"), "--project", str(tmp_path / "p")
    )
    assert code == 2
    proj = tmp_path / "Study"
    code, out, err = run(capsys, "run", str(cif), "--project", str(proj), "--label", "first", "-q")
    assert code == 0, err
    assert "Total energy" in out
    code, out, err = run(capsys, "run", str(cif), "--project", str(proj), "-q")  # reuses it
    assert code == 0, err
    with Project.open(tmp_path / "Study.pwgui") as p:
        calcs = p.list_calculations()
        assert [c.status for c in calcs] == ["finished", "finished"]
        assert calcs[0].label == "first"
        assert (calcs[0].workdir / "pw.in").exists()
        assert len(p.list_structures()) == 1
    code, out, _ = run(capsys, "project", "show", str(tmp_path / "Study.pwgui"))
    assert code == 0
    assert "calculations: 2" in out
    assert "first" in out
    assert "finished" in out


def test_project_create_add_show(capsys, data_dir, tmp_path) -> None:
    code, out, _ = run(capsys, "project", "create", str(tmp_path / "New"))
    assert code == 0
    assert "New.pwgui" in out
    code, _, err = run(capsys, "project", "create", str(tmp_path / "New"))
    assert code == 1
    assert "already exists" in err
    path = str(tmp_path / "New.pwgui")
    cif = data_dir / "structures" / "si-diamond.cif"
    code, out, _ = run(capsys, "project", "add", path, str(cif), str(cif))
    assert code == 0
    code, out, _ = run(capsys, "project", "show", path)
    assert "structures: 1" in out
    assert "calculations: 0" in out
    code, _, err = run(capsys, "project", "show", str(tmp_path))
    assert code == 1
    assert "not a PWGui project" in err


def test_input_calculation_options_match_core(capsys, data_dir, monkeypatch, tmp_path) -> None:
    """`pwgui input` with options == build_pw with the same CalcOptions, byte for byte."""
    from pwgui.core.qe.options import CalcOptions, RelaxOptions, build_pw
    from pwgui.core.qe.pseudos import PseudoLibrary
    from pwgui.core.structure.io import read_structure

    monkeypatch.setenv("PWGUI_PSEUDO_DIRS", str(data_dir / "pseudos"))
    cif = data_dir / "structures" / "si-diamond.cif"
    out = tmp_path / "pw.in"
    code, _, err = run(
        capsys,
        "input",
        str(cif),
        "--calc",
        "vc-relax",
        "--precision",
        "high",
        "--fmax",
        "0.01",
        "--press",
        "2",
        "--cell",
        "ibrav",
        "-o",
        str(out),
    )
    assert code == 0, err
    lib = PseudoLibrary([data_dir / "pseudos"])
    lib.refresh()
    options = CalcOptions(
        calculation="vc-relax",
        precision="high",
        relax=RelaxOptions(fmax_ev_ang=0.01, press_gpa=2.0, cell="ibrav"),
    )
    expected = build_pw(read_structure(cif), {"Si": lib.choose("Si")}, options)
    assert out.read_text() == expected.to_text()
    assert "press = 20.0" in out.read_text()


def test_input_hybrid_prefers_nc(capsys, data_dir, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("PWGUI_PSEUDO_DIRS", str(data_dir / "pseudos"))
    cif = data_dir / "structures" / "si-diamond.cif"
    out = tmp_path / "pw.in"
    code, _, err = run(capsys, "input", str(cif), "--xc", "pbe0", "-o", str(out))
    assert code == 0, err
    assert "Si: Si_ONCV_PBE-1.2.upf (chosen" in err
    assert "Note: pbe0 uses the PBE pseudopotentials" in err
    assert "input_dft = 'pbe0'" in out.read_text()
    code, _, err = run(capsys, "input", str(cif), "--insulator", "-o", str(out))
    assert "occupations = 'fixed'" in out.read_text()


@pytest.mark.skipif(sys.platform == "win32", reason="fake pw.x is a POSIX script")
def test_run_detach_and_jobs(capsys, data_dir, monkeypatch, tmp_path, fake_qe) -> None:
    from pwgui.core.project.store import Project
    from pwgui.core.run.local import attach

    monkeypatch.setenv("PWGUI_PSEUDO_DIRS", str(data_dir / "pseudos"))
    monkeypatch.setenv("PWGUI_QE_BIN_DIR", str(fake_qe))
    monkeypatch.setenv("PWGUI_FAKE", "sleep")
    cif = str(data_dir / "structures" / "si-diamond.cif")
    proj = tmp_path / "Study"
    code, out, err = run(capsys, "run", cif, "--project", str(proj), "--label", "bg", "--detach")
    assert code == 0, err
    assert out.startswith("started in ")
    assert "pwgui jobs list --project" in err
    with Project.open(tmp_path / "Study.pwgui") as p:
        (record,) = p.list_calculations()
        assert record.status == "running"
        assert record.job["spec"]["nprocs"] == 1
    code, out, _ = run(capsys, "jobs", "list", "--project", str(proj.with_suffix(".pwgui")))
    assert code == 0
    assert record.id[:8] in out
    assert "bg" in out
    code, _, err = run(capsys, "jobs", "cancel", "zzz", "--project", str(tmp_path / "Study.pwgui"))
    assert code == 1
    assert "Nothing in project Study starts with" in err
    code, out, _ = run(
        capsys, "jobs", "cancel", record.id[:8], "--project", str(tmp_path / "Study.pwgui")
    )
    assert code == 0
    assert out.strip().endswith("cancelled")
    code, out, _ = run(capsys, "jobs", "list", "--project", str(tmp_path / "Study.pwgui"))
    assert f"recorded {record.id[:8]} bg: cancelled" in out
    with Project.open(tmp_path / "Study.pwgui") as p:
        assert p.get_calculation(record.id).status == "cancelled"

    # without a project: a work directory; `jobs` alone lists the runs directory
    monkeypatch.setenv("PWGUI_FAKE_SLEEP", "0.2")
    code, out, err = run(capsys, "run", cif, str(tmp_path / "w"), "--detach")
    assert code == 0, err
    assert attach(tmp_path / "w").wait(timeout_s=10) == "done"
    code, out, _ = run(capsys, "jobs", "list", str(tmp_path / "w"), str(tmp_path))
    assert "done" in out
    assert "no job" in out
    code, out, _ = run(capsys, "jobs", "cancel", str(tmp_path / "w"))
    assert "already done" in out
    code, out, _ = run(capsys, "jobs")
    assert "no jobs in" in out


@pytest.mark.skipif(sys.platform == "win32", reason="fake pw.x is a POSIX script")
def test_project_show_calculation(capsys, data_dir, monkeypatch, tmp_path, fake_qe) -> None:
    from pwgui.core.project.store import Project

    monkeypatch.setenv("PWGUI_PSEUDO_DIRS", str(data_dir / "pseudos"))
    monkeypatch.setenv("PWGUI_QE_BIN_DIR", str(fake_qe))
    monkeypatch.setenv("PWGUI_FAKE", f"replay:{data_dir / 'qe' / 'out' / 'si-relax.out'}")
    monkeypatch.setenv("PWGUI_FAKE_DELAY", "0")
    cif = str(data_dir / "structures" / "si-diamond.cif")
    proj = tmp_path / "Study"
    code, _, err = run(capsys, "run", cif, "--project", str(proj), "--calc", "relax", "-q")
    assert code == 0, err
    with Project.open(tmp_path / "Study.pwgui") as p:
        (record,) = p.list_calculations()
    code, out, err = run(capsys, "project", "show", str(tmp_path / "Study.pwgui"), record.id[:8])
    assert code == 0, err
    lines = out.splitlines()
    assert lines[0].endswith(f"({record.id})")
    assert any(line.split()[:2] == ["Total", "energy"] for line in lines)
    assert "ionic steps:" in out
    steps = lines[lines.index("ionic steps:") + 2 :]
    assert [line.split()[0] for line in steps[:4]] == ["1", "2", "3", "4"]
    assert "  control.calculation = 'relax'" in lines
    assert any(line.startswith("  K-points = ") for line in lines)
    code, _, err = run(capsys, "project", "show", str(tmp_path / "Study.pwgui"), "zzz")
    assert code == 1
    assert "No calculation" in err


def test_pseudo_families(capsys, data_dir, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_PSEUDO_DIRS", str(data_dir / "pseudos"))
    code, out, _err = run(capsys, "pseudo", "families", "--elements", "Si,O")
    assert code == 0
    assert "SSSP Efficiency 1.3.0 (PBE)  " in out
    assert "sssp-1.3-pbe-efficiency     0/2 elements present" in out
    assert "not downloaded (pwgui pseudo families --fetch dojo-0.4-pbe-standard)" in out


def test_input_with_family(capsys, data_dir, monkeypatch) -> None:
    from tests.unit.qe.test_families import oncv_family, write_cached_family

    monkeypatch.setenv("PWGUI_PSEUDO_DIRS", str(data_dir / "pseudos"))
    write_cached_family(oncv_family())
    structure = str(data_dir / "structures" / "si-diamond.cif")
    code, out, err = run(capsys, "input", structure, "--family", "dojo-0.4-pbe-standard")
    assert code == 0, err
    assert "Si: Si_ONCV_PBE-1.2.upf (chosen" in err
    assert "ecutwfc = 36" in out
    assert "pseudo.family" not in err
    code, out, err = run(
        capsys, "input", structure, "--family", "dojo-0.4-pbe-standard",
        "--pseudo", "Si=Si.pbe-n-kjpaw_psl.1.0.0.UPF",
    )  # fmt: skip
    assert "(pseudo.family_mixed)" in err
    code, out, err = run(capsys, "input", structure)  # default: the family covering Si
    assert "family: PseudoDojo NC SR 0.4 standard (PBE)" in err
    assert "Si: Si_ONCV_PBE-1.2.upf (chosen" in err
    code, out, err = run(capsys, "input", structure, "--family", "none")
    assert "family:" not in err
    assert "Si: Si.pbe-n-kjpaw_psl.1.0.0.UPF (chosen" in err
    code, _out, err = run(capsys, "input", structure, "--family", "dojo-0.4-pbe-stringent")
    assert code != 0
    assert "--fetch dojo-0.4-pbe-stringent" in err


def test_pseudo_fetch(capsys, data_dir, monkeypatch, tmp_path) -> None:
    from pwgui.core.qe import family_files
    from tests.unit.qe.test_families import DOJO, oncv_family, write_cached_family
    from tests.unit.qe.test_family_files import pin, serving, tarball

    archive = tarball(
        {"Si_ONCV_PBE-1.2.upf": (data_dir / "pseudos" / "Si_ONCV_PBE-1.2.upf").read_bytes()}
    )
    write_cached_family(oncv_family())
    pin(monkeypatch, archive=archive)
    monkeypatch.setattr(family_files, "_download_to", serving(archive))
    monkeypatch.setenv("ESPRESSO_PSEUDO", str(tmp_path / "none"))  # no QE default directory
    code, out, err = run(capsys, "pseudo", "fetch", DOJO)
    assert code == 0, err
    target = family_files.default_family_dir(DOJO)
    assert (target / "Si_ONCV_PBE-1.2.upf").is_file()
    assert "1 files written" in out
    assert "Cite: M. J. van Setten" in out
    assert f"Added {target} to pseudos.dirs" in out
    assert out.rstrip().endswith("1/3 elements present")  # indexed right away
    assert "0% of 5 MB" in err  # progress against the expected size (no length sent)
    assert Config.load_file().pseudo_dirs == (target,)
    code, out, err = run(
        capsys, "pseudo", "fetch", DOJO, "--dir", str(tmp_path / "x"), "--no-config"
    )
    assert "1 files written" in out
    assert f"Add {tmp_path / 'x'} to pseudos.dirs" in out
    assert Config.load_file().pseudo_dirs == (target,)
    monkeypatch.setenv("PWGUI_PSEUDO_DIRS", str(tmp_path))
    code, out, err = run(capsys, "pseudo", "fetch", DOJO)
    assert "PWGUI_PSEUDO_DIRS overrides pseudos.dirs" in err


def test_project_rename_and_delete(capsys, tmp_path) -> None:
    from pwgui.core.project.store import Project
    from pwgui.core.qe.pseudos import PseudoLibrary
    from pwgui.core.qe.pw_input import PwCalculation
    from pwgui.core.qe.results import read_pw_xml
    from tests.unit.project.test_store import DATA, _run_result, si

    library = PseudoLibrary([DATA / "pseudos"])
    library.refresh()
    with Project.create(tmp_path / "P") as p:
        calc = PwCalculation.default_scf(si(), {"Si": library.get("Si.pbe-n-kjpaw_psl.1.0.0.UPF")})
        a = p.add_calculation(calc, label="A")
        p.record_result(
            a, _run_result(p.calc_dir(a)), read_pw_xml(DATA / "qe" / "xml" / "si-scf.xml")
        )
        root, sid = p.root, si().id
    code, out, _ = run(capsys, "project", "rename", str(root), a[:8], "relax")
    assert code == 0
    assert out.startswith(f"renamed calculation {a[:12]}")
    code, out, err = run(capsys, "project", "delete", str(root), sid[:12])
    assert code == 1
    assert "Would delete 1 calculation (with its work directory) and 2 structures" in err
    assert "relax" in out
    code, out, err = run(capsys, "project", "rename", str(root), "", "x")
    assert code != 0
    assert "`pwgui project show` lists the ids" in err
    code, out, _ = run(capsys, "project", "delete", str(root), sid[:12], "--yes")
    assert code == 0
    with Project.open(root) as p:
        assert p.list_structures() == []
        assert not p.calc_dir(a).exists()


# ------------------------------------------------------------------ workflows (M2 WP4)
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell scripts")
def test_run_properties_into_project(capsys, data_dir, monkeypatch, tmp_path, fake_qe) -> None:
    from pwgui.core.project.store import Project

    monkeypatch.setenv("PWGUI_PSEUDO_DIRS", str(data_dir / "pseudos"))
    monkeypatch.setenv("PWGUI_QE_BIN_DIR", str(fake_qe))
    cif = data_dir / "structures" / "si-diamond.cif"
    proj = tmp_path / "Study"
    code, out, err = run(
        capsys, "run", str(cif), "--project", str(proj), "--properties", "bands,dos,density"
    )
    assert code == 0, err
    assert "step nscf: running" in err
    assert "workflow done" in out
    assert "dos        dos.x      done" in out
    with Project.open(tmp_path / "Study.pwgui") as p:
        (wf,) = p.list_workflows()
        assert wf.status == "finished"
        assert [c.status for c in p.workflow_steps(wf.id)] == ["finished"] * 5
    code, out, _ = run(capsys, "project", "show", str(tmp_path / "Study.pwgui"))
    assert "calculations: 0" in out
    assert "workflows: 1" in out
    assert "bands" in out
    code, out, _ = run(capsys, "workflow", "show", wf.id[:8], "--project", str(proj) + ".pwgui")
    assert code == 0
    assert "density    pp.x       done" in out
    code, out, _ = run(capsys, "workflow", "show", str(wf.workdir))
    assert "workflow done" in out
    code, out, _ = run(capsys, "project", "delete", str(proj) + ".pwgui", wf.id[:8], "--yes")
    assert code == 0
    assert "deleted 1 workflow (with 5 steps and its work directory)" in out
    assert not wf.workdir.exists()


def test_run_properties_refuses_step_errors(capsys, data_dir, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("PWGUI_PSEUDO_DIRS", str(data_dir / "pseudos"))
    cif = data_dir / "structures" / "si-diamond.cif"
    code, _, err = run(capsys, "run", str(cif), str(tmp_path / "w"), "--properties", "workfunction")
    assert code == 1
    assert "potential: Error:" in err
    assert "(workfunction." in err
    assert not (tmp_path / "w").exists()
    code, _, err = run(capsys, "run", str(cif), str(tmp_path / "w"), "--properties", "neb")
    assert code == 1
    assert "Unknown property neb" in err


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell scripts")
def test_run_convergence_study(capsys, data_dir, monkeypatch, tmp_path, fake_qe) -> None:
    monkeypatch.setenv("PWGUI_PSEUDO_DIRS", str(data_dir / "pseudos"))
    monkeypatch.setenv("PWGUI_QE_BIN_DIR", str(fake_qe))
    cif = data_dir / "structures" / "si-diamond.cif"
    code, out, err = run(
        capsys, "run", str(cif), str(tmp_path / "w"), "--study", "convergence", "--scan", "ecutwfc"
    )
    assert code == 0, err
    assert "ecutwfc:" in out
    assert "Suggested: ecutwfc" in out  # the fake runs all give one energy
    code, _, err = run(
        capsys, "run", str(cif), str(tmp_path / "x"), "--study", "convergence", "--scan", "ecut"
    )
    assert code != 0
    assert "--scan: unknown ecut" in err
    code, _, err = run(capsys, "export", str(cif), str(tmp_path / "deck"), "--study", "convergence")
    assert code == 0, err
    assert (tmp_path / "deck" / "steps" / "scf" / "pw.in").is_file()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell scripts")
def test_run_eos_study(capsys, data_dir, monkeypatch, tmp_path, fake_qe) -> None:
    monkeypatch.setenv("PWGUI_PSEUDO_DIRS", str(data_dir / "pseudos"))
    monkeypatch.setenv("PWGUI_QE_BIN_DIR", str(fake_qe))
    cif = data_dir / "structures" / "si-diamond.cif"
    code, out, err = run(
        capsys, "run", str(cif), str(tmp_path / "w"), "--study", "eos", "--volume-points", "5"
    )
    assert code == 0, err
    assert out.count("\n") >= 6  # header and five volumes
    assert "V (Å³/atom)" in out
    # the fake pw.x writes one XML for every run: one volume, so no fit
    assert "no fit: An equation of state needs at least 5 different volumes" in out
    code, _, err = run(
        capsys, "run", str(cif), str(tmp_path / "x"), "--study", "eos", "--volume-range", "0.5"
    )
    assert code != 0
    assert "volume range" in err


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell scripts")
def test_run_elastic_study(capsys, data_dir, monkeypatch, tmp_path, fake_qe) -> None:
    monkeypatch.setenv("PWGUI_PSEUDO_DIRS", str(data_dir / "pseudos"))
    monkeypatch.setenv("PWGUI_QE_BIN_DIR", str(fake_qe))
    cif = data_dir / "structures" / "si-diamond.cif"
    code, out, err = run(
        capsys, "run", str(cif), str(tmp_path / "w"), "--study", "elastic", "--strains", "0.01"
    )
    assert code == 0, err
    assert "Fd-3m (#227), Laue class m-3m" in out
    # the fake pw.x writes one XML (one stress) for every run: C fits to zero, unstable
    assert "C (GPa), 3 independent constants:" in out
    code, _, err = run(
        capsys, "run", str(cif), str(tmp_path / "x"), "--study", "elastic", "--strains", "a"
    )
    assert code != 0
    assert "--strains: 'a' is not a list of numbers" in err


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell scripts")
def test_run_phonons_by_displacements(
    capsys, data_dir, monkeypatch, tmp_path, fake_qe, post_run
) -> None:
    pytest.importorskip("phonopy")
    from ase.build import bulk

    monkeypatch.setenv("PWGUI_PSEUDO_DIRS", str(data_dir / "pseudos"))
    monkeypatch.setenv("PWGUI_QE_BIN_DIR", str(fake_qe))
    xyz = tmp_path / "si.xyz"
    bulk("Si", "diamond", a=5.431).write(xyz)
    cell = ["--supercell", "2", "2", "2", "--insulator"]
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("si-phonopy")))
    code, out, err = run(capsys, "run", str(xyz), str(tmp_path / "w"), "--study", "phonopy", *cell)
    assert code == 0, err
    assert "Phonons (phonopy, 2x2x2 supercell): " in out
    assert "zero-point energy 121.6" in out
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("si-qha")))
    bulk("Si", "diamond", a=5.48).write(xyz)
    volumes = ["--volume-range", "0.04", "--volume-points", "5"]
    code, out, err = run(
        capsys, "run", str(xyz), str(tmp_path / "q"), "--study", "qha", *cell, *volumes
    )
    assert code == 0, err
    assert "Thermal expansion (5 volumes, 2x2x2 supercells):" in out


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell scripts")
def test_run_hubbard_u(capsys, data_dir, monkeypatch, tmp_path, fake_qe) -> None:
    monkeypatch.setenv("PWGUI_PSEUDO_DIRS", str(data_dir / "pseudos"))
    monkeypatch.setenv("PWGUI_QE_BIN_DIR", str(fake_qe))
    table = data_dir / "qe" / "hp" / "fe-bcc.Hubbard_parameters.dat"
    si_table = tmp_path / "si.dat"
    si_table.write_text(table.read_text().replace("  Fe  ", "  Si  ").replace("3d", "3p"))
    monkeypatch.setenv("PWGUI_FAKE_HP_DAT", str(si_table))
    cif = data_dir / "structures" / "si-diamond.cif"
    args = ["--properties", "hubbard", "--hubbard", "Si-3p=0", "--q-spacing", "1"]  # cubic cell
    code, out, err = run(capsys, "run", str(cif), str(tmp_path / "w"), *args)
    assert code == 0, err
    assert "Hubbard U (hp.x, 2x2x2 q-points):\n  Si      5.358 eV   (sites 1)\n" in out
    assert "  HUBBARD {ortho-atomic}\n  U Si-3p 5.358\n" in out
    assert "(--hubbard Si-3p=5.358)" in out
    hp_in = (tmp_path / "w" / "steps" / "hp" / "hp.in").read_text()
    assert "nq1 = 2" in hp_in
    code, out, err = run(capsys, "input", str(cif), "--hubbard", "Si-3p=4.5")
    assert code == 0, err
    assert "HUBBARD {ortho-atomic}\n  U Si-3p 4.5\n" in out
    code, _, err = run(capsys, "input", str(cif), "--hubbard", "Si3p=4.5")
    assert code != 0
    assert "--hubbard 'Si3p=4.5': expected KIND-MANIFOLD=U in eV" in err


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell scripts")
def test_workflow_detach_show_and_cancel(capsys, data_dir, monkeypatch, tmp_path, fake_qe) -> None:
    monkeypatch.setenv("PWGUI_PSEUDO_DIRS", str(data_dir / "pseudos"))
    monkeypatch.setenv("PWGUI_QE_BIN_DIR", str(fake_qe))
    monkeypatch.setenv("PWGUI_FAKE_HOLD", "bands")
    cif = data_dir / "structures" / "si-diamond.cif"
    workdir = tmp_path / "wf"
    code, out, err = run(
        capsys, "run", str(cif), str(workdir), "--properties", "bands,dos", "--detach"
    )
    assert code == 0, err
    assert "steps: scf, bands, nscf, dos" in out
    import time

    from pwgui.core.run.workflow import attach_workflow

    job = attach_workflow(workdir)
    assert job is not None
    deadline = time.monotonic() + 20
    while job.current_step() != "bands":
        assert time.monotonic() < deadline
        time.sleep(0.05)
    code, out, _ = run(capsys, "jobs", "list", str(workdir))
    assert "running" in out
    assert "· bands" in out  # the step running now
    code, out, _ = run(capsys, "workflow", "cancel", str(workdir))
    assert code == 0
    assert "cancelled" in out
    code, out, _ = run(capsys, "workflow", "show", str(workdir))
    assert "scf        pw.x       done" in out
    assert "nscf       pw.x       cancelled" in out
    monkeypatch.delenv("PWGUI_FAKE_HOLD")
    code, out, err = run(capsys, "workflow", "resume", str(workdir))
    assert code == 0, err
    assert "resumed after 1 finished steps" in out
    assert "workflow done" in out
    assert "step bands: done" in err
    code, _, err = run(capsys, "workflow", "resume", str(workdir))
    assert code == 1
    assert "has finished" in err
    code, _, err = run(capsys, "workflow", "show", str(tmp_path))
    assert code == 1
    assert "no workflow in" in err


def test_workflow_retry_shows_its_plan_and_runs_with_yes(
    capsys, data_dir, monkeypatch, fake_qe, tmp_path
) -> None:
    monkeypatch.setenv("PWGUI_PSEUDO_DIRS", str(data_dir / "pseudos"))
    monkeypatch.setenv("PWGUI_QE_BIN_DIR", str(fake_qe))
    monkeypatch.setenv("PWGUI_FAKE_FAIL", "nscf")
    cif = str(data_dir / "structures" / "si-diamond.cif")
    project = str(tmp_path / "p.pwgui")
    code, _, err = run(capsys, "run", cif, "--project", project, "--properties", "bands,dos")
    assert code == 1, err
    monkeypatch.delenv("PWGUI_FAKE_FAIL")
    from pwgui.core.project.store import Project

    with Project.open(project) as p:
        (record,) = p.list_workflows()
    retry = ("workflow", "retry", record.id[:8], "--project", project)
    code, out, err = run(capsys, *retry, "--fix", "--option", "nscf_kspacing=0.2")
    assert code == 0, err
    assert "nscf: pw.x stopped with an error" in err
    assert "No setting is known to help" in err
    assert "Nothing was started" in err
    assert out.splitlines()[:3] == [
        "Changed: nscf_kspacing: default → 0.2",
        "Kept: scf, bands",
        "Run again: nscf, dos",
    ]
    with Project.open(project) as p:
        assert p.get_workflow(record.id).status == "failed"
    code, out, err = run(capsys, *retry, "--set", "electrons.mixing_beta=0.3", "--yes", "--np", "2")
    assert code == 0, err
    assert "electrons.mixing_beta: default → 0.3; MPI processes: 1 → 2" in out
    assert "Kept: none" in out
    assert "workflow done" in out
    with Project.open(project) as p:
        assert p.get_workflow(record.id).status == "finished"
    code, out, _ = run(capsys, "workflow", "show", record.id[:8], "--project", project)
    assert "attempt 2: electrons.mixing_beta: default → 0.3" in out
    code, _, err = run(capsys, *retry, "--option", "nonsense=1")
    assert code != 0
    assert "No setting is called" in err


def test_export_properties_writes_workflow_deck(capsys, data_dir, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("PWGUI_PSEUDO_DIRS", str(data_dir / "pseudos"))
    cif = data_dir / "structures" / "si-diamond.cif"
    code, out, err = run(
        capsys, "export", str(cif), str(tmp_path / "deck"), "--properties", "bands,pdos"
    )
    assert code == 0, err
    assert "steps: scf, bands, nscf, pdos" in out
    assert (tmp_path / "deck" / "steps" / "pdos" / "projwfc.in").is_file()
    code, _, err = run(
        capsys,
        "export",
        str(cif),
        str(tmp_path / "relax"),
        "--calc",
        "relax",
        "--properties",
        "bands",
    )
    assert code == 1
    assert "relaxed structure" in err


def test_build_crystal_supercell_and_standard_cells(capsys, tmp_path) -> None:
    from pwgui.core.project.store import Project
    from pwgui.core.structure.io import read_structure

    zno = tmp_path / "zno.xyz"
    code, out, err = run(
        capsys, "build", "crystal", str(zno), "--spacegroup", "P6_3mc",
        "--lattice", "a=3.25", "--lattice", "c=5.21",
        "--site", "Zn,1/3,2/3,0", "--site", "O,1/3,2/3,0.382",
    )  # fmt: skip
    assert (code, err) == (0, "")
    assert "ZnO (P6_3mc): O2Zn2, 4 atoms" in out
    big = tmp_path / "big.xyz"
    project = tmp_path / "T.pwgui"
    code, out, _ = run(
        capsys, "build", "supercell", str(zno), str(big), "--matrix", "2,2,1",
        "--project", str(project),
    )  # fmt: skip
    assert code == 0
    assert read_structure(big).nat == 16
    with Project.open(project) as p:
        [child] = [s for s in p.list_structures() if s.nat == 16]
        assert child.parent_id is not None
    code, _, _ = run(capsys, "build", "primitive", str(big), str(tmp_path / "p.cif"))
    assert code == 0
    assert read_structure(tmp_path / "p.cif").nat == 4


def test_build_reports_issues(capsys, tmp_path) -> None:
    code, _, err = run(
        capsys, "build", "crystal", str(tmp_path / "x.cif"), "--spacegroup", "225",
        "--lattice", "a=5.6", "--site", "Na,0,0,0", "--site", "Na,1/2,1/2,0",
    )  # fmt: skip
    assert code == 1
    assert "Error: Sites 1 and 2 are equivalent in Fm-3m" in err
    assert not (tmp_path / "x.cif").exists()
    code, _, err = run(capsys, "build", "crystal", "x.cif", "--spacegroup", "1", "--site", "H,a")
    assert code == 1
    assert "not a list of numbers" in err


def test_build_slab(capsys, tmp_path) -> None:
    pytest.importorskip("pymatgen")
    from ase.build import bulk

    from pwgui.core.structure.io import read_structure, write_structure
    from pwgui.core.structure.model import Structure

    nacl = tmp_path / "nacl.xyz"
    write_structure(Structure.from_ase(bulk("NaCl", "rocksalt", a=5.64)), nacl)
    out_path = tmp_path / "slab.xyz"
    code, out, _ = run(
        capsys, "build", "slab", str(nacl), str(out_path), "--miller", "111", "--layers", "5",
        "--list",
    )  # fmt: skip
    assert code == 0
    assert out.splitlines()[0].startswith("1  ")
    assert len(out.splitlines()) == 2
    assert not out_path.exists()
    code, out, err = run(
        capsys, "build", "slab", str(nacl), str(out_path), "--miller", "111", "--layers", "5",
        "--termination", "2", "--vacuum", "10", "--fix-bottom", "1",
    )  # fmt: skip
    assert code == 0
    assert "Warning: The slab's composition" in err
    assert "NaCl(111), 5 layers" in out
    slab = read_structure(out_path)
    assert slab.nat == 5
    assert slab.fixed.any()
    code, _, err = run(
        capsys, "build", "slab", str(nacl), str(out_path), "--miller", "111", "--termination", "3"
    )
    assert code == 1
    assert "terminations" in err


def test_build_interface(capsys, tmp_path) -> None:
    from ase.build import graphene

    from pwgui.core.structure.io import read_structure, write_structure
    from pwgui.core.structure.model import Structure

    low, high, out_path = (tmp_path / n for n in ("bn.xyz", "c.xyz", "out.cif"))
    write_structure(Structure.from_ase(graphene(a=2.50, vacuum=8)), low)
    write_structure(Structure.from_ase(graphene(a=2.46, vacuum=8)), high)
    base = ("build", "interface", str(low), str(out_path), "--film", str(high))
    code, out, _ = run(capsys, *base, "--list")
    assert code == 0
    assert out.splitlines()[0].startswith("1  4 atoms, twist 0.0°, strain +1.63/+1.63 %, 5.4 Å²")
    assert not out_path.exists()
    code, out, err = run(capsys, *base, "--match", "2", "--distance", "3.3", "--shift", "1/3,0")
    assert (code, err) == (0, "")
    assert " on " in out
    assert read_structure(out_path).nat > 4
    code, _, err = run(capsys, *base, "--max-strain", "0.01", "--max-area", "20", "--list")
    assert code == 1
    assert "No common cell" in err
    code, _, err = run(capsys, *base, "--shift", "1")
    assert code != 0
    assert "two numbers" in err


def test_build_adsorbate_and_defects(capsys, tmp_path) -> None:
    pytest.importorskip("pymatgen")
    from ase.build import bulk

    from pwgui.core.structure.io import read_structure, write_structure
    from pwgui.core.structure.model import Structure
    from pwgui.core.structure.surface import SlabSpec, build_slab

    slab = tmp_path / "slab.xyz"
    pt = Structure.from_ase(bulk("Pt", "fcc", a=3.97))
    write_structure(build_slab(pt, SlabSpec("111", layers=3, vacuum=14)), slab)
    code, out, _ = run(capsys, "build", "adsorbate", str(slab), "x.xyz", "--list")
    assert (code, out.splitlines()[2]) == (0, "3  hollow (fcc)  ×1")
    with_o = tmp_path / "o.xyz"
    code, out, _ = run(capsys, "build", "adsorbate", str(slab), str(with_o), "--site", "3")
    assert code == 0
    assert "+ O at hollow (fcc)" in out
    assert read_structure(with_o).nat == 4
    code, out, _ = run(capsys, "build", "substitute", str(with_o), "x.xyz", "--list")
    assert out.splitlines()[-1] == "O 4 (1 site, Wyckoff a)"
    code, out, err = run(
        capsys, "build", "substitute", str(with_o), str(tmp_path / "s.xyz"), "--site", "4",
        "--element", "S",
    )  # fmt: skip
    assert code == 0
    assert "defect interacts" in err
    assert read_structure(tmp_path / "s.xyz").symbols[-1] == "S"
    code, _, err = run(capsys, "build", "substitute", str(with_o), "x.xyz", "--site", "1")
    assert code == 1
    assert "--element" in err


def test_search_databases(capsys, monkeypatch, tmp_path) -> None:
    from pwgui.core.structure import optimade
    from tests.unit.structure.test_optimade import Fake, recorded

    fake = Fake(mp=recorded("mp_pt"), alexandria=TimeoutError(), cod=recorded("cod_pt"))
    monkeypatch.setattr(optimade, "_download", fake)
    code, out, err = run(capsys, "search", "--elements", "Pt", "--nelements", "1", "--limit", "2")
    assert code == 0
    assert out.splitlines()[0] == 'filter: elements HAS ALL "Pt" AND nelements=1'
    assert "Materials Project (mp): 3 matches, showing 2" in out
    assert "  mp-126 " in out
    assert "COD (cod): 17 matches, showing 2" in out
    assert "error: Alexandria (PBE) did not answer within 30 s" in err
    assert not any("oqmd" in url for url in fake.urls)  # not ticked by default
    code, _, err = run(capsys, "search", "--provider", "mp", "--elements", "Qq")
    assert code == 1
    assert "Unknown element Qq" in err
    code, _, err = run(capsys, "search", "--provider", "mp", "--nelements", "two")
    assert code == 2


def test_search_get_writes_and_stores(capsys, monkeypatch, tmp_path) -> None:
    import json

    from pwgui.core.project.store import Project
    from pwgui.core.structure import optimade
    from pwgui.core.structure.io import read_structure
    from tests.unit.structure.test_optimade import Fake, recorded

    answer = json.loads(recorded("mp_pt"))
    answer["data"] = answer["data"][0]
    monkeypatch.setattr(optimade, "_download", Fake(mp=json.dumps(answer).encode()))
    out_file = tmp_path / "Pt.cif"
    code, out, _ = run(
        capsys, "search", "--provider", "mp", "--get", "mp-126", "-o", str(out_file),
        "--project", str(tmp_path / "P"),
    )  # fmt: skip
    assert code == 0
    assert out.startswith(f"Pt (Materials Project mp-126): Pt, 1 atoms -> {out_file}")
    assert read_structure(out_file).nat == 1
    with Project.open_or_create(tmp_path / "P") as project:
        (record,) = project.list_structures()
        assert project.get_structure(record.id).provenance["id"] == "mp-126"
    code, _, err = run(capsys, "search", "--get", "mp-126", "-o", str(out_file))
    assert code == 2  # three default databases: which one?
    assert "--get needs one --provider" in err


def test_codes(capsys, fake_qe, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    monkeypatch.setenv("PWGUI_QE_BIN_DIR", str(fake_qe))
    assert run(capsys, "config", "set", "codes.bader.bin_dir", str(tmp_path / "bader"))[0] == 0
    code, out, _ = run(capsys, "codes")
    assert code == 0
    assert "Wannier90: 3.1.0   [codes.wannier90.bin_dir = QE's directory or PATH]" in out
    assert f"  wannier90.x  {fake_qe / 'wannier90.x'}" in out  # found in QE's directory
    assert f"Bader charge analysis: not found   [codes.bader.bin_dir = {tmp_path / 'bader'}]" in out
    assert "To run them: install the bader program" in out
    assert "cite G. Pizzi et al." in out
    _, quick, _ = run(capsys, "codes", "--no-version")
    assert "Wannier90: found" in quick
    _, keys, _ = run(capsys, "config", "keys")
    assert "codes.wannier90.bin_dir" in keys


def test_build_pack_and_xtb(tmp_path, fake_builders, monkeypatch, capsys) -> None:
    from pwgui.core.structure.io import read_structure

    config = Config(packmol_bin_dir=fake_builders, tblite_bin_dir=fake_builders)
    monkeypatch.setattr(Config, "load", classmethod(lambda cls: config))
    box = tmp_path / "box.xyz"
    pack = ["build", "pack", str(box), "--molecule", "H2O:3"]
    assert main([*pack, "--box", "10,10,10", "--project", str(tmp_path / "P")]) == 0
    assert read_structure(box).nat == 9
    assert "3 H2O: H6O3, 9 atoms" in capsys.readouterr().out
    assert main([*pack, "--density", "-1"]) == 1
    assert main([*pack, "--density", "1", "--heights", "2,5"]) != 0
    assert "--around" in capsys.readouterr().err
    more = tmp_path / "more.xyz"
    around = ["build", "pack", str(more), "--molecule", "CO:1", "--around", str(box)]
    assert main([*around, "--heights", "0,9"]) == 0
    assert read_structure(more).nat == 11
    relaxed = tmp_path / "relaxed.xyz"
    assert main(["build", "xtb", str(box), str(relaxed)]) == 0
    assert all(abs(z - 5) < 0.05 for z in read_structure(relaxed).positions[:, 2])
    assert main(["build", "xtb", str(box), str(relaxed), "--steps", "1", "--fmax", "0.001"]) == 0
    assert "Not converged" in capsys.readouterr().err
