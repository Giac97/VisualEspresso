# SPDX-License-Identifier: GPL-3.0-or-later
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
