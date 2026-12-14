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
