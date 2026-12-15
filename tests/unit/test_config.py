# SPDX-License-Identifier: GPL-3.0-or-later
import os
from pathlib import Path

import pytest

from pwgui.config import KEYS, Config, default_config_path, qe_default_pseudo_dir
from pwgui.errors import ConfigError


def test_missing_file_gives_defaults(isolated_config) -> None:
    cfg = Config.load()
    assert cfg == Config()
    assert cfg.source == isolated_config


def test_round_trip_through_toml(isolated_config) -> None:
    cfg = Config(
        qe_bin_dir=Path("/opt/qe/bin"),
        mpirun="/usr/lib64/openmpi/bin/mpirun",
        mpirun_args=("--bind-to", "core"),
        default_nprocs=8,
        max_parallel=3,
        pseudo_dirs=(Path("/data/sssp"), Path("/data/dojo dir")),
    )
    written = cfg.save()
    assert written == isolated_config
    assert Config.load_file() == cfg


def test_special_characters_survive(tmp_path) -> None:
    cfg = Config(pseudo_dirs=(Path('/data/quote"and\\back/ünïcode'),))
    path = cfg.save(tmp_path / "c.toml")
    assert Config.load_file(path) == cfg


def test_env_overrides_are_not_saved(isolated_config) -> None:
    Config(default_nprocs=2).save()
    env = {**os.environ, "PWGUI_QE_BIN_DIR": "/env/bin", "PWGUI_PSEUDO_DIRS": f"/a{os.pathsep}/b"}
    effective = Config.load(env=env)
    assert effective.qe_bin_dir == Path("/env/bin")
    assert effective.pseudo_dirs == (Path("/a"), Path("/b"))
    assert Config.load_file(env=env).qe_bin_dir is None


def test_invalid_toml_names_the_file(isolated_config) -> None:
    isolated_config.write_text("[qe\nbin_dir = 3\n")
    with pytest.raises(ConfigError, match="invalid TOML"):
        Config.load_file()


@pytest.mark.parametrize(
    ("content", "match"),
    [
        ("[qe]\ndefault_nprocs = 0\n", "≥ 1"),
        ("[qe]\ndefault_nprocs = true\n", "integer"),
        ("[qe]\nbin_dir = 3\n", "string"),
        ("[pseudos]\ndirs = '/x'\n", "list of strings"),
    ],
)
def test_wrong_types_rejected(isolated_config, content, match) -> None:
    isolated_config.write_text(content)
    with pytest.raises(ConfigError, match=match):
        Config.load_file()


def test_unknown_keys_are_ignored_with_warning(isolated_config, caplog) -> None:
    isolated_config.write_text("[qe]\nfuture_key = 1\n[gui]\ntheme = 'dark'\n")
    assert Config.load_file() == Config()
    assert "qe.future_key" in caplog.text


def test_get_and_with_value() -> None:
    cfg = Config().with_value("qe.mpirun_args", "--bind-to core -x OMP_NUM_THREADS")
    assert cfg.mpirun_args == ("--bind-to", "core", "-x", "OMP_NUM_THREADS")
    assert cfg.get("qe.mpirun_args") == "--bind-to core -x OMP_NUM_THREADS"
    assert Config().with_value("qe.bin_dir", "").qe_bin_dir is None
    with pytest.raises(ConfigError, match="Unknown key"):
        Config().get("qe.nope")
    with pytest.raises(ConfigError, match="default_nprocs"):
        Config().with_value("qe.default_nprocs", "four")


def test_every_key_has_help() -> None:
    assert all(k.help for k in KEYS.values())


def test_default_paths(monkeypatch, tmp_path) -> None:
    assert default_config_path({"PWGUI_CONFIG": str(tmp_path / "x.toml")}) == tmp_path / "x.toml"
    assert qe_default_pseudo_dir({"ESPRESSO_PSEUDO": "/pp"}) == Path("/pp")
    assert qe_default_pseudo_dir({}) == Path.home() / "espresso" / "pseudo"
    assert Config().effective_pseudo_dirs({"ESPRESSO_PSEUDO": "/pp"}) == (Path("/pp"),)


def test_bin_dir_is_authoritative(tmp_path) -> None:
    exe = tmp_path / "pw.x"
    exe.write_text("#!/bin/sh\n")
    cfg = Config(qe_bin_dir=tmp_path)
    assert cfg.find_executable() is None  # not executable yet
    exe.chmod(0o755)
    assert cfg.find_executable() == exe
    assert Config(qe_bin_dir=tmp_path / "empty").find_executable() is None  # no PATH fallback


def test_launcher(tmp_path) -> None:
    assert Config().launcher() is None
    fake = tmp_path / "mpirun"
    fake.write_text("#!/bin/sh\n")
    fake.chmod(0o755)
    assert Config(mpirun=str(fake), mpirun_args=("-x", "A")).launcher() == [str(fake), "-x", "A"]
    with pytest.raises(ConfigError, match="not found"):
        Config(mpirun="/nonexistent/mpirun").launcher()


def test_max_parallel(isolated_config) -> None:
    assert Config().max_parallel == 1
    cfg = Config.load_file().with_value("run.max_parallel", "4")
    assert cfg.max_parallel == 4
    assert cfg.get("run.max_parallel") == "4"
    for bad in ("0", "two"):
        with pytest.raises(ConfigError):
            cfg.with_value("run.max_parallel", bad)
    isolated_config.write_text("[run]\nmax_parallel = 0\n")
    with pytest.raises(ConfigError):
        Config.load_file()
