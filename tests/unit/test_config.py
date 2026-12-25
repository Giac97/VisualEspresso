# SPDX-License-Identifier: GPL-3.0-or-later
import os
from pathlib import Path

import pytest

from pwgui.config import BUNDLE_FILE, KEYS, Config, default_config_path, qe_default_pseudo_dir
from pwgui.core.codes.registry import CODES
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


# ---------------------------------------------------------------- PWGui's own installation (M8)
@pytest.fixture
def bundle(tmp_path) -> Path:
    prefix = tmp_path / "PWGui"
    for name in ("bin/pw.x", "bin/mpirun", "bin/wannier90.x", "envs/yambo/bin/yambo"):
        path = prefix / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/sh\n")
        path.chmod(0o755)
    manifest = prefix / BUNDLE_FILE
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        'format = 1\n[qe]\nbin_dir = "bin"\nmpirun = "bin/mpirun"\n'
        '[codes.wannier90]\nbin_dir = "bin"\n[codes.yambo]\nbin_dir = "envs/yambo/bin"\n'
        '[codes.environ]\nbin_dir = "envs/environ/bin"\n[codes.other]\nbin_dir = "bin"\n'
    )
    return prefix


def test_bundled_programs_fill_what_is_not_set(bundle) -> None:
    cfg = Config().with_bundle(bundle)
    assert cfg.find_executable("pw.x") == bundle / "bin" / "pw.x"
    assert cfg.mpirun == str(bundle / "bin" / "mpirun")
    assert cfg.find_executable("yambo") == bundle / "envs" / "yambo" / "bin" / "yambo"
    assert cfg.environ_bin_dir is None  # not installed: its directory does not exist
    assert Config().with_bundle(bundle.parent) == Config()  # any other installation


def test_the_users_programs_win_over_the_bundled_ones(bundle, tmp_path) -> None:
    own = tmp_path / "own"
    own.mkdir()
    (own / "pw.x").write_text("#!/bin/sh\n")
    (own / "pw.x").chmod(0o755)
    cfg = Config(qe_bin_dir=own).with_bundle(bundle)
    assert cfg.qe_bin_dir == own
    assert cfg.mpirun is None  # the bundled launcher is of another MPI library
    assert cfg.wannier90_bin_dir == bundle / "bin"  # not next to their QE
    for name in CODES["wannier90"].executables:
        (own / name).write_text("#!/bin/sh\n")
        (own / name).chmod(0o755)
    assert Config(qe_bin_dir=own).with_bundle(bundle).wannier90_bin_dir is None
    assert Config(yambo_bin_dir=own).with_bundle(bundle).yambo_bin_dir == own
    assert Config(mpirun="srun").with_bundle(bundle).mpirun == "srun"


def test_the_bundle_is_used_on_load_and_never_saved(bundle, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("sys.prefix", str(bundle))
    path = tmp_path / "config.toml"
    path.write_text("[qe]\ndefault_nprocs = 2\n")
    assert Config.load(path, {}).qe_bin_dir == bundle / "bin"
    assert Config.load_file(path, {}).qe_bin_dir is None
    assert Config.load(path, {"PWGUI_QE_BIN_DIR": "/opt/qe"}).qe_bin_dir == Path("/opt/qe")


def test_a_damaged_bundle_file_is_ignored(bundle, caplog) -> None:
    (bundle / BUNDLE_FILE).write_text("[qe\n")
    assert Config().with_bundle(bundle) == Config()
    assert "bundled programs are not used" in caplog.text
