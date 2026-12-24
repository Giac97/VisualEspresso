# SPDX-License-Identifier: GPL-3.0-or-later
"""config.toml across versions: format number, migration, backups and unknown keys (M8 WP5)."""

import tomllib

import pytest

import pwgui.config as config_module
from pwgui.config import Config
from pwgui.core.settings_format import add_number, backup, migrate
from pwgui.errors import ConfigError

OLD = """# my notes
[qe]
default_nprocs = 4

[clusters.lab]
host = "me@lab.example.org"
"""
FUTURE = """format = 99
telescope = "wide"
when = 2030-01-02T03:04:05
[qe]
default_nprocs = 6
mpirun = { path = "/x", kind = "new" }
future = [1.5, true, { a = "b" }]
[qe.nested]
x = 1
[codes.bader]
bin_dir = "/opt/bader"
speed = 3
[codes."new code"]
bin_dir = "/opt/new"
[codes]
loose = 1
[gui]
"odd key" = 2
[gui.deep]
y = "z"
[clusters.lab]
host = "lab"
gpus = 4
[clusters.changed]
host = 17
"""


def backups(path):
    return sorted(p.name for p in path.parent.iterdir() if p.name.endswith(".bak"))


@pytest.fixture
def two_steps(monkeypatch):
    """A later version, in which qe.default_nprocs was called qe.ranks before."""

    def rename(data):
        qe = dict(data.get("qe", {}))
        if "ranks" in qe:
            qe["default_nprocs"] = qe.pop("ranks")
        return {**data, "qe": qe}

    monkeypatch.setattr(config_module, "MIGRATIONS", [add_number, rename])


def test_a_file_without_a_number_loads_and_stays(isolated_config) -> None:
    isolated_config.write_text(OLD)
    config = Config.load()
    assert config.default_nprocs == 4
    assert config.cluster("lab").host == "me@lab.example.org"
    assert isolated_config.read_text() == OLD  # loading alone changes nothing
    assert backups(isolated_config) == []


def test_the_first_save_copies_the_old_file_once(isolated_config) -> None:
    isolated_config.write_text(OLD)
    Config.load_file().with_value("qe.default_nprocs", "5").save()
    assert tomllib.loads(isolated_config.read_text())["format"] == 1
    assert Config.load_file().default_nprocs == 5
    assert backups(isolated_config) == ["config.toml.format-0.bak"]
    assert (isolated_config.parent / "config.toml.format-0.bak").read_text() == OLD
    Config.load_file().with_value("qe.default_nprocs", "6").save()
    assert len(backups(isolated_config)) == 1


def test_a_new_file_needs_no_backup(isolated_config) -> None:
    Config(default_nprocs=2).save()
    Config(default_nprocs=3).save()
    assert backups(isolated_config) == []


def test_steps_run_from_the_files_format(isolated_config, two_steps) -> None:
    isolated_config.write_text("format = 1\n[qe]\nranks = 7\n")
    assert Config.load_file().default_nprocs == 7
    Config.load_file().save()
    data = tomllib.loads(isolated_config.read_text())
    assert (data["format"], data["qe"]["default_nprocs"], "ranks" in data["qe"]) == (2, 7, False)
    assert backups(isolated_config) == ["config.toml.format-1.bak"]


def test_steps_do_not_run_twice(isolated_config, two_steps) -> None:
    isolated_config.write_text("format = 2\n[qe]\nranks = 7\n")
    assert Config.load_file().default_nprocs == 1


def test_migrate_without_steps_left() -> None:
    assert migrate({"format": 1, "a": 2}, 1, [add_number]) == {"a": 2}
    assert migrate({"format": 9, "a": 2}, 9, [add_number]) == {"a": 2}


def test_a_newer_file_is_read_as_far_as_possible(isolated_config, caplog) -> None:
    isolated_config.write_text(FUTURE)
    config = Config.load_file()
    assert "newer version of PWGui" in caplog.text
    assert config.default_nprocs == 6
    assert config.mpirun is None  # its meaning changed: the default
    assert "'qe.mpirun'" in caplog.text
    assert list(config.clusters) == ["lab"]
    assert isolated_config.read_text() == FUTURE


def test_a_newer_file_is_copied_and_keeps_its_unknown_keys(isolated_config) -> None:
    isolated_config.write_text(FUTURE)
    before = tomllib.loads(FUTURE)
    Config.load_file().with_value("qe.default_nprocs", "8").save()
    assert (isolated_config.parent / "config.toml.format-99.bak").read_text() == FUTURE
    after = tomllib.loads(isolated_config.read_text())
    assert after["format"] == 1
    assert after["qe"]["default_nprocs"] == 8
    for key in ("telescope", "when", "gui"):
        assert after[key] == before[key]
    for key in ("future", "nested"):
        assert after["qe"][key] == before["qe"][key]
    assert after["codes"]["bader"] == {"bin_dir": "/opt/bader", "speed": 3}
    assert after["codes"]["new code"] == {"bin_dir": "/opt/new"}
    assert after["codes"]["loose"] == 1
    assert after["clusters"]["lab"]["gpus"] == 4
    # and once more, now as a file of this version
    Config.load_file().save()
    assert tomllib.loads(isolated_config.read_text()) == after


def test_unknown_keys_of_a_removed_cluster_go_with_it(isolated_config) -> None:
    isolated_config.write_text('[clusters.lab]\nhost = "lab"\ngpus = 4\n')
    Config.load_file().without_cluster("lab").save()
    assert "clusters" not in tomllib.loads(isolated_config.read_text())


def test_a_wrong_type_is_still_an_error_in_this_format(isolated_config) -> None:
    isolated_config.write_text("format = 1\n[qe]\nmpirun = 3\n")
    with pytest.raises(ConfigError, match=r"qe\.mpirun"):
        Config.load_file()


@pytest.mark.parametrize(
    "text", ["qe = 3\n", "codes = 3\n", "[codes]\nbader = 3\n", "[[qe]]\na=1\n"]
)
def test_a_value_in_the_place_of_a_table_does_not_spoil_the_file(isolated_config, text) -> None:
    isolated_config.write_text(text)
    Config.load_file().save()
    assert Config.load_file() == Config()


@pytest.mark.parametrize("number", ["'two'", "true", "-1", "1.5"])
def test_a_bad_number_is_an_error(isolated_config, number) -> None:
    isolated_config.write_text(f"format = {number}\n")
    with pytest.raises(ConfigError, match="format"):
        Config.load_file()


@pytest.mark.parametrize("content", [b"[qe\n", b"\xff\xfe"])
def test_an_unreadable_file_is_copied_before_it_is_replaced(isolated_config, content) -> None:
    isolated_config.write_bytes(content)
    with pytest.raises(ConfigError, match="invalid TOML"):
        Config.load_file()
    Config(source=isolated_config).save()  # as Preferences does
    assert (isolated_config.parent / "config.toml.unreadable.bak").read_bytes() == content


def test_backups_never_replace_each_other(tmp_path) -> None:
    path = tmp_path / "c.toml"
    copies = []
    for text in ("a", "a", "b", "b", "c"):
        path.write_text(text)
        copies.append(backup(path, "format-0").name)
    assert copies == [
        "c.toml.format-0.bak",
        "c.toml.format-0.bak",
        "c.toml.format-0-2.bak",
        "c.toml.format-0-2.bak",
        "c.toml.format-0-3.bak",
    ]
