# SPDX-License-Identifier: GPL-3.0-or-later
"""Cluster profiles: Config relation, TOML round trip, validation (M4 WP1)."""

from pathlib import Path

import pytest

from pwgui.config import Config
from pwgui.core.remote.profiles import (
    DEFAULT_RUNTIME_ROOT,
    DEFAULT_WORKROOT,
    ClusterProfile,
    default_workroot,
)
from pwgui.errors import ConfigError


def test_defaults() -> None:
    profile = ClusterProfile(name="lab", host="cluster.example")
    assert profile.port is None
    assert profile.workroot == DEFAULT_WORKROOT == "~/pwgui-runs"
    assert profile.runtime_root == DEFAULT_RUNTIME_ROOT == "~/.local/share/pwgui-remote"
    assert profile.setup == ()
    assert profile.python == "python3"
    assert profile.launcher == "srun"
    assert profile.launcher_flag == "-n"
    assert profile.time_limit == "24:00:00"
    assert profile.ranks_per_node == 1
    assert profile.poll_interval_s == 60
    assert profile.control_persist == "8h"
    assert default_workroot("$SCRATCH") == "$SCRATCH/pwgui"
    assert default_workroot(None) == "~/pwgui-runs"


def test_round_trip_through_config(isolated_config) -> None:
    profile = ClusterProfile(
        name="c1",
        host="user@cluster.example",
        port=2222,
        workroot="$SCRATCH/pwgui",
        runtime_root="$SCRATCH/pwgui-remote",
        setup=("module load qe", "module load python"),
        python="python3.11",
        launcher="srun",
        launcher_flag="-n",
        partition="work",
        account="project",
        qos="normal",
        time_limit="1-00:00:00",
        ranks_per_node=2,
        poll_interval_s=30,
        control_persist="4h",
    )
    cfg = Config(qe_bin_dir=Path("/opt/qe"), clusters={"c1": profile})
    path = cfg.save()
    text = path.read_text()
    assert "[clusters.c1]" in text
    assert 'setup = ["module load qe", "module load python"]' in text
    loaded = Config.load_file()
    assert loaded == cfg
    assert loaded.cluster("c1") == profile
    assert loaded.get("qe.bin_dir") == "/opt/qe"
    # editing another key keeps the cluster tables
    saved = loaded.with_value("qe.default_nprocs", "4")
    saved.save()
    assert Config.load_file() == saved
    assert Config.load_file().cluster("c1") == profile


def test_dotted_names_are_quoted(isolated_config) -> None:
    profile = ClusterProfile(name="site.partition", host="h")
    cfg = Config().with_cluster(profile)
    cfg.save()
    assert '[clusters."site.partition"]' in isolated_config.read_text()
    assert Config.load_file().cluster("site.partition") == profile


def test_add_replace_and_remove(isolated_config) -> None:
    first = ClusterProfile(name="c", host="a")
    second = ClusterProfile(name="c", host="b")
    cfg = Config().with_cluster(first)
    assert cfg.with_cluster(second).cluster("c").host == "b"
    assert cfg.without_cluster("c").clusters == {}
    with pytest.raises(ConfigError, match="Unknown cluster"):
        cfg.cluster("nope")
    with pytest.raises(ConfigError, match="Unknown cluster"):
        cfg.without_cluster("nope")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": "bad name", "host": "h"},
        {"name": "", "host": "h"},
        {"name": "c", "host": ""},
        {"name": "c", "host": "user @ host"},
        {"name": "c", "host": "h", "port": 0},
        {"name": "c", "host": "h", "port": 65536},
        {"name": "c", "host": "h", "workroot": " "},
        {"name": "c", "host": "h", "runtime_root": " "},
        {"name": "c", "host": "h", "python": ""},
        {"name": "c", "host": "h", "time_limit": "tomorrow"},
        {"name": "c", "host": "h", "ranks_per_node": 0},
        {"name": "c", "host": "h", "poll_interval_s": 0},
    ],
)
def test_invalid_profiles_rejected(kwargs) -> None:
    with pytest.raises(ConfigError):
        ClusterProfile(**kwargs)


@pytest.mark.parametrize(
    ("content", "match"),
    [
        ('[clusters.c]\nport = "22"\n', "integer"),
        ("[clusters.c]\nhost = 3\n", "string"),
        ('[clusters.c]\nsetup = "module load qe"\n', "list"),
        ("[clusters.c]\nport = true\n", "integer"),
        ('[clusters.c]\nhost = "h"\nunknown = 1\n', None),
    ],
)
def test_loading_validates_tables(isolated_config, caplog, content, match) -> None:
    isolated_config.write_text(content)
    if match is None:
        cfg = Config.load_file()
        assert cfg.cluster("c").host == "h"
        assert "unknown" in caplog.text
    else:
        with pytest.raises(ConfigError, match=match):
            Config.load_file()


def test_host_is_required_in_file(isolated_config) -> None:
    isolated_config.write_text("[clusters.c]\nport = 2222\n")
    with pytest.raises(ConfigError, match="host"):
        Config.load_file()


def test_clusters_must_be_a_table(isolated_config) -> None:
    isolated_config.write_text("clusters = 3\n")
    with pytest.raises(ConfigError, match="table"):
        Config.load_file()
