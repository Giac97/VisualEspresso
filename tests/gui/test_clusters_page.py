# SPDX-License-Identifier: GPL-3.0-or-later
"""Preferences → Clusters (M4 WP5): profile editing and the Test action through the fakes."""

from pathlib import Path

import pytest

from pwgui.config import Config
from pwgui.core.remote.profiles import ClusterProfile
from pwgui.core.remote.ssh import Connection
from pwgui.errors import ConfigError
from pwgui.gui.dialogs.clusters import NEW_NAME, ClustersPage
from pwgui.gui.dialogs.preferences import PreferencesDialog
from pwgui.gui.settings import GuiSettings

pytestmark = pytest.mark.gui

LAB = ClusterProfile(name="lab", host="login.lab.example", partition="work", ranks_per_node=4)


def test_lists_and_loads_profiles(qtbot) -> None:
    page = ClustersPage({"lab": LAB})
    qtbot.addWidget(page)
    assert page.names() == ["lab"]
    assert page.host.text() == "login.lab.example"
    assert page.partition.text() == "work"
    assert page.ranks_per_node.value() == 4
    assert page.profiles() == {"lab": LAB}


def test_edit_add_rename_remove(qtbot) -> None:
    page = ClustersPage({"lab": LAB})
    qtbot.addWidget(page)
    page.host.setText("other.example")
    page.partition.setText("")
    page.setup.setPlainText("module load qe\n\nmodule load openmpi\n")
    page.add_cluster()
    assert page.names() == ["lab", NEW_NAME]
    page.name.setText("gpu")
    page.host.setText("gpu.example")
    page.port.setValue(2222)
    profiles = page.profiles()
    assert set(profiles) == {"gpu", "lab"}
    assert profiles["gpu"].port == 2222
    assert profiles["lab"].host == "other.example"
    assert profiles["lab"].partition is None
    assert profiles["lab"].setup == ("module load qe", "module load openmpi")
    page.remove_cluster()
    assert set(page.profiles()) == {"lab"}


def test_invalid_input_names_the_field(qtbot) -> None:
    page = ClustersPage({"lab": LAB})
    qtbot.addWidget(page)
    page.time_limit.setText("soon")
    with pytest.raises(ConfigError, match="time_limit"):
        page.profiles()
    page.test_button.click()  # shown inline, no connection is attempted
    assert page.status.text().startswith("Error:")


def test_rename_to_existing_name_is_refused(qtbot) -> None:
    page = ClustersPage({"lab": LAB, "gpu": ClusterProfile(name="gpu", host="g.example")})
    qtbot.addWidget(page)
    page.list.setCurrentRow(page.names().index("lab"))
    page.name.setText("gpu")
    with pytest.raises(ConfigError, match="already exists"):
        page.profiles()


def test_preferences_save_profiles(qtbot, isolated_config) -> None:
    dialog = PreferencesDialog(GuiSettings(), Config.load_file())
    qtbot.addWidget(dialog)
    page = dialog.clusters_page
    page.add_cluster()
    page.name.setText("lab")
    page.host.setText("login.lab.example")
    dialog.accept()
    assert Config.load_file().cluster("lab").host == "login.lab.example"
    # and removing it again
    dialog = PreferencesDialog(GuiSettings(), Config.load_file())
    qtbot.addWidget(dialog)
    dialog.clusters_page.remove_cluster()
    dialog.accept()
    assert "lab" not in Config.load_file().clusters


def test_test_button_logs_in_and_checks_python(qtbot, fake_remote, tmp_path: Path) -> None:
    page = ClustersPage(
        {"lab": LAB},
        connection_factory=lambda p: Connection(p, runtime_dir=tmp_path / "ssh"),
    )
    qtbot.addWidget(page)
    page.test_button.click()
    qtbot.waitUntil(lambda: page.status.text().startswith(("Connected", "Error")), timeout=30000)
    assert page.status.text().startswith("Connected to login.lab.example; Python 3.")


def test_test_button_reads_the_login_node_pw_version(qtbot, fake_remote, tmp_path: Path) -> None:
    exe = tmp_path / "mod" / "pw.x"
    exe.parent.mkdir()
    exe.write_text('#!/bin/sh\necho "     Program PWSCF v.7.5 starts on 22Dec2026"\nexit 1\n')
    exe.chmod(0o755)
    profile = ClusterProfile(
        name="lab", host="h.example", setup=(f"export PATH={exe.parent}:$PATH",)
    )
    page = ClustersPage(
        {"lab": profile},
        connection_factory=lambda p: Connection(p, runtime_dir=tmp_path / "ssh"),
    )
    qtbot.addWidget(page)
    page.test_button.click()
    qtbot.waitUntil(lambda: page.status.text().startswith(("Connected", "Error")), timeout=30000)
    assert "pw.x: PWSCF 7.5" in page.status.text()
    assert page.test_button.isEnabled()


def test_renaming_then_selecting_another_renames_the_right_entry(qtbot) -> None:
    page = ClustersPage({"lab": LAB, "gpu": ClusterProfile(name="gpu", host="g.example")})
    qtbot.addWidget(page)
    page.list.setCurrentRow(page.names().index("lab"))
    page.name.setText("lab2")
    page.list.setCurrentRow(page.names().index("gpu"))
    assert sorted(page.names()) == ["gpu", "lab2"]
    assert page.name.text() == "gpu"
    assert page.host.text() == "g.example"
    assert set(page.profiles()) == {"gpu", "lab2"}
