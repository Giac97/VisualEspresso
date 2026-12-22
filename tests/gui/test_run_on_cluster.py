# SPDX-License-Identifier: GPL-3.0-or-later
"""Run on a cluster from the setup dialog (M4 WP5): the Slurm fields, the job.sh preview, the
run request, and a submission through the job manager with the offline fakes."""

from __future__ import annotations

import os
import shlex
import sys
from pathlib import Path

import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.remote.jobs import RemoteJob
from pwgui.core.remote.profiles import ClusterProfile
from pwgui.core.remote.runtime import package_hash, runtime_dir
from pwgui.core.run.local import RunSpec
from pwgui.core.structure.model import Structure
from pwgui.gui.dialogs.calc_setup import CalculationSetupDialog
from pwgui.gui.jobs import JobManager

pytestmark = [pytest.mark.gui, pytest.mark.skipif(sys.platform == "win32", reason="POSIX scripts")]

DATA = Path(__file__).parents[1] / "data"
PAW = "Si.pbe-n-kjpaw_psl.1.0.0.UPF"
LAB = ClusterProfile(
    name="lab",
    host="login.lab.example",
    partition="work",
    account="proj",
    time_limit="12:00:00",
    ranks_per_node=4,
)


@pytest.fixture
def dialog(qtbot):
    config = Config(clusters={"lab": LAB})
    d = CalculationSetupDialog(
        Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si"), config
    )
    qtbot.addWidget(d)
    return d


def choose(d: CalculationSetupDialog, data: str) -> None:
    d.target.setCurrentIndex(d.target.findData(data))


def test_clusters_are_run_targets(dialog) -> None:
    data = [dialog.target.itemData(i) for i in range(dialog.target.count())]
    assert data == ["local", "cluster:lab", "export"]
    assert dialog.cluster_profile() is None
    assert dialog.cluster_box.isHidden()


def test_cluster_fields_are_prefilled_from_the_profile(dialog) -> None:
    choose(dialog, "cluster:lab")
    assert not dialog.cluster_box.isHidden()
    assert dialog.time_limit.text() == "12:00:00"
    assert dialog.partition.text() == "work"
    assert dialog.account.text() == "proj"
    assert dialog.nprocs.value() == 4  # the profile's ranks per node
    assert dialog.nprocs.maximum() > (os.cpu_count() or 1)  # not limited by this computer
    assert dialog.cluster_profile().time_limit == "12:00:00"
    choose(dialog, "local")
    assert dialog.cluster_box.isHidden()
    assert dialog.nprocs.maximum() == max(1, os.cpu_count() or 1)


def test_job_script_preview_follows_the_fields(dialog) -> None:
    choose(dialog, "cluster:lab")
    dialog.refresh()
    tabs = [dialog.preview_tabs.tabText(i) for i in range(dialog.preview_tabs.count())]
    assert tabs[-1] == "job.sh"
    script = dialog.preview_tabs.widget(len(tabs) - 1).toPlainText()
    assert "#SBATCH --partition=work" in script
    assert "#SBATCH --time=12:00:00" in script
    dialog.partition.setText("gpu")
    dialog.time_limit.setText("1-00:00:00")
    dialog.nodes.setValue(2)
    dialog.refresh()
    script = dialog.preview_tabs.widget(dialog.preview_tabs.count() - 1).toPlainText()
    assert "#SBATCH --partition=gpu" in script
    assert "#SBATCH --time=1-00:00:00" in script
    assert "#SBATCH --nodes=2" in script
    assert "srun -n 4 pw.x" in dialog.command_label.text()
    choose(dialog, "local")
    dialog.refresh()
    assert "job.sh" not in [
        dialog.preview_tabs.tabText(i) for i in range(dialog.preview_tabs.count())
    ]


def test_bad_time_limit_blocks_run(dialog) -> None:
    choose(dialog, "cluster:lab")
    dialog.time_limit.setText("soon")
    dialog.refresh()
    assert any(i.code == "resources.time_limit" for i in dialog.current_issues)
    assert not dialog.run_button.isEnabled()
    assert dialog._issue_labels["resources.time_limit"].text().startswith("Error:")
    dialog.time_limit.setText("02:00:00")
    dialog.refresh()
    assert not any(i.code == "resources.time_limit" for i in dialog.current_issues)
    assert dialog.run_button.isEnabled()  # no local pw.x needed to submit to a cluster


def test_run_request_carries_cluster_time_and_nodes(dialog) -> None:
    choose(dialog, "cluster:lab")
    dialog.time_limit.setText("02:00:00")
    dialog.account.setText("")
    dialog.nodes.setValue(3)
    dialog.refresh()
    dialog.run_button.click()
    _calc, spec = dialog.run_request
    assert spec.timeout_s == 7200
    assert spec.nprocs == 4
    assert dialog.run_cluster.account is None
    assert dialog.run_cluster.name == "lab"
    assert dialog.run_nodes == 3


def test_local_run_request_has_no_cluster(dialog, fake_qe) -> None:
    dialog.config = dialog.config.with_value("qe.bin_dir", str(fake_qe))
    dialog.refresh()
    dialog.run_button.click()
    assert dialog.run_cluster is None
    assert dialog.run_nodes is None
    assert dialog.run_request is not None
    assert dialog.run_request[1].timeout_s is None


def test_job_manager_submits_to_the_cluster(qtbot, tmp_path, fake_remote, fake_qe, monkeypatch):
    monkeypatch.setenv("PATH", f"{fake_qe}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("PWGUI_FAKE", "sleep")
    monkeypatch.setenv("PWGUI_FAKE_SLEEP", "1")
    monkeypatch.setenv("FAKE_REMOTE_SBATCH_OUT", "5150")
    monkeypatch.setenv("FAKE_REMOTE_SQUEUE_OUT", "5150|RUNNING|None")
    profile = ClusterProfile(
        name="lab",
        host="cluster.example",
        workroot=str(tmp_path / "remote-runs"),
        runtime_root=str(tmp_path / "remote-runtime"),
        poll_interval_s=1,
    )
    root = Path(runtime_dir(profile, package_hash()))
    python = root / "venv" / "bin" / "python"
    python.parent.mkdir(parents=True, exist_ok=True)
    python.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n', encoding="utf-8")
    python.chmod(0o755)
    (root / ".installed").write_text("installed\n", encoding="utf-8")
    Path(os.environ["PWGUI_CONFIG"]).write_text(Config(clusters={"lab": profile}).to_toml())
    library = PseudoLibrary([DATA / "pseudos"])
    library.refresh()
    structure = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    calc = PwCalculation.default_scf(structure, {"Si": library.get(PAW)})

    manager = JobManager(Config.load())
    job = manager.submit(calc, RunSpec(nprocs=1), "Si", tmp_path / "gui-job", cluster=profile)
    qtbot.waitUntil(lambda: isinstance(job.local, RemoteJob), timeout=20000)
    assert job.status == "running"
    assert (tmp_path / "gui-job" / "remote.json").exists()
    assert job.local.submission.job_id == "5150"
    assert any(c["program"] == "sbatch" for c in fake_remote.calls())
    # a cluster job does not take one of the local parallel slots
    assert sum(1 for j in manager.running() if j.cluster is None) == 0
    manager.stop(job)
    manager.shutdown()
