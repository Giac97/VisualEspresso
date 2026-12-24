# SPDX-License-Identifier: GPL-3.0-or-later
"""Remote jobs in the GUI (M4 WP4): the job manager polls one Slurm query per cluster, syncs
running mirrors, fetches final ones, reattaches after a restart and records project results.
All ssh/rsync/Slurm/QE tools are the offline fakes; fake sbatch runs the job script locally."""

from __future__ import annotations

import os
import shlex
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.project.store import Project
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.remote.jobs import (
    RemoteJob,
    RemoteSubmission,
    RemoteWorkflowJob,
    read_remote,
    submit_remote,
    write_remote,
)
from pwgui.core.remote.profiles import ClusterProfile
from pwgui.core.remote.runtime import runtime_dir
from pwgui.core.remote.ssh import Connection
from pwgui.core.run.jobfile import read_job, write_job
from pwgui.core.run.local import RunSpec, attach
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.recipes import plan_workflow
from pwgui.gui.jobs import JobManager
from pwgui.gui.main_window import MainWindow
from pwgui.units import RY_EV

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell scripts"),
]

DATA = Path(__file__).parents[1] / "data"
DIGEST = "c" * 64
PAW = "Si.pbe-n-kjpaw_psl.1.0.0.UPF"
JOB_ID = "9001"


def make_profile(tmp_path: Path, *, poll_interval_s: int = 1) -> ClusterProfile:
    return ClusterProfile(
        name="lab",
        host="cluster.example",
        workroot=str(tmp_path / "remote-runs"),
        runtime_root=str(tmp_path / "remote-runtime"),
        launcher="srun",
        time_limit="24:00:00",
        poll_interval_s=poll_interval_s,
    )


def install_real_runtime(profile: ClusterProfile, digest: str = DIGEST) -> None:
    root = Path(runtime_dir(profile, digest))
    python = root / "venv" / "bin" / "python"
    python.parent.mkdir(parents=True, exist_ok=True)
    python.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n', encoding="utf-8")
    python.chmod(0o755)
    (root / ".installed").write_text("installed\n", encoding="utf-8")


def wait_for(predicate, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition not reached in time")
        time.sleep(0.05)


@pytest.fixture
def remote(tmp_path, fake_remote, fake_qe, monkeypatch):
    """A configured cluster profile, a runtime, a Si calculation and fake tool environment."""
    monkeypatch.setenv("PATH", f"{fake_qe}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("PWGUI_FAKE", "sleep")
    monkeypatch.setenv("PWGUI_FAKE_SLEEP", "1.2")
    monkeypatch.setenv("FAKE_REMOTE_SBATCH_OUT", JOB_ID)
    monkeypatch.setenv("FAKE_REMOTE_SQUEUE_OUT", f"{JOB_ID}|RUNNING|None")
    profile = make_profile(tmp_path)
    install_real_runtime(profile)
    config_path = Path(os.environ["PWGUI_CONFIG"])
    Config(clusters={"lab": profile}).save(config_path)
    library = PseudoLibrary([DATA / "pseudos"])
    library.refresh()
    structure = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    calc = PwCalculation.default_scf(structure, {"Si": library.get(PAW)})
    conn = Connection(profile, runtime_dir=tmp_path / "ssh-control")
    spec = RunSpec(nprocs=1)

    def submit(workdir: Path, job_id: str = JOB_ID) -> RemoteSubmission:
        monkeypatch.setenv("FAKE_REMOTE_SBATCH_OUT", job_id)
        return submit_remote(
            calc,
            profile,
            spec,
            connection=conn,
            workdir=workdir,
            digest=DIGEST,
            name="Si remote",
        )

    def submit_workflow(workdir: Path, job_id: str = JOB_ID) -> RemoteSubmission:
        monkeypatch.setenv("FAKE_REMOTE_SBATCH_OUT", job_id)
        workflow = plan_workflow(calc, ["dos"], name="Si dos")
        return submit_remote(
            workflow,
            profile,
            spec,
            connection=conn,
            workdir=workdir,
            digest=DIGEST,
            name="Si dos",
        )

    return SimpleNamespace(
        profile=profile,
        library=library,
        calc=calc,
        conn=conn,
        spec=spec,
        submit=submit,
        submit_workflow=submit_workflow,
        remote_log=fake_remote,
    )


def make_fake_mirror(
    tmp_path: Path,
    profile: ClusterProfile,
    job_id: str,
    *,
    state: str = "running",
    local_state: str | None = None,
) -> Path:
    """A local mirror whose remote directory only has job.json/pw.out (no real submission)."""
    local = tmp_path / f"mirror-{job_id}"
    remote = Path(profile.workroot) / local.name
    remote.mkdir(parents=True, exist_ok=True)
    local.mkdir(parents=True, exist_ok=True)
    record = {
        "format": 1,
        "kind": "single",
        "state": state,
        "name": f"job {job_id}",
        "program": "pw.x",
        "submitted": time.time() - 5,
    }
    write_job(remote, record)
    write_job(local, {**record, "state": local_state or state})
    (remote / "pw.out").write_text("Program PWSCF v.7.5 starts on\n", encoding="utf-8")
    submission = RemoteSubmission(
        workdir=local,
        profile=profile.name,
        host=profile.host,
        remote_dir=str(remote),
        job_id=job_id,
        cluster=None,
        script="job.sh",
        kind="single",
        name=f"job {job_id}",
        submitted=time.time() - 5,
    )
    write_remote(local, submission)
    return local


def test_job_manager_polls_syncs_and_fetches_a_remote_run(
    qtbot, remote, tmp_path, fake_remote, monkeypatch
) -> None:
    workdir = tmp_path / "remote-si"
    finish = tmp_path / "finish"  # the run ends when the test says so, however slow the machine
    monkeypatch.setenv("PWGUI_FAKE_UNTIL", str(finish))
    submission = remote.submit(workdir)
    remote_dir = Path(submission.remote_dir)
    wait_for(lambda: read_job(remote_dir).get("state") == "running")
    wait_for(lambda: (remote_dir / "pw.out").exists() and (remote_dir / "pw.out").stat().st_size)
    (remote_dir / "wfc1.dat").write_bytes(b"wavefunction")

    manager = JobManager(Config.load())
    manager.job_output.connect(manager.record_output)
    local = attach(workdir)
    assert isinstance(local, RemoteJob)
    job = manager.adopt(local, "Si remote", spec=remote.spec)
    assert job.local is local
    # While running: one cluster poll syncs job.json and the live pw.out into the monitor.
    qtbot.waitUntil(lambda: any("Program PWSCF" in line for line in job.output), timeout=10000)
    assert job.status == "running"
    assert not job.disconnected
    assert any(c["program"] == "squeue" for c in fake_remote.calls())
    assert read_job(workdir)["state"] == "running"
    finish.touch()

    # The job finishes; the mirror is fetched once (no wavefunctions) and collected.
    wait_for(lambda: read_job(remote_dir).get("state") == "done")
    monkeypatch.delenv("FAKE_REMOTE_SQUEUE_OUT")
    monkeypatch.setenv("FAKE_REMOTE_SACCT_OUT", f"{JOB_ID}|COMPLETED|0:0|None")
    qtbot.waitUntil(lambda: job.finished, timeout=15000)
    assert job.status == "done", job.message
    assert job.results is not None
    assert job.results.energy_ev == pytest.approx(-93.45129406 * RY_EV, rel=1e-6)
    assert "JOB DONE." in "\n".join(job.output)
    assert read_remote(workdir).complete is True
    assert (workdir / "out" / "pwgui.save" / "data-file-schema.xml").is_file()
    assert not (workdir / "wfc1.dat").exists()
    assert (remote_dir / "wfc1.dat").exists()
    manager.shutdown()


def test_job_manager_queries_slurm_once_per_cluster(
    qtbot, remote, tmp_path, fake_remote, monkeypatch
) -> None:
    monkeypatch.setenv("FAKE_REMOTE_SQUEUE_OUT", "8001|RUNNING|None\n8002|RUNNING|None")
    profile = make_profile(tmp_path, poll_interval_s=60)
    Path(os.environ["PWGUI_CONFIG"]).write_text(Config(clusters={"lab": profile}).to_toml())
    a = make_fake_mirror(tmp_path, profile, "8001", local_state="submitted")
    b = make_fake_mirror(tmp_path, profile, "8002", local_state="submitted")
    manager = JobManager(Config.load())
    ja = manager.adopt(attach(a), "a")
    jb = manager.adopt(attach(b), "b")
    # Both mirrors get synced, but by one squeue call for the whole cluster.
    qtbot.waitUntil(lambda: len(fake_remote.calls("rsync")) >= 4, timeout=10000)
    assert len(fake_remote.calls("squeue")) == 1
    assert all(c["program"] != "sacct" for c in fake_remote.calls())
    assert read_job(a)["state"] == "running"
    assert read_job(b)["state"] == "running"
    assert ja.status == jb.status == "running"
    manager.shutdown()


def test_disconnected_cluster_never_prompts_and_recovers(
    qtbot, remote, tmp_path, fake_remote, monkeypatch
) -> None:
    monkeypatch.setenv("FAKE_REMOTE_SQUEUE_OUT", "8003|RUNNING|None")
    profile = make_profile(tmp_path, poll_interval_s=1)
    Path(os.environ["PWGUI_CONFIG"]).write_text(Config(clusters={"lab": profile}).to_toml())
    local = make_fake_mirror(tmp_path, profile, "8003")
    monkeypatch.setenv("FAKE_REMOTE_SSH_FAIL", "ssh: connect to host cluster.example: refused")
    manager = JobManager(Config.load())
    job = manager.adopt(attach(local), "j")
    qtbot.waitUntil(lambda: job.disconnected, timeout=8000)
    assert job.status == "running"
    assert job.message.startswith("disconnected:")
    assert all("BatchMode=yes" in c["argv"] for c in fake_remote.calls("ssh"))

    # The connection comes back: the next interval clears the banner without a login dialog.
    monkeypatch.delenv("FAKE_REMOTE_SSH_FAIL")
    qtbot.waitUntil(lambda: not job.disconnected, timeout=8000)
    manager.shutdown()


def test_remote_job_reattached_by_a_new_job_manager(
    qtbot, remote, tmp_path, fake_remote, monkeypatch
) -> None:
    workdir = tmp_path / "remote-gap"
    submission = remote.submit(workdir)
    remote_dir = Path(submission.remote_dir)
    wait_for(lambda: read_job(remote_dir).get("state") == "running")
    wait_for(lambda: (remote_dir / "pw.out").exists() and (remote_dir / "pw.out").stat().st_size)
    first = JobManager(Config.load())
    first.job_output.connect(first.record_output)
    job = first.adopt(attach(workdir), "Si remote", spec=remote.spec)
    qtbot.waitUntil(lambda: any("Program PWSCF" in line for line in job.output), timeout=10000)
    # "Close the GUI": polling stops, but the remote job keeps running.
    first.shutdown()
    wait_for(lambda: read_job(remote_dir).get("state") == "done")
    monkeypatch.delenv("FAKE_REMOTE_SQUEUE_OUT")
    monkeypatch.setenv("FAKE_REMOTE_SACCT_OUT", f"{JOB_ID}|COMPLETED|0:0|None")

    second = JobManager(Config.load())
    second.job_output.connect(second.record_output)
    again = attach(workdir)
    assert isinstance(again, RemoteJob)
    job2 = second.adopt(again, "Si remote", spec=remote.spec)
    qtbot.waitUntil(lambda: job2.finished, timeout=15000)
    assert job2.status == "done", job2.message
    assert (workdir / "out" / "pwgui.save" / "data-file-schema.xml").is_file()
    assert job2.results is not None
    second.shutdown()


def _project_with_remote_calc(remote, tmp_path, monkeypatch) -> tuple[Path, str, Path]:
    project = Project.create(tmp_path / "Study")
    calc_id = project.add_calculation(remote.calc, "Si remote", md5=remote.library.md5)
    workdir = project.calc_dir(calc_id)
    submission = remote.submit(workdir)
    project.mark_submitted(calc_id, remote.spec, "running")
    root = project.root
    project.close()
    return root, calc_id, Path(submission.remote_dir)


def test_project_open_reattaches_remote_job_and_records_it(
    qtbot, remote, tmp_path, monkeypatch
) -> None:
    root, calc_id, remote_dir = _project_with_remote_calc(remote, tmp_path, monkeypatch)
    wait_for(lambda: read_job(remote_dir).get("state") == "running")
    wait_for(lambda: (remote_dir / "pw.out").exists() and (remote_dir / "pw.out").stat().st_size)
    monkeypatch.setattr(MainWindow, "ask_quit_with_jobs", lambda self, active: "leave")
    window = MainWindow()
    qtbot.addWidget(window)
    window.open_project(root)
    qtbot.waitUntil(lambda: len(window.job_manager.jobs) == 1, timeout=10000)
    (job,) = window.job_manager.jobs
    assert isinstance(job.local, RemoteJob)
    assert job.project_calc == (root, calc_id)
    assert job.status == "running"
    qtbot.waitUntil(lambda: any("Program PWSCF" in line for line in job.output), timeout=10000)

    wait_for(lambda: read_job(remote_dir).get("state") == "done")
    monkeypatch.delenv("FAKE_REMOTE_SQUEUE_OUT")
    monkeypatch.setenv("FAKE_REMOTE_SACCT_OUT", f"{JOB_ID}|COMPLETED|0:0|None")
    qtbot.waitUntil(lambda: job.finished, timeout=15000)
    assert job.status == "done", job.message
    qtbot.waitUntil(
        lambda: window.project.get_calculation(calc_id).status == "finished", timeout=5000
    )
    record = window.project.get_calculation(calc_id)
    assert record.energy_ev is not None
    assert read_remote(job.workdir).complete is True
    window.close_project()
    window.job_manager.shutdown()


def test_remote_job_finished_while_closed_is_recorded_on_project_open(
    qtbot, remote, tmp_path, monkeypatch
) -> None:
    root, calc_id, remote_dir = _project_with_remote_calc(remote, tmp_path, monkeypatch)
    workdir = root / "calcs" / calc_id
    wait_for(lambda: read_job(remote_dir).get("state") == "done")
    monkeypatch.delenv("FAKE_REMOTE_SQUEUE_OUT")
    monkeypatch.setenv("FAKE_REMOTE_SACCT_OUT", f"{JOB_ID}|COMPLETED|0:0|None")
    monkeypatch.setattr(MainWindow, "ask_quit_with_jobs", lambda self, active: "leave")
    window = MainWindow()
    qtbot.addWidget(window)
    window.open_project(root)
    qtbot.waitUntil(
        lambda: window.project.get_calculation(calc_id).status == "finished", timeout=10000
    )
    assert window.job_manager.jobs == []  # fetched, collected and recorded, nothing to follow
    record = window.project.get_calculation(calc_id)
    assert record.energy_ev == pytest.approx(-93.45129406 * RY_EV, rel=1e-6)
    assert read_remote(workdir).complete is True
    assert (workdir / "out" / "pwgui.save" / "data-file-schema.xml").is_file()
    window.close_project()
    window.job_manager.shutdown()


def _project_with_remote_workflow(remote, tmp_path, monkeypatch) -> tuple[Path, str, Path]:
    workflow = plan_workflow(remote.calc, ["dos"], name="Si dos")
    project = Project.create(tmp_path / "Study")
    wf_id = project.add_workflow(workflow, "Si dos", md5=remote.library.md5)
    workdir = project.workflow_dir(wf_id)
    submission = remote.submit_workflow(workdir)
    project.mark_workflow_submitted(wf_id, remote.spec, "running")
    root = project.root
    project.close()
    return root, wf_id, Path(submission.remote_dir)


def test_project_open_adopts_running_remote_workflow_and_records_it(
    qtbot, remote, tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("PWGUI_FAKE_SLEEP", "3.0")
    root, wf_id, remote_dir = _project_with_remote_workflow(remote, tmp_path, monkeypatch)
    wait_for(lambda: read_job(remote_dir).get("state") == "running")
    monkeypatch.setattr(MainWindow, "ask_quit_with_jobs", lambda self, active: "leave")
    window = MainWindow()
    qtbot.addWidget(window)
    window.open_project(root)
    qtbot.waitUntil(
        lambda: (
            bool(window.job_manager.jobs)
            and isinstance(window.job_manager.jobs[0].local, RemoteWorkflowJob)
        ),
        timeout=15000,
    )
    (job,) = window.job_manager.jobs
    assert job.project_workflow == (root, wf_id)
    assert job.status in ("submitted", "running")

    def finished() -> bool:
        if read_job(remote_dir).get("state") == "done" and "FAKE_REMOTE_SQUEUE_OUT" in os.environ:
            monkeypatch.delenv("FAKE_REMOTE_SQUEUE_OUT")
            monkeypatch.setenv("FAKE_REMOTE_SACCT_OUT", f"{JOB_ID}|COMPLETED|0:0|None")
        return job.finished

    qtbot.waitUntil(finished, timeout=40000)
    assert job.status == "done", job.message
    qtbot.waitUntil(lambda: window.project.get_workflow(wf_id).status == "finished", timeout=10000)
    steps = {c.step: c.status for c in window.project.workflow_steps(wf_id)}
    assert steps == {"scf": "finished", "nscf": "finished", "dos": "finished"}
    assert read_remote(job.workdir).complete is True
    assert (job.workdir / "steps" / "scf" / "out").is_dir()
    window.close_project()
    window.job_manager.shutdown()


def test_remote_workflow_finished_while_closed_is_recorded_on_project_open(
    qtbot, remote, tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("PWGUI_FAKE_SLEEP", "0.1")
    root, wf_id, remote_dir = _project_with_remote_workflow(remote, tmp_path, monkeypatch)
    wait_for(lambda: read_job(remote_dir).get("state") == "done")
    (remote_dir / "steps" / "scf" / "out" / "pwgui.save" / "wfc1.dat").write_bytes(b"wave")
    monkeypatch.delenv("FAKE_REMOTE_SQUEUE_OUT")
    monkeypatch.setenv("FAKE_REMOTE_SACCT_OUT", f"{JOB_ID}|COMPLETED|0:0|None")
    monkeypatch.setattr(MainWindow, "ask_quit_with_jobs", lambda self, active: "leave")
    window = MainWindow()
    qtbot.addWidget(window)
    window.open_project(root)
    qtbot.waitUntil(lambda: window.project.get_workflow(wf_id).status == "finished", timeout=15000)
    assert window.job_manager.jobs == []
    workdir = root / "calcs" / wf_id
    assert read_remote(workdir).complete is True
    assert (workdir / "steps" / "scf" / "out" / "pwgui.save" / "data-file-schema.xml").is_file()
    assert not (workdir / "steps" / "scf" / "out" / "pwgui.save" / "wfc1.dat").exists()
    steps = {c.step: c for c in window.project.workflow_steps(wf_id)}
    assert steps["scf"].energy_ev == pytest.approx(-93.45129406 * RY_EV, rel=1e-6)
    window.close_project()
    window.job_manager.shutdown()


# ---------------------------------------------------------------------- WP5: panel and monitor
def _adopt(qtbot, tmp_path, profile, job_id, *, state="running", local_state=None):
    from pwgui.gui.widgets.jobs_panel import JobsPanel

    Path(os.environ["PWGUI_CONFIG"]).write_text(Config(clusters={"lab": profile}).to_toml())
    local = make_fake_mirror(tmp_path, profile, job_id, state=state, local_state=local_state)
    manager = JobManager(Config.load())
    panel = JobsPanel(None, manager)
    qtbot.addWidget(panel)
    job = manager.adopt(attach(local), f"job {job_id}")
    return manager, panel, job, local


def test_panel_shows_cluster_slurm_id_and_queue_state(
    qtbot, remote, tmp_path, fake_remote, monkeypatch
) -> None:
    monkeypatch.setenv("FAKE_REMOTE_SQUEUE_OUT", "8101|PENDING|Priority")
    manager, panel, _job, _local = _adopt(
        qtbot, tmp_path, remote.profile, "8101", state="submitted"
    )
    assert panel.model.item(0, 2).text() == "lab · Slurm 8101"
    qtbot.waitUntil(lambda: panel.model.item(0, 1).text() == "Queued on cluster", timeout=10000)
    assert "queued" in panel.model.item(0, 3).text()
    assert panel.fetch_button.isVisibleTo(panel)
    assert not panel.connect_button.isEnabled()
    manager.shutdown()


def test_local_job_hides_cluster_actions(qtbot, remote, tmp_path) -> None:
    from pwgui.gui.widgets.jobs_panel import JobsPanel

    manager = JobManager(Config.load())
    panel = JobsPanel(None, manager)
    qtbot.addWidget(panel)
    job = manager.submit(remote.calc, RunSpec(), "local", tmp_path / "local-run")
    manager.stop(job)
    assert job.cluster_text == ""
    assert not panel.fetch_button.isVisibleTo(panel)
    assert not panel.delete_remote_button.isVisibleTo(panel)
    manager.shutdown()


def test_disconnected_banner_and_connect(qtbot, remote, tmp_path, fake_remote, monkeypatch) -> None:
    from pwgui.gui.documents.monitor import MonitorDocument

    monkeypatch.setenv("FAKE_REMOTE_SQUEUE_OUT", "8102|RUNNING|None")
    monkeypatch.setenv("FAKE_REMOTE_SSH_FAIL", "ssh: connect to host cluster.example: refused")
    manager, panel, job, _local = _adopt(qtbot, tmp_path, remote.profile, "8102")
    monitor = MonitorDocument(job, manager)
    qtbot.addWidget(monitor)
    qtbot.waitUntil(lambda: job.disconnected, timeout=8000)
    assert panel.model.item(0, 1).text() == "Running (disconnected)"
    assert panel.connect_button.isEnabled()
    assert monitor.banner.isVisibleTo(monitor)
    assert "cannot reach" in monitor.banner.text()
    assert monitor.connect_button.isVisibleTo(monitor)

    monkeypatch.delenv("FAKE_REMOTE_SSH_FAIL")
    before = len(fake_remote.calls("ssh"))
    panel.connect_button.click()  # the explicit login: ssh without BatchMode
    qtbot.waitUntil(
        lambda: any("BatchMode=yes" not in c["argv"] for c in fake_remote.calls("ssh")[before:]),
        timeout=8000,
    )
    qtbot.waitUntil(lambda: not job.disconnected, timeout=10000)
    assert not monitor.banner.text().startswith("Warning")
    manager.shutdown()


def test_fetch_and_delete_remote_files(qtbot, remote, tmp_path, fake_remote, monkeypatch) -> None:
    from pwgui.gui.widgets import jobs_panel

    manager, panel, job, local = _adopt(
        qtbot, tmp_path, remote.profile, "8103", state="done", local_state="done"
    )
    remote_dir = Path(read_remote(local).remote_dir)
    (remote_dir / "extra.dat").write_text("x")
    qtbot.waitUntil(lambda: job.finished, timeout=15000)
    panel.table.selectRow(0)
    panel.fetch_button.click()
    qtbot.waitUntil(lambda: job.message == "fetched from the cluster", timeout=10000)
    assert (local / "extra.dat").exists()

    monkeypatch.setattr(jobs_panel, "ask_delete_remote", lambda _parent, _job: False)
    assert panel.delete_remote_button.isEnabled()
    panel.delete_remote_button.click()
    assert remote_dir.is_dir()  # declined: nothing happens
    monkeypatch.setattr(jobs_panel, "ask_delete_remote", lambda _parent, _job: True)
    panel.delete_remote_button.click()
    qtbot.waitUntil(lambda: not remote_dir.exists(), timeout=10000)
    assert local.is_dir()  # the local mirror stays
    manager.shutdown()
