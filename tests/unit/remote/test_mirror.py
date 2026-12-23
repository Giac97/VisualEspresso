# SPDX-License-Identifier: GPL-3.0-or-later
"""Remote mirrors (M4 WP4): Slurm status plus the local job.json, sync/fetch, cancel, and a
whole run through the fakes (fake sbatch starts the batch script locally in the background)."""

from __future__ import annotations

import dataclasses
import json
import os
import shlex
import sys
import threading
import time
from pathlib import Path

import pytest
from ase.build import bulk

from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.remote import jobs as remote_jobs
from pwgui.core.remote.jobs import (
    CANCEL_FILE,
    EXCLUDE_PATTERNS,
    RemoteJob,
    RemoteSubmission,
    RemoteWorkflowJob,
    attach_remote,
    delete_remote,
    ensure_remote_fetched,
    read_remote,
    resume_remote,
    submit_remote,
    write_remote,
)
from pwgui.core.remote.profiles import ClusterProfile
from pwgui.core.remote.runtime import runtime_dir
from pwgui.core.remote.slurm import SlurmQuery, SlurmStatus
from pwgui.core.remote.ssh import Connection
from pwgui.core.run.jobfile import read_job, write_job
from pwgui.core.run.local import RunSpec, attach, collect
from pwgui.core.run.workflow import check_workflow
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.recipes import plan_workflow
from pwgui.errors import RemoteError
from pwgui.units import RY_EV

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell scripts")

DATA = Path(__file__).parents[2] / "data"
DIGEST = "b" * 64
PAW = "Si.pbe-n-kjpaw_psl.1.0.0.UPF"


@pytest.fixture
def lib() -> PseudoLibrary:
    library = PseudoLibrary([DATA / "pseudos"])
    library.refresh()
    return library


@pytest.fixture
def calc(lib: PseudoLibrary) -> PwCalculation:
    structure = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    return PwCalculation.default_scf(structure, {"Si": lib.get(PAW)})


def make_profile(tmp_path: Path, *, poll_interval_s: int = 1) -> ClusterProfile:
    return ClusterProfile(
        name="lab",
        host="cluster.example",
        workroot=str(tmp_path / "remote-runs"),
        runtime_root=str(tmp_path / "remote-runtime"),
        launcher="srun",
        partition="work",
        account="project",
        qos="normal",
        time_limit="24:00:00",
        ranks_per_node=2,
        poll_interval_s=poll_interval_s,
    )


def install_real_runtime(profile: ClusterProfile, digest: str = DIGEST) -> Path:
    """A remote runtime Python that runs this test's interpreter (the fake sbatch executes it)."""
    root = Path(runtime_dir(profile, digest))
    python = root / "venv" / "bin" / "python"
    python.parent.mkdir(parents=True, exist_ok=True)
    python.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n', encoding="utf-8")
    python.chmod(0o755)
    (root / ".installed").write_text("installed\n", encoding="utf-8")
    return root


def connection_for(profile: ClusterProfile, tmp_path: Path) -> Connection:
    return Connection(profile, runtime_dir=tmp_path / "ssh-control")


def wait_for(predicate, timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition not reached in time")
        time.sleep(0.05)


def make_mirror(
    tmp_path: Path,
    *,
    kind: str = "single",
    job: dict | None = None,
    remote_files: dict[str, bytes] | None = None,
) -> tuple[Path, Path, RemoteSubmission, ClusterProfile]:
    """A remote job directory and its local mirror, without ssh or a real submission."""
    profile = make_profile(tmp_path)
    local = tmp_path / "local-job"
    remote = tmp_path / "remote-job"
    local.mkdir(parents=True, exist_ok=True)
    remote.mkdir(parents=True, exist_ok=True)
    record = {
        "format": 1,
        "kind": kind,
        "state": "running",
        "name": "Si",
        "program": "pw.x",
        "order": ["scf", "nscf", "dos"] if kind == "workflow" else [],
        "steps": {},
        "submitted": time.time() - 10,
    }
    if job:
        record.update(job)
    write_job(remote, record)
    write_job(local, record)
    for name, data in (remote_files or {}).items():
        path = remote / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    submission = RemoteSubmission(
        workdir=local,
        profile=profile.name,
        host=profile.host,
        remote_dir=str(remote),
        job_id="4242",
        cluster="alpha",
        script="job.sh",
        kind=kind,  # type: ignore[arg-type]
        name="Si",
        submitted=time.time() - 10,
    )
    write_remote(local, submission)
    return local, remote, submission, profile


def test_status_uses_slurm_and_mirrored_job_and_never_prompts(tmp_path, fake_remote, monkeypatch):
    local, remote, _submission, profile = make_mirror(tmp_path, job={"state": "submitted"})
    monkeypatch.setenv("FAKE_REMOTE_SQUEUE_OUT", "4242|PENDING|Priority")
    job = attach_remote(local, profile=profile, connection=connection_for(profile, tmp_path))
    assert isinstance(job, RemoteJob)
    status = job.poll()
    assert (status.state, status.message, status.disconnected) == (
        "submitted",
        "queued: Priority",
        False,
    )
    monkeypatch.setenv("FAKE_REMOTE_SQUEUE_OUT", "4242|RUNNING|None")
    assert job.poll().state == "running"
    # One poll's answer can be cached for the GUI thread: status() then makes no ssh call.
    before = len(fake_remote.calls())
    job.apply_poll(job.poll())
    after_poll = len(fake_remote.calls())
    assert job.status() == "running"
    assert len(fake_remote.calls()) == after_poll
    assert after_poll > before
    # Background calls use BatchMode=yes, never an interactive connection.
    for call in fake_remote.calls("ssh"):
        assert "BatchMode=yes" in call["argv"]
    # The mirrored job.json still decides a final state once the supervisor wrote it.
    write_job(remote, {**read_job(remote), "state": "done", "finished": time.time()})
    job.sync()
    assert job.poll().state == "done"


def test_disconnected_poll_does_not_prompt_and_keeps_state(tmp_path, fake_remote, monkeypatch):
    local, _remote, _submission, profile = make_mirror(tmp_path)
    monkeypatch.setenv("FAKE_REMOTE_SSH_FAIL", "ssh: connect to host cluster.example: refused")
    job = attach_remote(local, profile=profile, connection=connection_for(profile, tmp_path))
    status = job.poll()
    assert status.disconnected is True
    assert status.state == "running"  # the mirror's last known state is preserved
    assert status.error
    assert "refused" in status.message
    # Polling never opens an interactive connection (no ssh without BatchMode).
    assert fake_remote.calls("ssh")
    assert all("BatchMode=yes" in c["argv"] for c in fake_remote.calls("ssh"))
    job.apply_poll(status)
    # A disconnected poll result keeps the mirror's displayed state.
    assert job.status() == "running"


def test_sync_pulls_job_and_small_live_outputs_only(tmp_path, fake_remote, monkeypatch):
    local, remote, submission, profile = make_mirror(
        tmp_path,
        job={"state": "submitted"},
        remote_files={
            "pw.out": b"partial output\n",
            "pw.err": b"",
            "CRASH": b"",
            "steps/scf/pw.out": b"scf line\n",
            "steps/scf/pw.err": b"",
            # where Yambo and Wannier90 report their progress (M6 WP10)
            "steps/gw/LOG/l-qp_gw0_CPU_1": b"first process\n",
            "steps/gw/LOG/l-qp_gw0_CPU_12": b"another process\n",
            "steps/gw/qp/ndb.QP": b"database",
            "steps/w90/pwgui.wout": b"spreads\n",
            "out/pwgui.save/data-file-schema.xml": b"<xml/>",
            "big.out": b"x" * (11 * 1024 * 1024),
        },
    )
    # The remote job.json has moved on; sync must pull it (a separate metadata transfer).
    record = read_job(remote)
    record.update(state="running", started=time.time())
    write_job(remote, record)
    job = attach_remote(local, profile=profile, connection=connection_for(profile, tmp_path))
    job.sync()
    mirrored = read_job(local)
    assert mirrored["state"] == "running"
    assert mirrored["started"] == record["started"]
    assert (local / "pw.out").read_bytes() == b"partial output\n"
    assert (local / "steps" / "scf" / "pw.out").read_bytes() == b"scf line\n"
    assert (local / "steps/gw/LOG/l-qp_gw0_CPU_1").read_bytes() == b"first process\n"
    assert not (local / "steps/gw/LOG/l-qp_gw0_CPU_12").exists()
    assert not (local / "steps/gw/qp/ndb.QP").exists()
    assert (local / "steps/w90/pwgui.wout").read_bytes() == b"spreads\n"
    # Large files, XML and wavefunctions do not come with a live sync.
    assert not (local / "big.out").exists()
    assert not (local / "out" / "pwgui.save" / "data-file-schema.xml").exists()
    rsync = fake_remote.calls("rsync")
    assert any(f"--max-size={remote_jobs.SYNC_MAX_SIZE}" in c["argv"] for c in rsync)
    assert any("--append-verify" in c["argv"] for c in rsync)
    assert not submission.complete

    # Once the mirror was complete, a still-running job makes it incomplete again.
    job.set_complete(True)
    job.sync()
    assert read_remote(local).complete is False


def test_fetch_pulls_results_but_excludes_wavefunctions_and_mix(tmp_path, fake_remote):
    remote_files = {
        "out/pwgui.save/data-file-schema.xml": b"<xml/>",
        "out/pwgui.save/wfc1.dat": b"wave",
        "out/pwgui.save/pwscf.wfc_up": b"wave",
        "wfc10.dat": b"wave",
        "out/pwgui.save/charge-density.dat": b"rho",
        "mix_rho.dat": b"mix",
        "old.mix": b"mix",
        "steps/scf/pw.out": b"done\n",
    }
    local, remote, _submission, profile = make_mirror(
        tmp_path, job={"state": "done"}, remote_files=remote_files
    )
    job = attach_remote(local, profile=profile, connection=connection_for(profile, tmp_path))
    job.fetch()
    assert (local / "out" / "pwgui.save" / "data-file-schema.xml").read_bytes() == b"<xml/>"
    assert (local / "out" / "pwgui.save" / "charge-density.dat").read_bytes() == b"rho"
    assert (local / "steps" / "scf" / "pw.out").read_bytes() == b"done\n"
    for excluded in (
        "out/pwgui.save/wfc1.dat",
        "out/pwgui.save/pwscf.wfc_up",
        "wfc10.dat",
        "mix_rho.dat",
        "old.mix",
    ):
        assert not (local / excluded).exists(), excluded
        assert (remote / excluded).exists(), excluded  # wavefunctions stay on the cluster
    assert read_remote(local).complete is True
    assert any(
        f"--exclude={pattern}" in call["argv"]
        for call in fake_remote.calls("rsync")
        for pattern in EXCLUDE_PATTERNS
    )
    # A second final check does not transfer again.
    n = len(fake_remote.calls("rsync"))
    assert ensure_remote_fetched(job) is False
    assert len(fake_remote.calls("rsync")) == n


def test_delete_remote_requires_confirmation_naming_host_and_path(tmp_path, fake_remote):
    local, remote, submission, profile = make_mirror(tmp_path)
    conn = connection_for(profile, tmp_path)
    with pytest.raises(RemoteError) as info:
        delete_remote(submission, connection=conn)
    assert profile.host in str(info.value)
    assert str(remote) in str(info.value)
    assert remote.is_dir()
    assert not fake_remote.calls("ssh")
    # RemoteJob exposes the same explicit action.
    job = attach_remote(local, profile=profile, connection=conn)
    with pytest.raises(RemoteError):
        job.delete_remote()
    assert delete_remote(submission, connection=conn, confirmed=True) == str(remote)
    assert not remote.exists()
    dangerous = RemoteSubmission(**{**submission.__dict__, "remote_dir": "/"})
    with pytest.raises(RemoteError, match="Refusing"):
        delete_remote(dangerous, connection=conn, confirmed=True)


@pytest.mark.parametrize(
    "path",
    [
        "/home",
        "/",
        "relative/dir",
        "/a/../b",
        "/a/./b",
        "/a//b/..",
        "~/runs/x",
        "/a/*/b",
        "/a/b/..",
    ],
)
def test_delete_remote_refuses_unsafe_paths(tmp_path, fake_remote, path):
    _local, remote, submission, profile = make_mirror(tmp_path)
    conn = connection_for(profile, tmp_path)
    unsafe = RemoteSubmission(**{**submission.__dict__, "remote_dir": path})
    with pytest.raises(RemoteError, match="Refusing"):
        delete_remote(unsafe, connection=conn, confirmed=True)
    assert not fake_remote.calls("ssh")
    assert remote.is_dir()


def test_delete_remote_only_removes_a_job_directory(tmp_path, fake_remote):
    _local, remote, submission, profile = make_mirror(tmp_path)
    conn = connection_for(profile, tmp_path)
    (remote / "job.json").unlink()  # neither job.json nor job.sh: not a PWGui job directory
    (remote / "precious.txt").write_text("keep")
    with pytest.raises(RemoteError, match="not a PWGui job directory"):
        delete_remote(submission, connection=conn, confirmed=True)
    assert (remote / "precious.txt").exists()
    (remote / "job.sh").write_text("#!/bin/sh\n")  # job.sh alone is a valid marker
    assert delete_remote(submission, connection=conn, confirmed=True) == str(remote)
    assert not remote.exists()


def test_cancel_pending_calls_scancel_only(tmp_path, fake_remote, monkeypatch):
    local, remote, _submission, profile = make_mirror(tmp_path, job={"state": "submitted"})
    monkeypatch.setenv("FAKE_REMOTE_SQUEUE_OUT", "4242|PENDING|Resources")
    job = attach_remote(local, profile=profile, connection=connection_for(profile, tmp_path))
    job.cancel()
    cancels = fake_remote.calls("scancel")
    assert len(cancels) == 1
    assert "4242" in cancels[0]["argv"]
    assert "--clusters=alpha" in cancels[0]["argv"]
    assert not (remote / CANCEL_FILE).exists()
    assert all("BatchMode=yes" in c["argv"] for c in fake_remote.calls("ssh"))


def test_cancel_running_writes_cancel_file_then_scancels_after_grace(
    tmp_path, fake_remote, monkeypatch
):
    local, remote, _submission, profile = make_mirror(tmp_path)
    monkeypatch.setenv("FAKE_REMOTE_SQUEUE_OUT", "4242|RUNNING|None")
    monkeypatch.setattr(remote_jobs, "CANCEL_SCANCEL_DELAY_S", 0.15)
    job = attach_remote(local, profile=profile, connection=connection_for(profile, tmp_path))
    job.cancel(poll_s=0.03)
    # The supervisor was asked through the remote cancel file first.
    assert (remote / CANCEL_FILE).exists()
    # Slurm kept reporting RUNNING, so scancel ended the allocation after the grace period.
    cancels = fake_remote.calls("scancel")
    assert len(cancels) == 1
    assert "4242" in cancels[0]["argv"]
    # The mirror's own job.json is still not mirrored as cancelled (that comes with sync/fetch).
    assert read_job(remote)["state"] == "running"


def test_cancel_running_supervisor_records_cancelled_without_scancel(
    calc, tmp_path, fake_remote, fake_qe, monkeypatch
):
    monkeypatch.setenv("FAKE_REMOTE_SBATCH_OUT", "5151")
    monkeypatch.setenv("FAKE_REMOTE_SQUEUE_OUT", "5151|RUNNING|None")
    monkeypatch.setenv("PWGUI_FAKE", "sleep")
    monkeypatch.setenv("PWGUI_FAKE_SLEEP", "10")
    monkeypatch.setenv("PATH", f"{fake_qe}{os.pathsep}{os.environ['PATH']}")
    profile = make_profile(tmp_path)
    install_real_runtime(profile)
    conn = connection_for(profile, tmp_path)
    workdir = tmp_path / "cancel-run"
    submission = submit_remote(
        calc, profile, RunSpec(nprocs=1), connection=conn, workdir=workdir, digest=DIGEST
    )
    remote = Path(submission.remote_dir)
    wait_for(lambda: read_job(remote).get("state") == "running")
    job = attach(workdir)
    assert isinstance(job, RemoteJob)
    result: list[BaseException] = []

    def run_cancel() -> None:
        try:
            job.cancel(poll_s=0.05)
        except BaseException as exc:  # pragma: no cover - surfaced below
            result.append(exc)

    thread = threading.Thread(target=run_cancel)
    thread.start()
    wait_for(lambda: (remote / CANCEL_FILE).exists())
    # The supervisor records cancelled, and Slurm stops reporting the job (as after it exits).
    wait_for(lambda: read_job(remote).get("state") == "cancelled")
    monkeypatch.delenv("FAKE_REMOTE_SQUEUE_OUT")
    monkeypatch.setenv("FAKE_REMOTE_SACCT_OUT", "5151|CANCELLED|0:15|None")
    thread.join(timeout=10)
    assert not thread.is_alive()
    assert not result
    assert fake_remote.calls("scancel") == []
    # The next poll maps that final job.json once it is mirrored.
    job.sync()
    status = job.poll()
    assert status.state == "cancelled"


def test_walltime_maps_to_timeout(tmp_path, fake_remote, monkeypatch):
    local, _remote, _submission, profile = make_mirror(tmp_path)
    # Slurm timed out the allocation; the mirrored job.json (running) is stale.
    monkeypatch.setenv("FAKE_REMOTE_SACCT_OUT", "4242|TIMEOUT|0:124|TimeLimit")
    job = attach_remote(local, profile=profile, connection=connection_for(profile, tmp_path))
    status = job.poll()
    assert status.state == "timeout"
    assert status.final
    assert "TIMEOUT" in status.message or "timeout" in status.message.lower()
    # A mirrored timeout is final without asking Slurm.
    write_job(local, {**read_job(local), "state": "timeout"})
    status = job.status_from_query(SlurmQuery())
    assert status.state == "timeout"


def test_remote_single_end_to_end_submit_run_sync_fetch(
    calc, tmp_path, fake_remote, fake_qe, monkeypatch
):
    monkeypatch.setenv("FAKE_REMOTE_SBATCH_OUT", "6001")
    monkeypatch.setenv("FAKE_REMOTE_SQUEUE_OUT", "6001|RUNNING|None")
    monkeypatch.setenv("PWGUI_FAKE", "sleep")
    monkeypatch.setenv("PWGUI_FAKE_SLEEP", "1.0")
    monkeypatch.setenv("PATH", f"{fake_qe}{os.pathsep}{os.environ['PATH']}")
    profile = make_profile(tmp_path)
    install_real_runtime(profile)
    conn = connection_for(profile, tmp_path)
    workdir = tmp_path / "remote-si"
    spec = RunSpec(nprocs=2)
    submission = submit_remote(
        calc, profile, spec, connection=conn, workdir=workdir, digest=DIGEST, name="Si remote"
    )
    local, remote = Path(workdir), Path(submission.remote_dir)
    wait_for(lambda: read_job(remote).get("state") == "running")
    wait_for(lambda: (remote / "pw.out").exists() and (remote / "pw.out").stat().st_size > 0)

    job = attach(local)
    assert isinstance(job, RemoteJob)
    # Live mirror while running: status running, partial output pulled, not final.
    status = job.poll()
    assert status.state == "running"
    job.apply_poll(status)
    job.sync()
    assert "Program PWSCF" in (local / "pw.out").read_text()
    assert read_job(local)["state"] in ("running", "done")
    assert "JOB DONE." not in (local / "pw.out").read_text()

    # The job finishes on the cluster; Slurm says COMPLETED and accounting has it.
    wait_for(lambda: read_job(remote).get("state") == "done")
    monkeypatch.delenv("FAKE_REMOTE_SQUEUE_OUT")
    monkeypatch.setenv("FAKE_REMOTE_SACCT_OUT", "6001|COMPLETED|0:0|None")
    # A wavefunction and a mixing file stay on the cluster during fetch.
    (remote / "out" / "pwgui.save" / "wfc1.dat").write_bytes(b"wave")
    (remote / "mix_rho.dat").write_bytes(b"mix")

    assert ensure_remote_fetched(job) is True
    assert read_remote(local).complete is True
    assert (local / "out" / "pwgui.save" / "data-file-schema.xml").is_file()
    assert not (local / "out" / "pwgui.save" / "wfc1.dat").exists()
    assert not (local / "mix_rho.dat").exists()
    assert (remote / "out" / "pwgui.save" / "wfc1.dat").exists()
    assert (remote / "remote.json").exists() is False  # metadata never uploaded
    assert job.status() == "done"
    outcome = collect(job.result(), pbc=(True, True, True))
    assert outcome.run.ok
    assert outcome.results is not None
    assert outcome.results.energy_ev == pytest.approx(-93.45129406 * RY_EV, rel=1e-6)
    # The run used the launcher on the compute node and the uploaded input.
    assert (local / "pw.in").read_text().find("pseudo_dir = 'pseudo'") >= 0
    assert fake_remote.calls("sbatch")
    assert fake_remote.calls("srun")[-1]["argv"][0] == "-n"


def test_remote_workflow_mirror_end_to_end(calc, tmp_path, fake_remote, fake_qe, monkeypatch):
    monkeypatch.setenv("FAKE_REMOTE_SBATCH_OUT", "7001")
    monkeypatch.setenv("FAKE_REMOTE_SQUEUE_OUT", "7001|RUNNING|None")
    monkeypatch.delenv("FAKE_REMOTE_SACCT_OUT", raising=False)
    monkeypatch.setenv("PWGUI_FAKE", "")
    monkeypatch.setenv("PATH", f"{fake_qe}{os.pathsep}{os.environ['PATH']}")
    profile = make_profile(tmp_path)
    install_real_runtime(profile)
    conn = connection_for(profile, tmp_path)
    workflow = plan_workflow(calc, ["dos"], name="Si dos")
    workdir = tmp_path / "remote-wf"
    submission = submit_remote(
        workflow, profile, RunSpec(nprocs=1), connection=conn, workdir=workdir, digest=DIGEST
    )
    local, remote = Path(workdir), Path(submission.remote_dir)
    wait_for(lambda: read_job(remote).get("state") == "done")
    monkeypatch.delenv("FAKE_REMOTE_SQUEUE_OUT")
    monkeypatch.setenv("FAKE_REMOTE_SACCT_OUT", "7001|COMPLETED|0:0|None")

    job = attach(local)
    assert isinstance(job, RemoteWorkflowJob)
    # A workflow's job.json is final; fetching brings the step outputs, then check_workflow
    # analyses them exactly as for a local workflow.
    assert ensure_remote_fetched(job) is True
    write_job(local, {**read_job(local), "state": "done"})
    assert job.finished
    found, check = check_workflow(local, (True, True, True), job=job)
    assert found is not None
    assert check is not None
    assert check.steps == {"scf": "done", "nscf": "done", "dos": "done"}
    assert set(check.outcomes) >= {"scf", "dos"}
    # its pseudopotentials are found in the mirror, wherever PWGui runs
    kind = job.workflow().root.pseudos["Si"]
    assert kind.path == local / "pseudo" / kind.filename
    assert (local / "steps" / "dos" / "dos.out").is_file()
    assert (local / "remote.json").is_file()


def test_a_stopped_remote_workflow_is_submitted_again(
    calc, tmp_path, fake_remote, fake_qe, monkeypatch
):
    """The finished SCF stays on the cluster; the new Slurm job runs only what is missing."""
    monkeypatch.setenv("FAKE_REMOTE_SBATCH_OUT", "7001")
    monkeypatch.setenv("FAKE_REMOTE_SACCT_OUT", "7001|FAILED|1:0|None")
    monkeypatch.setenv("PWGUI_FAKE", "")
    monkeypatch.setenv("PWGUI_FAKE_FAIL", "nscf")
    monkeypatch.setenv("PATH", f"{fake_qe}{os.pathsep}{os.environ['PATH']}")
    profile = make_profile(tmp_path)
    install_real_runtime(profile)
    conn = connection_for(profile, tmp_path)
    workdir = tmp_path / "remote-wf"
    first = submit_remote(
        plan_workflow(calc, ["dos"], name="Si dos"),
        profile,
        RunSpec(nprocs=1),
        connection=conn,
        workdir=workdir,
        digest=DIGEST,
    )
    remote = Path(first.remote_dir)
    wait_for(lambda: read_job(remote).get("state") == "failed")
    job = RemoteWorkflowJob(workdir, first, profile=profile, connection=conn)
    assert job.refresh().final
    scf_started = read_job(remote)["steps"]["scf"]["started"]

    monkeypatch.delenv("PWGUI_FAKE_FAIL")
    monkeypatch.setenv("FAKE_REMOTE_SBATCH_OUT", "7002")
    newer = "c" * 64  # PWGui was updated in between
    install_real_runtime(profile, newer)
    again = resume_remote(job, 7200, digest=newer)
    assert again.submission.job_id == "7002"
    assert read_remote(workdir) == again.submission
    assert not again.submission.complete
    wait_for(lambda: read_job(remote).get("state") == "done")
    script = (remote / "job.sh").read_text()
    assert "#SBATCH --time=02:00:00" in script
    assert newer in script
    assert DIGEST not in script
    record = read_job(remote)
    assert record["steps"]["scf"]["started"] == scf_started
    assert record["timeout_s"] == 7200
    for place in (remote, workdir):
        assert (place / "steps" / "nscf" / "pw.1.out").exists()
    assert not (workdir / "steps" / "nscf" / "pw.out").exists()  # no stale tail in the mirror
    monkeypatch.setenv("FAKE_REMOTE_SACCT_OUT", "7002|COMPLETED|0:0|None")
    assert again.refresh().state == "done"
    assert (workdir / "steps" / "dos" / "dos.out").is_file()


def test_a_stopped_remote_workflow_runs_again_with_other_settings(
    calc, tmp_path, fake_remote, fake_qe, monkeypatch
):
    from pwgui.core.remote.jobs import retry_remote
    from pwgui.core.workflow.recipes import plan_from_options
    from pwgui.core.workflow.revise import rebuild, with_setting, workflow_options

    monkeypatch.setenv("FAKE_REMOTE_SBATCH_OUT", "7001")
    monkeypatch.setenv("FAKE_REMOTE_SACCT_OUT", "7001|FAILED|1:0|None")
    monkeypatch.setenv("PWGUI_FAKE", "")
    monkeypatch.setenv("PWGUI_FAKE_FAIL", "nscf")
    monkeypatch.setenv("PATH", f"{fake_qe}{os.pathsep}{os.environ['PATH']}")
    profile = make_profile(tmp_path)
    install_real_runtime(profile)
    conn = connection_for(profile, tmp_path)
    workdir = tmp_path / "remote-wf"
    first = submit_remote(
        plan_workflow(calc, ["dos"], name="Si dos"),
        profile,
        RunSpec(nprocs=1),
        connection=conn,
        workdir=workdir,
        digest=DIGEST,
    )
    remote = Path(first.remote_dir)
    wait_for(lambda: read_job(remote).get("state") == "failed")
    job = RemoteWorkflowJob(workdir, first, profile=profile, connection=conn)
    assert job.refresh().final
    scf_started = read_job(remote)["steps"]["scf"]["started"]
    old = job.workflow()  # its pseudopotentials are in the mirror
    options, notes = workflow_options(old)
    assert notes == []
    options = with_setting(options, "nscf_kspacing=0.2")
    changed = plan_from_options(rebuild(old.root, options), options)

    monkeypatch.setenv("FAKE_REMOTE_SBATCH_FAIL", "1")
    before = read_job(workdir)
    with pytest.raises(RemoteError):
        retry_remote(job, changed, RunSpec(nprocs=1), digest=DIGEST)
    assert read_job(workdir) == before  # refused by Slurm: the mirror is as it was
    monkeypatch.delenv("FAKE_REMOTE_SBATCH_FAIL")

    monkeypatch.delenv("PWGUI_FAKE_FAIL")
    monkeypatch.setenv("FAKE_REMOTE_SBATCH_OUT", "7002")
    other = dataclasses.replace(profile, time_limit="03:00:00")
    again = retry_remote(job, changed, RunSpec(nprocs=1), profile=other, digest=DIGEST)
    assert again.submission.job_id == "7002"
    wait_for(lambda: read_job(remote).get("state") == "done")
    assert "#SBATCH --time=03:00:00" in (remote / "job.sh").read_text()
    record = read_job(remote)
    assert record["steps"]["scf"]["started"] == scf_started
    assert record["retries"][0]["changes"] == ["nscf_kspacing: default → 0.2"]
    for place in (remote, workdir):
        earlier = place / "steps" / "nscf" / "earlier" / "1"
        assert {"pw.in", "pw.out"} <= {p.name for p in earlier.iterdir()}
        kept = json.loads((place / "workflow.1.json").read_text())
        assert "nscf_kspacing" not in kept["steps"][1]["options"]
    assert not (workdir / "steps" / "nscf" / "pw.out").exists()  # no stale tail in the mirror
    monkeypatch.setenv("FAKE_REMOTE_SACCT_OUT", "7002|COMPLETED|0:0|None")
    assert again.refresh().state == "done"
    assert (workdir / "steps" / "dos" / "dos.out").is_file()
    elsewhere = dataclasses.replace(profile, host="other.example.org")
    write_job(workdir, {**read_job(workdir), "state": "failed"})
    options = with_setting(options, "nscf_kspacing=0.3")
    changed = plan_from_options(rebuild(old.root, options), options)
    with pytest.raises(RemoteError, match="files are on"):
        retry_remote(again, changed, RunSpec(), profile=elsewhere, digest=DIGEST)


def test_resuming_a_deleted_remote_directory_changes_nothing(
    calc, tmp_path, fake_remote, monkeypatch
):
    steps = {"scf": {"state": "failed", "program": "pw.x", "started": 1.0}}
    job = {"state": "failed", "order": ["scf"], "steps": steps}
    local, remote, submission, profile = make_mirror(tmp_path, kind="workflow", job=job)
    (local / "job.sh").write_text("#!/bin/bash\n")
    install_real_runtime(profile)
    (remote / "job.json").unlink()
    before = read_job(local)
    mirror = RemoteWorkflowJob(
        local, submission, profile=profile, connection=connection_for(profile, tmp_path)
    )
    with pytest.raises(RemoteError, match="deleted"):
        resume_remote(mirror, digest=DIGEST)
    assert read_job(local) == before
    assert fake_remote.calls("sbatch") == []


def test_remote_status_keeps_queued_and_slurm_cancel_messages(tmp_path, fake_remote, monkeypatch):
    local, _remote, _submission, profile = make_mirror(tmp_path, job={"state": "submitted"})
    job = attach_remote(local, profile=profile, connection=connection_for(profile, tmp_path))
    monkeypatch.setenv("FAKE_REMOTE_SACCT_OUT", "4242|CANCELLED by 0|0:15|None")
    status = job.poll()
    assert status.state == "cancelled"
    assert status.final
    # Pending with a held reason is a queued state, not an error.
    monkeypatch.delenv("FAKE_REMOTE_SACCT_OUT")
    monkeypatch.setenv("FAKE_REMOTE_SQUEUE_OUT", "4242|PENDING|DependencyNeverSatisfied")
    status = job.poll()
    assert status.state == "submitted"
    assert status.message.startswith("queued:")


def run_cli(capsys, *args: str) -> tuple[int, str, str]:
    from pwgui.cli.main import main

    code = main(list(args))
    out, err = capsys.readouterr()
    return code, out, err


def test_cli_jobs_sync_list_fetch_remote(capsys, tmp_path, fake_remote, monkeypatch):
    local, remote, _submission, _profile = make_mirror(
        tmp_path,
        job={"state": "submitted"},
        remote_files={
            "out/pwgui.save/data-file-schema.xml": b"<xml/>",
            "out/pwgui.save/wfc1.dat": b"wave",
            "steps/scf/pw.out": b"scf\n",
        },
    )
    write_job(remote, {**read_job(remote), "state": "running"})
    (remote / "pw.out").write_text("Program PWSCF starts\n", encoding="utf-8")
    monkeypatch.setenv("FAKE_REMOTE_SQUEUE_OUT", "4242|RUNNING|None")
    monkeypatch.setenv("FAKE_REMOTE_SACCT_OUT", "")
    # The explicit CLI action opens the shared connection (interactive allowed here).
    code, out, err = run_cli(capsys, "jobs", "sync", str(local))
    assert code == 0, err
    assert "running" in out
    assert "[lab:4242@alpha]" in out
    assert read_job(local)["state"] == "running"
    assert (local / "pw.out").read_text() == "Program PWSCF starts\n"
    assert any("BatchMode=yes" not in c["argv"] for c in fake_remote.calls("ssh"))

    code, out, _ = run_cli(capsys, "jobs", "list", str(local))
    assert code == 0
    assert "running" in out
    assert "[lab:4242@alpha]" in out

    code, out, err = run_cli(capsys, "jobs", "fetch", str(local))
    assert code == 0, err
    assert "fetched from cluster.example" in out
    assert (local / "out" / "pwgui.save" / "data-file-schema.xml").read_bytes() == b"<xml/>"
    assert not (local / "out" / "pwgui.save" / "wfc1.dat").exists()
    assert read_remote(local).complete is True

    # A local job is refused by the remote-only actions.
    workdir = tmp_path / "local"
    workdir.mkdir()
    write_job(workdir, {"format": 1, "state": "running", "name": "local"})
    code, _, err = run_cli(capsys, "jobs", "sync", str(workdir))
    assert code == 1
    assert "local job" in err


def test_cli_jobs_cancel_pending_remote(capsys, tmp_path, fake_remote, monkeypatch):
    local, _remote, _submission, _profile = make_mirror(tmp_path, job={"state": "submitted"})
    monkeypatch.setenv("FAKE_REMOTE_SQUEUE_OUT", "4242|PENDING|Resources")
    monkeypatch.delenv("FAKE_REMOTE_SACCT_OUT", raising=False)

    def after_scancel() -> None:
        wait_for(lambda: fake_remote.calls("scancel"))
        monkeypatch.delenv("FAKE_REMOTE_SQUEUE_OUT")
        monkeypatch.setenv("FAKE_REMOTE_SACCT_OUT", "4242|CANCELLED|0:15|None")

    thread = threading.Thread(target=after_scancel, daemon=True)
    thread.start()
    try:
        code, out, err = run_cli(capsys, "jobs", "cancel", str(local))
    finally:
        thread.join(timeout=10)
    assert code == 0, err
    assert "cancelled" in out
    assert len(fake_remote.calls("scancel")) == 1


def test_cli_workflow_show_remote_syncs(capsys, tmp_path, fake_remote, monkeypatch):
    record = {
        "format": 1,
        "kind": "workflow",
        "state": "running",
        "name": "Si dos",
        "order": ["scf", "dos"],
        "steps": {
            "scf": {"state": "done", "program": "pw.x", "kind": "pw"},
            "dos": {"state": "running", "program": "dos.x", "kind": "post"},
        },
    }
    local, remote, _submission, _profile = make_mirror(
        tmp_path,
        kind="workflow",
        job=record,
        remote_files={"steps/dos/dos.out": b"dos running\n"},
    )
    write_job(local, {**record, "state": "submitted"})
    write_job(remote, record)
    monkeypatch.setenv("FAKE_REMOTE_SQUEUE_OUT", "4242|RUNNING|None")
    code, out, err = run_cli(capsys, "workflow", "show", str(local))
    assert code == 0, err
    assert "Si dos: workflow running" in out
    assert "scf" in out
    assert "done" in out
    assert "dos" in out
    assert "running" in out
    assert read_job(local)["state"] == "running"
    assert (local / "steps" / "dos" / "dos.out").is_file()


def test_a_failing_squeue_is_not_a_failed_job(tmp_path):
    """squeue timed out and accounting does not know the job (yet): it may well be running."""
    local, _remote, _submission, profile = make_mirror(tmp_path)
    job = attach_remote(local, profile=profile, connection=connection_for(profile, tmp_path))
    status = job.status_from_query(SlurmQuery(squeue_ok=False, sacct_ok=True))
    assert (status.state, status.disconnected, status.final) == ("running", True, False)
    # an answering squeue that no longer lists it means that it ended
    assert job.status_from_query(SlurmQuery()).final


def test_a_job_slurm_has_forgotten_has_ended(tmp_path, monkeypatch):
    """squeue exits 1 with "Invalid job id" once the job left its memory: that is an answer."""
    from pwgui.core.remote.slurm import query_slurm
    from pwgui.core.remote.ssh import CommandResult

    class Cluster:
        def __init__(self, message: str) -> None:
            self.message = message

        def run(self, argv, **_kw):
            ok = argv[0] == "sacct"
            return CommandResult(0 if ok else 1, "", "" if ok else self.message)

    gone = query_slurm(Cluster("slurm_load_jobs error: Invalid job id specified"), ["1"])  # type: ignore[arg-type]
    assert gone.squeue_ok
    down = query_slurm(Cluster("slurm_load_jobs error: Unable to contact controller"), ["1"])  # type: ignore[arg-type]
    assert not down.squeue_ok


def test_completed_before_the_last_job_file_is_visible(tmp_path, monkeypatch):
    """Slurm says COMPLETED while the file system still shows the old job.json: one more fetch."""
    local, _remote, _submission, profile = make_mirror(tmp_path)
    job = attach_remote(local, profile=profile, connection=connection_for(profile, tmp_path))
    record, fetches = read_job(local), []

    def fetch(**_kw) -> None:
        fetches.append(1)
        if len(fetches) == 2:
            write_job(local, {**record, "state": "done"})

    monkeypatch.setattr(job, "fetch", fetch)
    monkeypatch.setattr(remote_jobs, "STALE_JOB_RETRY_S", 0.0)
    ended = remote_jobs.RemoteJobStatus("failed", slurm=SlurmStatus("COMPLETED"))
    assert job.fetch_final(ended).state == "done"
    assert len(fetches) == 2
    # a job Slurm killed never wrote one: no second look, Slurm's answer stands
    write_job(local, record)
    fetches.clear()
    killed = remote_jobs.RemoteJobStatus("timeout", slurm=SlurmStatus("TIMEOUT"))
    assert job.fetch_final(killed).state == "timeout"
    assert len(fetches) == 1


def test_wait_mirrors_the_output_at_the_profiles_interval(tmp_path, monkeypatch):
    local, _remote, _submission, profile = make_mirror(tmp_path)
    profile = dataclasses.replace(profile, poll_interval_s=60)
    job = attach_remote(local, profile=profile, connection=connection_for(profile, tmp_path))
    states = iter(["running", "running", "done"])
    synced, slept = [], []
    monkeypatch.setattr(job, "poll", lambda: remote_jobs.RemoteJobStatus(next(states)))
    monkeypatch.setattr(job, "sync", lambda: synced.append(1))
    monkeypatch.setattr(
        job, "fetch", lambda: write_job(local, {**read_job(local), "state": "done"})
    )
    monkeypatch.setattr(remote_jobs.time, "sleep", slept.append)
    assert job.wait() == "done"
    assert len(synced) == 2  # while it runs
    assert slept == [60.0, 60.0]


def test_steps_of_a_workflow_slurm_ended_are_not_left_running(tmp_path):
    steps = {"scf": {"state": "done"}, "nscf": {"state": "running"}}
    local, _remote, _submission, profile = make_mirror(
        tmp_path, kind="workflow", job={"steps": steps}
    )
    job = attach_remote(local, profile=profile, connection=connection_for(profile, tmp_path))
    assert isinstance(job, RemoteWorkflowJob)
    job.apply_poll(remote_jobs.RemoteJobStatus("running"))
    assert job.step_states() == {"scf": "done", "nscf": "running", "dos": "pending"}
    job.apply_poll(remote_jobs.RemoteJobStatus("timeout"))
    assert job.step_states() == {"scf": "done", "nscf": "interrupted", "dos": "interrupted"}


def test_a_workflow_whose_fetch_fails_is_checked_again_later(tmp_path, monkeypatch):
    """One unreachable cluster must not stop the project from checking its other workflows."""
    local, _remote, _submission, profile = make_mirror(tmp_path, kind="workflow")
    job = attach_remote(local, profile=profile, connection=connection_for(profile, tmp_path))
    assert isinstance(job, RemoteWorkflowJob)
    monkeypatch.setattr(job, "poll", lambda: remote_jobs.RemoteJobStatus("failed"))

    def broken() -> None:
        raise RemoteError("rsync: connection lost")

    monkeypatch.setattr(job, "fetch", broken)
    found, check = check_workflow(local, job=job)
    assert found is job
    assert check is not None
    assert not job.finished
    assert check.state == "running"
