# SPDX-License-Identifier: GPL-3.0-or-later
"""Remote staging and Slurm submission (M4 WP3): job files, upload, runtime commands."""

from __future__ import annotations

import dataclasses
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from ase.build import bulk

from pwgui.core.qe.pseudos import PseudoLibrary, file_md5
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.remote.jobs import (
    PSEUDO_DIR,
    SCRIPT_NAME,
    RemoteJob,
    RemoteSubmission,
    is_remote,
    read_remote,
    submit_remote,
    write_remote,
)
from pwgui.core.remote.launcher import launcher_settings, resolve_command, runtime_config
from pwgui.core.remote.profiles import ClusterProfile
from pwgui.core.remote.runtime import runtime_dir
from pwgui.core.remote.slurm import batch_script
from pwgui.core.remote.ssh import Connection
from pwgui.core.run.jobfile import process_alive, read_job
from pwgui.core.run.local import RunSpec, attach
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.recipes import plan_workflow
from pwgui.errors import RemoteError, ValidationError

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell scripts")

DATA = Path(__file__).parents[2] / "data"
DIGEST = "a" * 64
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


def make_profile(tmp_path: Path, *, workroot: str | None = None) -> ClusterProfile:
    return ClusterProfile(
        name="lab",
        host="cluster.example",
        workroot=workroot or str(tmp_path / "remote-runs"),
        runtime_root=str(tmp_path / "remote-runtime"),
        setup=("module load quantum-espresso/7.5", "module load python/3.11"),
        partition="work",
        account="project",
        qos="normal",
        time_limit="24:00:00",
        ranks_per_node=2,
    )


def install_runtime(profile: ClusterProfile, digest: str = DIGEST) -> Path:
    root = Path(runtime_dir(profile, digest))
    python = root / "venv" / "bin" / "python"
    python.parent.mkdir(parents=True, exist_ok=True)
    python.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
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


def _log_has(fake_remote, program: str, needle: str) -> bool:
    return any(needle in " ".join(call["argv"]) for call in fake_remote.calls(program))


def test_submit_remote_single_stages_pseudos_and_submits(
    calc, tmp_path, fake_remote, monkeypatch
) -> None:
    profile = make_profile(tmp_path, workroot=str(tmp_path / "remote runs"))
    install_runtime(profile)
    monkeypatch.setenv("FAKE_REMOTE_SBATCH_OUT", "12345;alpha")
    conn = connection_for(profile, tmp_path)
    workdir = tmp_path / "local job"
    spec = RunSpec(nprocs=4, npool=2, omp_threads=2, extra_args=("-ndiag", "2"), timeout_s=3600)

    submission = submit_remote(
        calc,
        profile,
        spec,
        connection=conn,
        workdir=workdir,
        name="Si test",
        digest=DIGEST,
    )

    local = workdir.resolve()
    remote = Path(profile.workroot).resolve() / local.name
    assert submission == RemoteSubmission(
        workdir=local,
        profile="lab",
        host="cluster.example",
        remote_dir=str(remote),
        job_id="12345",
        cluster="alpha",
        script=SCRIPT_NAME,
        kind="single",
        name="Si test",
        submitted=submission.submitted,
    )
    assert submission.submitted > 0
    assert read_remote(local) == submission
    assert is_remote(local)
    assert (local / "remote.json").is_file()
    assert not (remote / "remote.json").exists()  # local-only metadata
    attached = attach(local)
    assert isinstance(attached, RemoteJob)
    assert attached.submission == submission
    assert attached.status() in ("submitted", "running", "failed")  # fake Slurm defaults

    # Input and pseudopotential are staged with relative paths, never the desktop's.
    text = (local / "pw.in").read_text()
    assert "pseudo_dir = 'pseudo'" in text
    assert PAW in text
    assert str(DATA / "pseudos") not in text
    staged_pseudo = local / PSEUDO_DIR / PAW
    assert staged_pseudo.is_file()
    assert staged_pseudo.read_bytes() == (DATA / "pseudos" / PAW).read_bytes()
    assert file_md5(staged_pseudo) == file_md5(DATA / "pseudos" / PAW)

    job = json.loads((local / "job.json").read_text())
    assert job["format"] == 1
    assert job["state"] == "submitted"
    assert job["name"] == "Si test"
    assert job["program"] == "pw.x"
    assert (
        job["launcher"]
        == launcher_settings(profile)
        == {
            "program": "srun",
            "flag": "-n",
            "args": [],
        }
    )
    assert job["bin_dir"] == ""
    assert "command" not in job
    assert (job["nprocs"], job["npool"], job["omp_threads"]) == (4, 2, 2)
    assert job["extra_args"] == ["-ndiag", "2"]
    assert job["timeout_s"] == 3600
    assert job["serial_fallback"] is False
    assert job["xml"] == "out/pwgui.save/data-file-schema.xml"
    assert job["targets"]["calculation"] == "scf"
    assert job["host"] == "cluster.example"

    time_script = batch_script(
        profile,
        spec,
        DIGEST,
        submission.remote_dir,
        name="Si test",
    )
    assert (local / SCRIPT_NAME).read_text() == time_script
    assert "#SBATCH --time=01:00:00" in time_script
    assert f"cd {submission.remote_dir!r}" in time_script

    # Uploaded mirror has everything except remote.json; sbatch ran in that directory.
    for name in ("pw.in", "job.json", SCRIPT_NAME, f"{PSEUDO_DIR}/{PAW}"):
        assert (remote / name).is_file(), name
    calls = fake_remote.calls("sbatch")
    assert len(calls) == 1
    assert calls[0]["argv"] == ["--parsable", SCRIPT_NAME]
    assert calls[0]["cwd"] == str(remote)
    rsync = fake_remote.calls("rsync")
    assert len(rsync) == 1
    assert rsync[0]["argv"][-2] == f"{local}/"
    assert rsync[0]["argv"][-1] == f"cluster.example:{remote}/"
    assert _log_has(fake_remote, "ssh", "test -f")


def test_submit_remote_workflow_stages_relative_pseudos_and_runs_on_node(
    calc, tmp_path, fake_remote, fake_qe, monkeypatch
) -> None:
    profile = make_profile(tmp_path)
    install_runtime(profile)
    conn = connection_for(profile, tmp_path)
    workflow = plan_workflow(calc, ["dos"], name="Si workflow")
    workdir = tmp_path / "wf-mirror"
    spec = RunSpec(nprocs=2, omp_threads=1, timeout_s=600)

    submission = submit_remote(
        workflow,
        profile,
        spec,
        connection=conn,
        workdir=workdir,
        digest=DIGEST,
    )
    local = workdir.resolve()
    remote = Path(submission.remote_dir)
    assert submission.kind == "workflow"
    assert submission.name == "Si workflow"
    assert remote == Path(profile.workroot).resolve() / local.name

    workflow_json = json.loads((local / "workflow.json").read_text())
    root = workflow_json["root"]
    assert root["calculation"]["pseudo_dir"] == "../../pseudo"
    assert root["pseudos"]["Si"]["path"] == f"{PSEUDO_DIR}/{PAW}"
    assert root["pseudos"]["Si"]["md5"] == file_md5(DATA / "pseudos" / PAW)
    assert str(DATA / "pseudos") not in (local / "workflow.json").read_text()
    assert (local / PSEUDO_DIR / PAW).is_file()
    assert "#SBATCH --job-name='Si workflow'" in (local / SCRIPT_NAME).read_text()
    assert "#SBATCH --ntasks=2" in (local / SCRIPT_NAME).read_text()

    job = read_job(local)
    assert job is not None
    assert job["kind"] == "workflow"
    assert job["state"] == "submitted"
    assert job["order"] == ["scf", "nscf", "dos"]
    assert job["current"] is None
    assert job["launcher"] == launcher_settings(profile)
    assert job["bin_dir"] == ""
    for name, entry in job["steps"].items():
        assert "command" not in entry, name
        assert entry["state"] == "pending"
    assert job["steps"]["scf"]["kind"] == "pw"
    assert job["steps"]["nscf"]["parent"] == "scf"
    assert job["steps"]["dos"]["program"] == "dos.x"
    assert job["steps"]["scf"]["xml"] == "out/pwgui.save/data-file-schema.xml"
    assert job["steps"]["scf"]["targets"]["calculation"] == "scf"
    assert "xml" not in job["steps"]["dos"]
    assert "targets" not in job["steps"]["dos"]

    # Run the uploaded job as the compute node would: supervisor resolves the commands,
    # renders each step input from workflow.json and runs the fake QE programs.
    compute_path = f"{fake_qe}{os.pathsep}{os.environ['PATH']}"
    env = dict(os.environ, PATH=compute_path)
    proc = subprocess.run(
        [sys.executable, "-m", "pwgui.core.run.supervisor", str(remote)],
        cwd=remote,
        env=env,
        capture_output=True,
        text=True,
        timeout=40,
    )
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    done = read_job(remote)
    assert done is not None
    assert done["state"] == "done"
    assert done["steps"]["scf"]["state"] == "done"
    assert done["steps"]["nscf"]["state"] == "done"
    assert done["steps"]["dos"]["state"] == "done"
    assert done["steps"]["scf"]["command"][0] == "srun"
    assert done["steps"]["scf"]["command"][1:3] == ["-n", "2"]
    assert done["steps"]["dos"]["command"][0] == "srun"
    assert len(fake_remote.calls("srun")) == 3
    for step in ("scf", "nscf"):
        input_text = (remote / "steps" / step / "pw.in").read_text()
        assert "pseudo_dir = '../../pseudo'" in input_text
        assert str(DATA / "pseudos") not in input_text
    assert (remote / "steps" / "dos" / "dos.out").read_text().endswith("JOB DONE.\n")


def test_submit_remote_runtime_missing_fails_before_staging(calc, tmp_path, fake_remote) -> None:
    profile = make_profile(tmp_path)
    conn = connection_for(profile, tmp_path)
    workdir = tmp_path / "job"
    with pytest.raises(RemoteError, match="not installed"):
        submit_remote(calc, profile, connection=conn, workdir=workdir, digest=DIGEST)
    assert not workdir.exists()
    assert not fake_remote.calls("rsync")
    assert not fake_remote.calls("sbatch")


def test_submit_remote_invalid_target_is_refused(tmp_path) -> None:
    profile = make_profile(tmp_path)
    install_runtime(profile)
    conn = connection_for(profile, tmp_path)
    with pytest.raises(RemoteError, match="Cannot submit"):
        submit_remote(object(), profile, connection=conn, digest=DIGEST)  # type: ignore[arg-type]


def test_submit_remote_validation_failure_leaves_no_remote_record(
    calc, tmp_path, fake_remote
) -> None:
    profile = make_profile(tmp_path)
    install_runtime(profile)
    conn = connection_for(profile, tmp_path)
    broken = dataclasses.replace(calc, pseudos={})
    workdir = tmp_path / "bad"
    with pytest.raises(ValidationError, match="pseudopotential"):
        submit_remote(broken, profile, connection=conn, workdir=workdir, digest=DIGEST)
    assert workdir.is_dir()
    assert list(workdir.iterdir()) == []
    assert read_remote(workdir) is None
    assert not fake_remote.calls("rsync")
    assert not fake_remote.calls("sbatch")


def test_submit_remote_sbatch_failure_is_reported_and_not_recorded(
    calc, tmp_path, fake_remote, monkeypatch
) -> None:
    profile = make_profile(tmp_path)
    install_runtime(profile)
    workdir = tmp_path / "job"
    monkeypatch.setenv("FAKE_REMOTE_SBATCH_FAIL", "sbatch: error: invalid partition")
    conn = connection_for(profile, tmp_path)
    with pytest.raises(RemoteError, match=r"sbatch failed on cluster\.example") as info:
        submit_remote(calc, profile, connection=conn, workdir=workdir, digest=DIGEST)
    assert "invalid partition" in str(info.value)
    assert read_remote(workdir) is None
    assert not is_remote(workdir)
    assert not (workdir / "remote.json").exists()
    assert len(fake_remote.calls("sbatch")) == 1


def test_submit_remote_upload_failure_is_reported(calc, tmp_path, fake_remote, monkeypatch) -> None:
    profile = make_profile(tmp_path)
    install_runtime(profile)
    monkeypatch.setenv("FAKE_REMOTE_RSYNC_FAIL", "rsync: connection unexpectedly closed")
    conn = connection_for(profile, tmp_path)
    with pytest.raises(RemoteError, match=r"rsync to cluster\.example"):
        submit_remote(calc, profile, connection=conn, workdir=tmp_path / "job", digest=DIGEST)
    assert not fake_remote.calls("sbatch")
    assert not (tmp_path / "job" / "remote.json").exists()


def test_remote_file_round_trip_and_validation(tmp_path) -> None:
    workdir = tmp_path / "remote"
    workdir.mkdir()
    assert read_remote(workdir) is None
    assert not is_remote(workdir)
    submission = RemoteSubmission(
        workdir=workdir,
        profile="lab",
        host="cluster.example",
        remote_dir="/scratch/pwgui/job",
        job_id="12345",
        cluster="alpha",
        script=SCRIPT_NAME,
        kind="workflow",
        name="Si",
        submitted=12.5,
    )
    path = write_remote(workdir, submission)
    assert path == workdir / "remote.json"
    assert read_remote(workdir) == submission
    assert is_remote(workdir)
    assert sorted(p.name for p in workdir.iterdir()) == ["remote.json"]
    assert json.loads(path.read_text())["format"] == 1

    (workdir / "remote.json").write_text("{not json")
    with pytest.raises(RemoteError, match="unreadable"):
        read_remote(workdir)
    (workdir / "remote.json").write_text("[]")
    with pytest.raises(RemoteError, match="JSON object"):
        read_remote(workdir)

    data = submission.to_dict()
    for mutate in (
        lambda d: d.update(format=2),
        lambda d: d.update(format=True),
        lambda d: d.update(kind="other"),
        lambda d: d.pop("job_id"),
        lambda d: d.update(job_id=12345),
        lambda d: d.update(submitted="later"),
        lambda d: d.update(cluster=7),
    ):
        bad = dict(data)
        mutate(bad)
        (workdir / "remote.json").write_text(json.dumps(bad))
        with pytest.raises(RemoteError, match=r"remote\.json"):
            read_remote(workdir)


def test_runtime_config_and_command_resolution(tmp_path, fake_qe) -> None:
    srun = str(tmp_path / "srun")
    job = {
        "launcher": {"program": srun, "flag": "-n", "args": ["--mpi=pmix"]},
        "bin_dir": str(fake_qe),
    }
    cfg = runtime_config(job)
    assert cfg.qe_bin_dir == fake_qe
    assert cfg.mpirun == srun
    assert cfg.mpirun_flag == "-n"
    assert cfg.mpirun_args == ("--mpi=pmix",)
    assert cfg.wannier90_bin_dir is None
    assert cfg.bader_bin_dir is None
    assert cfg.boltztrap2_bin_dir is None
    assert cfg.launcher_for("yambo") == cfg.launcher_for("pw.x")  # srun, whatever lies next to it

    spec = RunSpec(nprocs=4, npool=2, extra_args=("-ndiag", "2"))
    assert resolve_command(job, "pw.x", spec) == [
        srun,
        "--mpi=pmix",
        "-n",
        "4",
        str(fake_qe / "pw.x"),
        "-nk",
        "2",
        "-ndiag",
        "2",
        "-in",
        "pw.in",
    ]
    # Serial programs never get the launcher, even with nprocs > 1.
    assert resolve_command(job, "wannier90.x", spec) == [str(fake_qe / "wannier90.x")]

    fallback = runtime_config({"launcher": {"program": "", "flag": "", "args": "nope"}})
    assert fallback.mpirun is None
    assert fallback.mpirun_flag == "-n"
    assert fallback.mpirun_args == ()
    serial_job = {"launcher": {"program": ""}, "bin_dir": str(fake_qe)}
    assert resolve_command(serial_job, "pw.x", spec) == [
        str(fake_qe / "pw.x"),
        "-ndiag",
        "2",
        "-in",
        "pw.in",
    ]


def test_default_srun_command_line(tmp_path, fake_qe) -> None:
    profile = make_profile(tmp_path)
    job = {"launcher": launcher_settings(profile), "bin_dir": str(fake_qe)}
    spec = RunSpec(nprocs=4, npool=2)
    assert resolve_command(job, "pw.x", spec) == [
        "srun",
        "-n",
        "4",
        str(fake_qe / "pw.x"),
        "-nk",
        "2",
        "-in",
        "pw.in",
    ]


def test_supervisor_sigusr1_records_timeout_and_resolves_remote_command(
    calc, tmp_path, fake_remote, fake_qe, monkeypatch
) -> None:
    profile = make_profile(tmp_path)
    install_runtime(profile)
    conn = connection_for(profile, tmp_path)
    submission = submit_remote(
        calc,
        profile,
        RunSpec(nprocs=4, npool=2, timeout_s=600),
        connection=conn,
        workdir=tmp_path / "job",
        digest=DIGEST,
    )
    remote = Path(submission.remote_dir)
    monkeypatch.setenv("PATH", f"{fake_qe}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("PWGUI_FAKE", "sleep")
    monkeypatch.setenv("PWGUI_FAKE_SLEEP", "30")
    env = dict(os.environ)
    proc = subprocess.Popen(
        [sys.executable, "-m", "pwgui.core.run.supervisor", str(remote)],
        cwd=remote,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    info: dict | None = None
    try:
        wait_for(
            lambda: (
                (read_job(remote) or {}).get("state") == "running"
                and bool((read_job(remote) or {}).get("pid"))
            )
        )
        info = read_job(remote)
        assert info is not None
        assert process_alive(info["pid"], info["pw_start"])
        os.kill(info["supervisor_pid"], signal.SIGUSR1)
        proc.wait(timeout=15)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
    final = read_job(remote)
    assert final is not None
    assert final["state"] == "timeout"
    assert proc.returncode == 0
    command = final["command"]
    assert command == [
        "srun",
        "-n",
        "4",
        str(fake_qe / "pw.x"),
        "-nk",
        "2",
        "-in",
        "pw.in",
    ]
    assert not process_alive(final["pid"], final["pw_start"])


def test_supervisor_sigusr1_times_out_a_workflow_step(
    calc, tmp_path, fake_remote, fake_qe, monkeypatch
) -> None:
    profile = make_profile(tmp_path)
    install_runtime(profile)
    conn = connection_for(profile, tmp_path)
    workflow = plan_workflow(calc, ["dos"])
    submission = submit_remote(
        workflow,
        profile,
        RunSpec(nprocs=2, timeout_s=600),
        connection=conn,
        workdir=tmp_path / "job",
        digest=DIGEST,
    )
    remote = Path(submission.remote_dir)
    monkeypatch.setenv("PATH", f"{fake_qe}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("PWGUI_FAKE_HOLD", "nscf")
    proc = subprocess.Popen(
        [sys.executable, "-m", "pwgui.core.run.supervisor", str(remote)],
        cwd=remote,
        env=dict(os.environ),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        wait_for(
            lambda: (
                (info := read_job(remote) or {}).get("current") == "nscf"
                and bool(info.get("pid"))
                and process_alive(info["pid"], info["pw_start"])
            )
        )
        info = read_job(remote)
        assert info is not None
        os.kill(info["supervisor_pid"], signal.SIGUSR1)
        proc.wait(timeout=15)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
    final = read_job(remote)
    assert final is not None
    assert final["state"] == "timeout"
    assert final["steps"]["scf"]["state"] == "done"
    assert final["steps"]["nscf"]["state"] == "timeout"
    assert final["steps"]["dos"]["state"] == "timeout"
    assert not process_alive(final["pid"], final["pw_start"])


def test_submit_remote_nodes_reach_the_batch_script(
    calc, tmp_path, fake_remote, monkeypatch
) -> None:
    profile = make_profile(tmp_path, workroot=str(tmp_path / "remote runs"))
    install_runtime(profile)
    monkeypatch.setenv("FAKE_REMOTE_SBATCH_OUT", "77")
    workdir = tmp_path / "nodes job"
    submit_remote(
        calc,
        profile,
        RunSpec(nprocs=8),
        connection=connection_for(profile, tmp_path),
        workdir=workdir,
        digest=DIGEST,
        nodes=3,
    )
    assert "#SBATCH --nodes=3" in (workdir / SCRIPT_NAME).read_text()
