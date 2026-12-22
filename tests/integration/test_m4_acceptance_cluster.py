# SPDX-License-Identifier: GPL-3.0-or-later
"""M4 acceptance on a real Slurm cluster (marker ``cluster``; docs/implementation/M4.md §4).

Skipped unless ``PWGUI_TEST_CLUSTER=<profile>`` names a cluster profile of YOUR configuration
(the file ``pwgui cluster add`` wrote, or ``PWGUI_TEST_CLUSTER_CONFIG``), because logins are
interactive (password, OTP). Either open the shared connection first::

    pwgui cluster connect NAME
    PWGUI_TEST_CLUSTER=NAME PWGUI_TEST_PSEUDO_DIR=DIR pytest -m cluster tests/integration

or run pytest with ``-s`` so ssh can ask on the terminal. The session's one login serves every
test: background polling never prompts (a test checks that).

Needs the Si and the test pseudopotentials of ``tools/fetch_test_pseudos.py`` (they are uploaded
with each job). The cluster must provide ``pw.x``, ``dos.x`` and ``bands.x`` through the
profile's setup lines, and Python ≥ 3.11 (PWGui's runtime is installed on first use;
``PWGUI_TEST_CLUSTER_OFFLINE=1`` uploads wheels instead of using PyPI there).

Knobs: ``PWGUI_TEST_CLUSTER_RANKS`` (MPI ranks, default 2), ``PWGUI_TEST_CLUSTER_WAIT_S``
(longest wait for one job including queue time, default 3600). Each test removes the remote
directories it made. A local run of the same workflow is the reference when the local machine
has pw.x, dos.x and bands.x on PATH; otherwise the physics checks (Si gap, E_F) stand alone.
"""

from __future__ import annotations

import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk

from pwgui.config import Config, default_config_path
from pwgui.core.qe.options import CalcOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.qe.pw_out import read_pw_out
from pwgui.core.remote.jobs import RemoteJob, RemoteWorkflowJob, delete_remote, submit_remote
from pwgui.core.remote.probe import probe_remote_pw
from pwgui.core.remote.profiles import ClusterProfile
from pwgui.core.remote.runtime import check_remote_python, install_runtime
from pwgui.core.remote.ssh import Connection
from pwgui.core.run.jobfile import FINAL_STATES
from pwgui.core.run.local import RunSpec, attach, submit
from pwgui.core.run.workflow import submit_workflow
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.electronic_data import load_electronic
from pwgui.core.workflow.recipes import plan_workflow

pytestmark = pytest.mark.cluster

PROFILE = os.environ.get("PWGUI_TEST_CLUSTER") or None
#: read at import, before the autouse fixture points PWGUI_CONFIG at a temporary file
REAL_CONFIG = Path(os.environ.get("PWGUI_TEST_CLUSTER_CONFIG") or default_config_path())
RANKS = int(os.environ.get("PWGUI_TEST_CLUSTER_RANKS", "2"))
WAIT_S = float(os.environ.get("PWGUI_TEST_CLUSTER_WAIT_S", "3600"))
SI = "Si.pbe-n-kjpaw_psl.1.0.0.UPF"
LOCAL_PROGRAMS = ("pw.x", "dos.x", "bands.x")

if PROFILE is None:
    pytest.skip("PWGUI_TEST_CLUSTER=<profile> is not set", allow_module_level=True)


# ---------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def profile() -> ClusterProfile:
    try:
        return Config.load_file(REAL_CONFIG).cluster(PROFILE)
    except Exception as exc:  # unknown profile, unreadable file
        pytest.skip(f"cluster {PROFILE!r} is not in {REAL_CONFIG}: {exc}")


@pytest.fixture(scope="module")
def connection(profile) -> Connection:
    """The session's one login (or the master the user opened before)."""
    conn = Connection(profile)
    if not conn.alive():
        if not sys.__stdin__ or not sys.__stdin__.isatty():
            pytest.fail(
                f"No open connection to {profile.name}: run `pwgui cluster connect "
                f"{profile.name}` first, or run pytest with -s so ssh can ask for the password."
            )
        conn.connect()
    assert conn.alive()
    return conn


@pytest.fixture(scope="module")
def runtime(profile, connection) -> None:
    install_runtime(profile, connection, offline=bool(os.environ.get("PWGUI_TEST_CLUSTER_OFFLINE")))


@pytest.fixture(scope="module")
def silicon_pseudo():
    pseudo_dir = os.environ.get("PWGUI_TEST_PSEUDO_DIR")
    if not pseudo_dir:
        pytest.skip("needs PWGUI_TEST_PSEUDO_DIR (tools/fetch_test_pseudos.py)")
    library = PseudoLibrary([Path(pseudo_dir)])
    library.refresh()
    try:
        return library.get(SI)
    except Exception:
        pytest.skip(f"{SI} not in PWGUI_TEST_PSEUDO_DIR")


@pytest.fixture
def remote_dirs(profile, connection):
    """Remote directories to remove after the test (only the ones the test made)."""
    made: list[RemoteJob] = []
    yield made
    for job in made:
        try:
            delete_remote(job.submission, connection=connection, confirmed=True)
        except Exception as exc:  # best effort: report, do not hide the test's own result
            print(f"could not remove {job.submission.remote_dir}: {exc}")


def silicon(pseudo, cells: int = 1):
    structure = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    if cells > 1:
        from pwgui.core.structure.build import supercell

        structure = supercell(structure, np.diag([cells] * 3))
    return structure


def scf_calc(pseudo, **options):
    return build_pw(
        silicon(pseudo),
        {"Si": pseudo},
        CalcOptions(precision="low", occupations="fixed", **options),
    )


def heavy_calc(pseudo):
    """A calculation that runs for many minutes (a 16-atom cell at high precision): for the
    cancel and time-limit tests."""
    return build_pw(
        silicon(pseudo, cells=2),
        {"Si": pseudo},
        CalcOptions(precision="high", kspacing=0.15, occupations="fixed"),
    )


def bands_workflow(pseudo):
    options = CalcOptions(precision="low", occupations="fixed")
    calc = build_pw(silicon(pseudo), {"Si": pseudo}, options)
    return plan_workflow(calc, ["bands", "dos"], options.post, name="Si bands")


def spec(**kwargs) -> RunSpec:
    return RunSpec(nprocs=RANKS, **kwargs)


def submit_cluster(target, profile, connection, workdir: Path, remote_dirs, run_spec: RunSpec):
    submission = submit_remote(
        target, profile, run_spec, connection=connection, workdir=workdir, name=workdir.name
    )
    job = attach(workdir)
    assert isinstance(job, RemoteJob)
    assert submission.job_id
    remote_dirs.append(job)
    return job


def wait_until(predicate, timeout_s: float, what: str) -> None:
    deadline = time.monotonic() + timeout_s
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out waiting for {what}")
        time.sleep(5)


def local_programs() -> bool:
    return all(shutil.which(p) for p in LOCAL_PROGRAMS)


# ---------------------------------------------------------------------------- tests
def test_login_python_and_runtime(profile, connection, runtime) -> None:
    """Connect, find Python ≥ 3.11, and PWGui's runtime is in place (installed on first use)."""
    assert check_remote_python(connection, profile).startswith("3.")
    try:  # informational: the compute node's PATH (setup lines) is what jobs use
        print("pw.x on the login node:", probe_remote_pw(connection, profile).describe())
    except Exception as exc:
        print("pw.x not found on the login node:", exc)


def test_si_scf_runs_fetches_and_matches_local(
    profile, connection, runtime, silicon_pseudo, tmp_path, remote_dirs
) -> None:
    calc = scf_calc(silicon_pseudo)
    job = submit_cluster(calc, profile, connection, tmp_path / "si-scf", remote_dirs, spec())
    state = job.wait(timeout_s=WAIT_S)
    assert state == "done", job.info()
    assert job.submission.complete  # fetched once when final
    out = (tmp_path / "si-scf" / "pw.out").read_text()
    assert "JOB DONE" in out
    assert not list((tmp_path / "si-scf").rglob("*.wfc*"))  # wavefunctions stay on the cluster
    step = read_pw_out(tmp_path / "si-scf" / "pw.out").last_step
    assert step is not None
    energy = step.energy_ev
    if shutil.which("pw.x"):
        local = submit_local(calc, tmp_path / "si-scf-local")
        assert energy == pytest.approx(local, abs=2e-4)  # same code, other ranks and node
    else:
        assert -95 * 13.6057 < energy < -90 * 13.6057  # Si 2 atoms, PAW, about −93.5 Ry


def submit_local(calc, workdir: Path) -> float:
    cfg = Config(
        qe_bin_dir=Path(shutil.which("pw.x") or "").parent,
        mpirun=os.environ.get("PWGUI_TEST_MPIRUN"),
    )
    local = submit(calc, workdir, cfg, RunSpec(nprocs=2 if cfg.mpirun else 1))
    assert local.wait(timeout_s=600) == "done"
    step = read_pw_out(workdir / "pw.out").last_step
    assert step is not None
    return step.energy_ev


def test_bands_workflow_survives_closing_the_gui_and_matches_local(
    profile, connection, runtime, silicon_pseudo, tmp_path, remote_dirs
) -> None:
    """The GUI is gone while the job is queued or running: a new process (here a new object
    that reads only the mirror) finds the job, fetches it, and the bands and DOS equal a local
    run of the same workflow."""
    workflow = bands_workflow(silicon_pseudo)
    workdir = tmp_path / "si-bands"
    job = submit_cluster(workflow, profile, connection, workdir, remote_dirs, spec())
    job_id = job.submission.job_id
    del job  # "close the GUI": nothing but remote.json and the mirror remain

    reopened = attach(workdir)  # "reopen": a fresh connection object over the same master
    assert isinstance(reopened, RemoteWorkflowJob)
    assert reopened.submission.job_id == job_id
    remote_dirs[-1] = reopened
    state = reopened.wait(timeout_s=WAIT_S)
    assert state == "done", (reopened.step_states(), reopened.info().get("steps"))
    assert reopened.submission.complete

    remote = load_electronic(workdir)
    assert not remote.notes, remote.notes
    assert remote.bands is not None
    assert remote.dos is not None
    assert remote.edges is not None
    gap = remote.edges.gap_ev
    assert gap is not None
    assert 0.4 < gap < 0.8  # Si at Low precision (M2.md §4)
    assert np.linalg.norm(remote.bands.kpoints[remote.edges.vbm_k]) < 1e-6  # VBM at Γ

    if not local_programs():
        return
    local_dir = tmp_path / "si-bands-local"
    cfg = Config(
        qe_bin_dir=Path(shutil.which("pw.x") or "").parent,
        mpirun=os.environ.get("PWGUI_TEST_MPIRUN"),
    )
    local_job = submit_workflow(
        bands_workflow(silicon_pseudo), local_dir, cfg, RunSpec(nprocs=2 if cfg.mpirun else 1)
    )
    assert local_job.wait(timeout_s=900) == "done"
    reference = load_electronic(local_dir)
    assert remote.bands.energies_ev.shape == reference.bands.energies_ev.shape
    np.testing.assert_allclose(remote.bands.energies_ev, reference.bands.energies_ev, atol=2e-3)
    assert remote.bands.fermi_ev == pytest.approx(reference.bands.fermi_ev, abs=2e-3)
    np.testing.assert_allclose(remote.dos.dos, reference.dos.dos, rtol=0, atol=5e-2)


def test_cancel_while_queued_or_just_started(
    profile, connection, runtime, silicon_pseudo, tmp_path, remote_dirs
) -> None:
    """Cancel right after submitting: pending → scancel, or already running → cancel file."""
    job = submit_cluster(
        heavy_calc(silicon_pseudo), profile, connection, tmp_path / "cancel-q", remote_dirs, spec()
    )
    job.cancel()
    state = job.wait(timeout_s=600)
    assert state == "cancelled", job.info()


def test_cancel_while_running_keeps_the_output(
    profile, connection, runtime, silicon_pseudo, tmp_path, remote_dirs
) -> None:
    job = submit_cluster(
        heavy_calc(silicon_pseudo), profile, connection, tmp_path / "cancel-r", remote_dirs, spec()
    )
    wait_until(
        lambda: (job.sync() or True) and job.info().get("state") == "running",
        WAIT_S,
        "the job to start running",
    )
    wait_until(lambda: (job.sync() or True) and (job.workdir / "pw.out").exists(), 600, "pw.out")
    job.cancel()
    state = job.wait(timeout_s=600)
    assert state == "cancelled", job.info()
    assert "Program PWSCF" in (job.workdir / "pw.out").read_text()  # the partial output is kept


def test_time_limit_ends_as_timeout_with_its_outputs(
    profile, connection, runtime, silicon_pseudo, tmp_path, remote_dirs
) -> None:
    job = submit_cluster(
        heavy_calc(silicon_pseudo),
        profile,
        connection,
        tmp_path / "timeout",
        remote_dirs,
        spec(timeout_s=120),  # Slurm --time=00:02:00; the heavy run needs far longer
    )
    state = job.wait(timeout_s=WAIT_S)
    assert state == "timeout", job.info()
    assert "Program PWSCF" in (job.workdir / "pw.out").read_text()


def test_background_polling_never_prompts(
    profile, connection, runtime, silicon_pseudo, tmp_path, remote_dirs
) -> None:
    """With the master connection closed, a poll returns at once instead of prompting (BatchMode
    forbids a password or OTP prompt): "disconnected" on sites that need one. Connecting again
    recovers without a new job."""
    job = submit_cluster(
        heavy_calc(silicon_pseudo), profile, connection, tmp_path / "poll", remote_dirs, spec()
    )
    try:
        assert connection.close() or True
        started = time.monotonic()
        result = job.poll(timeout_s=60)
        assert time.monotonic() - started < 60  # it returned instead of waiting for input
        if result.disconnected:  # password/OTP sites: BatchMode refuses to ask
            job.apply_poll(result)
            assert job.status() in ("submitted", "running")  # the last known state is kept
        else:  # a site that allows key login without the master: nothing to refuse
            print("non-interactive login works here; the disconnected state was not exercised")
    finally:
        if not connection.alive():
            connection.connect()  # the one explicit login, as the GUI's Connect button
        assert connection.alive()
    assert not job.poll().disconnected
    job.cancel()
    assert job.wait(timeout_s=600) in FINAL_STATES
