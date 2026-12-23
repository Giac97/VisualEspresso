# SPDX-License-Identifier: GPL-3.0-or-later
"""Submit a calculation or workflow to a cluster's Slurm queue (M4 WP3).

:func:`submit_remote` stages the job directory on the desktop exactly as a local submit does,
except that:

- commands are not built here: ``job.json`` records the launcher settings and an empty
  ``bin_dir``; the supervisor on the compute node resolves each command with the code registry
  (decision D7);
- the unique pseudopotentials are copied into ``pseudo/`` and the inputs point there, so the
  run never depends on the desktop's paths;
- a deterministic ``job.sh`` is written, the directory is uploaded over the shared ssh
  connection and ``sbatch --parsable`` is run. The Slurm job ID (and federated cluster) is kept
  in the local, never-synced ``remote.json``;
- no supervisor runs on the desktop. The local directory is a mirror that WP4 polls and fetches.

Submitting requires the PWGui runtime for this package hash to be installed on the cluster
(:func:`~pwgui.core.remote.runtime.is_installed`); callers offer
:func:`~pwgui.core.remote.runtime.install_runtime` when it is missing.
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import shlex
import shutil
import tempfile
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, cast

from pwgui.config import Config, default_runs_dir
from pwgui.core.codes.registry import PROGRAMS
from pwgui.core.qe.pseudos import PseudoInfo, file_md5
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.qe.pw_rules import run_targets
from pwgui.core.remote.launcher import launcher_settings
from pwgui.core.remote.profiles import DEFAULT_WORKROOT, ClusterProfile
from pwgui.core.remote.runtime import is_installed, package_hash, resolve_remote_dir
from pwgui.core.remote.slurm import (
    ACTIVE_SLURM_STATES,
    SlurmQuery,
    SlurmStatus,
    batch_script,
    format_slurm_time,
    lookup_status,
    map_slurm_state,
    parse_sbatch,
    query_slurm,
    sbatch_command,
    scancel_command,
)
from pwgui.core.remote.ssh import Connection
from pwgui.core.run.jobfile import (
    CANCEL_FILE,
    ERROR_NAME,
    FINAL_STATES,
    FORMAT,
    INPUT_NAME,
    JOB_FILE,
    OUTPUT_NAME,
    REMOTE_FILE,
    SUPERVISOR_LOG,
    JobState,
    now,
    write_job,
)
from pwgui.core.run.local import (
    LocalJob,
    RunSpec,
    xml_path_for,
)
from pwgui.core.run.workflow import STEPS_DIR, WORKFLOW_FILE, WorkflowJob, plan_resume
from pwgui.core.workflow.model import Workflow
from pwgui.errors import PwguiError, RemoteError, ValidationError

#: local name of the Slurm batch script in a staged job directory
SCRIPT_NAME = "job.sh"
#: pseudopotential directory inside a staged job, relative to the job root
PSEUDO_DIR = "pseudo"
REMOTE_FORMAT = 1
SUBMIT_TIMEOUT_S = 60.0
#: how long a running job gets to stop after the remote ``cancel`` file, before ``scancel``
CANCEL_SCANCEL_DELAY_S = 60.0
#: largest output file pulled by :meth:`RemoteJob.sync` (wavefunctions are never synced)
SYNC_MAX_SIZE = "10M"
SYNC_TIMEOUT_S = 120.0
FETCH_TIMEOUT_S = 600.0
#: files :meth:`RemoteJob.fetch` leaves on the cluster (decision D8)
EXCLUDE_PATTERNS = (
    *("*.wfc*", "wfc*.dat", "wfc*.hdf5", "*.mix*", "mix_rho*", "_ph*"),
    *("ns.wf*", "ndb.pp*", "ndb.dipoles*", "ndb.BS_*"),  # Yambo's largest databases
    *("*.ephmat", "*.epmatwp", "*.epmatk*", "[FI]epmatk*", "sparse*_*"),  # EPW's matrix elements
)


def _live_log_filters() -> list[str]:
    """rsync filters for the files programs report their progress to beside their output."""
    patterns = dict.fromkeys(log for p in PROGRAMS.values() for log in p.live_logs)
    folders = dict.fromkeys(p.rpartition("/")[0] for p in patterns if "/" in p)
    return [f"--include=/steps/*/{name}" for name in (*(f"{d}/" for d in folders), *patterns)]


@dataclass(frozen=True)
class RemoteSubmission:
    """What ``remote.json`` records after a successful submission."""

    workdir: Path  # local mirror
    profile: str
    host: str
    remote_dir: str
    job_id: str
    cluster: str | None = None
    script: str = SCRIPT_NAME
    kind: Literal["single", "workflow"] = "single"
    name: str = ""
    submitted: float = 0.0
    complete: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": REMOTE_FORMAT,
            "profile": self.profile,
            "host": self.host,
            "remote_dir": self.remote_dir,
            "job_id": self.job_id,
            "cluster": self.cluster,
            "script": self.script,
            "kind": self.kind,
            "name": self.name,
            "submitted": self.submitted,
            "complete": self.complete,
        }


def _parse_remote(data: Mapping[str, Any], workdir: Path) -> RemoteSubmission:
    path = workdir / REMOTE_FILE
    fmt = data.get("format")
    if isinstance(fmt, bool) or fmt != REMOTE_FORMAT:
        raise RemoteError(
            f"{path} is format {fmt!r}, expected {REMOTE_FORMAT}; it was written by "
            "another PWGui version."
        )
    try:

        def text_field(key: str, default: str | None = None) -> str:
            value = data.get(key, default)
            if not isinstance(value, str):
                raise ValueError(f"{key} must be a string")
            return value

        kind = text_field("kind")
        if kind not in ("single", "workflow"):
            raise ValueError(f"unknown kind {kind!r}")
        cluster_value = data.get("cluster")
        if cluster_value is not None and not isinstance(cluster_value, str):
            raise ValueError("cluster must be a string or null")
        submitted_value = data.get("submitted", 0.0)
        if isinstance(submitted_value, bool) or not isinstance(submitted_value, (int, float)):
            raise ValueError("submitted must be a number")
        complete_value = data.get("complete", False)
        if not isinstance(complete_value, bool):
            raise ValueError("complete must be a boolean")
        return RemoteSubmission(
            workdir=workdir,
            profile=text_field("profile"),
            host=text_field("host"),
            remote_dir=text_field("remote_dir"),
            job_id=text_field("job_id"),
            cluster=cluster_value,
            script=text_field("script", SCRIPT_NAME),
            kind=kind,  # type: ignore[arg-type]
            name=text_field("name", ""),
            submitted=float(submitted_value),
            complete=complete_value,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise RemoteError(f"{path} is unreadable ({exc}).") from None


def read_remote(workdir: str | Path) -> RemoteSubmission | None:
    """The remote submission recorded in ``workdir/remote.json`` (None if there is none)."""
    workdir = Path(workdir)
    path = workdir / REMOTE_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise RemoteError(f"{path} is unreadable ({exc}).") from None
    if not isinstance(data, dict):
        raise RemoteError(f"{path} does not hold a JSON object.")
    return _parse_remote(data, workdir)


def is_remote(workdir: str | Path) -> bool:
    """True when ``workdir`` is the local mirror of a submitted remote job."""
    return (Path(workdir) / REMOTE_FILE).exists()


def write_remote(workdir: str | Path, submission: RemoteSubmission) -> Path:
    """Atomically write ``remote.json``."""
    workdir = Path(workdir)
    path = workdir / REMOTE_FILE
    tmp = path.with_name(f".{REMOTE_FILE}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(submission.to_dict(), fh, indent=1, sort_keys=True)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return path


def _new_workdir(name: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "job"
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return default_runs_dir() / f"{stamp}-{safe}-{uuid.uuid4().hex[:8]}"


def _clean_stage(workdir: Path, workflow: bool) -> None:
    stale = [
        "CRASH",
        OUTPUT_NAME,
        ERROR_NAME,
        CANCEL_FILE,
        JOB_FILE,
        SUPERVISOR_LOG,
        REMOTE_FILE,
        SCRIPT_NAME,
    ]
    if workflow:
        stale += [WORKFLOW_FILE]
    for name in stale:
        (workdir / name).unlink(missing_ok=True)
    if workflow and (workdir / STEPS_DIR).exists():
        shutil.rmtree(workdir / STEPS_DIR)
    if (workdir / PSEUDO_DIR).exists():
        shutil.rmtree(workdir / PSEUDO_DIR)
    (workdir / PSEUDO_DIR).mkdir(parents=True, exist_ok=True)


def _pseudo_digests(pseudos: Mapping[str, PseudoInfo]) -> dict[str, tuple[PseudoInfo, str]]:
    out: dict[str, tuple[PseudoInfo, str]] = {}
    for kind, info in pseudos.items():
        try:
            digest = file_md5(info.path)
        except OSError as exc:
            raise RemoteError(
                f"Cannot read pseudopotential {info.path} for kind {kind!r}: {exc.strerror or exc}."
            ) from None
        out[kind] = (info, digest)
    return out


def _copy_pseudos(
    digests: Mapping[str, tuple[PseudoInfo, str]], destination: Path
) -> dict[str, str]:
    """Copy unique pseudopotentials into ``destination``; return md5 by file name."""
    destination.mkdir(parents=True, exist_ok=True)
    unique: dict[str, tuple[PseudoInfo, str]] = {}
    for info, digest in digests.values():
        previous = unique.get(info.filename)
        if previous is not None and previous[1] != digest:
            raise RemoteError(
                f"Two different pseudopotentials are both called {info.filename} "
                f"({previous[0].path} and {info.path}); rename one."
            )
        unique[info.filename] = (info, digest)
    md5s: dict[str, str] = {}
    for filename, (info, digest) in sorted(unique.items()):
        target = destination / filename
        try:
            shutil.copy2(info.path, target)
        except OSError as exc:
            raise RemoteError(
                f"Cannot copy pseudopotential {info.path}: {exc.strerror or exc}."
            ) from None
        actual = file_md5(target)
        if actual != digest:
            raise RemoteError(
                f"Pseudopotential {info.path} changed while it was being staged for the "
                "cluster; run the submission again."
            )
        md5s[filename] = digest
    return md5s


def _staged_info(info: PseudoInfo, digest: str) -> PseudoInfo:
    """The same pseudopotential, located at its staged relative path ``pseudo/<filename>``."""
    return dataclasses.replace(info, path=Path(PSEUDO_DIR) / info.filename, md5=digest)


def _submit_connection(profile: ClusterProfile, connection: Connection | None) -> Connection:
    if connection is not None:
        return connection
    # The caller should have opened (and authenticated) the shared master connection first
    # (Connect / Run); BackgroundMode=yes is used for every call here, so this never prompts.
    return Connection(profile)


def _ensure_runtime(connection: Connection, profile: ClusterProfile, digest: str) -> None:
    if is_installed(connection, profile, digest):
        return
    raise RemoteError(
        f"PWGui runtime {digest[:12]} is not installed on cluster {profile.name!r}. "
        f"Install it first with 'pwgui cluster install {profile.name}' or Preferences → Clusters."
    )


def _remote_directory(connection: Connection, profile: ClusterProfile, workdir: Path) -> str:
    logical = f"{profile.workroot.rstrip('/')}/{workdir.name}"
    return resolve_remote_dir(connection, logical, create=True)


def _stage_single(
    calc: PwCalculation,
    workdir: Path,
    profile: ClusterProfile,
    spec: RunSpec,
    *,
    name: str,
    force: bool,
) -> tuple[dict[str, Any], str]:
    """Write ``pw.in``, ``pseudo/`` and ``job.json``; return the job record and display name."""
    staged = dataclasses.replace(calc, pseudo_dir=Path(PSEUDO_DIR))
    text = staged.to_text(force=force)  # validates before anything is written
    digests = _pseudo_digests(calc.pseudos)
    _clean_stage(workdir, workflow=False)
    _copy_pseudos(digests, workdir / PSEUDO_DIR)
    (workdir / INPUT_NAME).write_text(text, encoding="utf-8")
    xml = xml_path_for(staged, workdir)
    job_name = name or calc.structure.label or calc.structure.formula
    job: dict[str, Any] = {
        "format": FORMAT,
        "state": "submitted",
        "name": job_name,
        "program": "pw.x",
        "input_name": INPUT_NAME,
        "launcher": launcher_settings(profile),
        "bin_dir": "",
        "nprocs": spec.nprocs,
        "npool": spec.npool,
        "omp_threads": spec.omp_threads,
        "extra_args": list(spec.extra_args),
        "timeout_s": spec.timeout_s,
        "xml": os.path.relpath(xml, workdir),
        "serial_fallback": spec.nprocs > 1 and not profile.launcher,
        "submitted": now(),
        "host": profile.host,
        "targets": run_targets(calc.params()).to_dict(),
    }
    write_job(workdir, job)
    return job, job_name


def _stage_workflow(
    workflow: Workflow,
    workdir: Path,
    profile: ClusterProfile,
    spec: RunSpec,
    *,
    name: str,
    force: bool,
) -> tuple[dict[str, Any], str]:
    """Write ``workflow.json`` (no desktop paths), ``pseudo/`` and ``job.json``."""
    from pwgui.core.workflow.render import render_all

    digests = _pseudo_digests(workflow.root.pseudos)
    staged_pseudos = {kind: _staged_info(info, digest) for kind, (info, digest) in digests.items()}
    # Steps run in steps/<name>/: the copied pseudopotentials are two levels up.
    staged_calc = dataclasses.replace(
        workflow.root,
        pseudos=staged_pseudos,
        pseudo_dir=Path("..") / ".." / PSEUDO_DIR,
    )
    staged_workflow = dataclasses.replace(workflow, root=staged_calc)
    rendered = render_all(staged_workflow)
    errors = [
        (step, issue)
        for step, r in rendered.items()
        for issue in r.issues
        if issue.level == "error"
    ]
    if errors and not force:
        summary = "; ".join(f"{step}: {i.message}" for step, i in errors[:3])
        more = f" (and {len(errors) - 3} more)" if len(errors) > 3 else ""
        raise ValidationError(f"The workflow has errors: {summary}{more}", [i for _, i in errors])
    _clean_stage(workdir, workflow=True)
    _copy_pseudos(digests, workdir / PSEUDO_DIR)
    (workdir / WORKFLOW_FILE).write_text(
        json.dumps(staged_workflow.to_dict(), indent=1, sort_keys=True), encoding="utf-8"
    )
    steps: dict[str, dict[str, Any]] = {}
    for step in staged_workflow.steps:
        entry: dict[str, Any] = {
            "state": "pending",
            "kind": step.kind,
            "program": step.program,
            "parent": step.parent,
        }
        calc = rendered[step.name].calculation
        if calc is not None:
            entry["xml"] = str(xml_path_for(calc, Path(".")))
            # thresholds depend on the parameters only, not on the structure a relaxation gives
            entry["targets"] = run_targets(calc.params()).to_dict()
        steps[step.name] = entry
    job_name = name or staged_workflow.name
    job: dict[str, Any] = {
        "format": FORMAT,
        "kind": "workflow",
        "state": "submitted",
        "name": job_name,
        "order": [s.name for s in staged_workflow.steps],
        "steps": steps,
        "current": None,
        "launcher": launcher_settings(profile),
        "bin_dir": "",
        "nprocs": spec.nprocs,
        "npool": spec.npool,
        "omp_threads": spec.omp_threads,
        "extra_args": list(spec.extra_args),
        "timeout_s": spec.timeout_s,
        "serial_fallback": spec.nprocs > 1 and not profile.launcher,
        "submitted": now(),
        "host": profile.host,
    }
    write_job(workdir, job)
    return job, job_name


def submit_remote(
    target: PwCalculation | Workflow,
    profile: ClusterProfile,
    spec: RunSpec | None = None,
    *,
    connection: Connection | None = None,
    workdir: str | Path | None = None,
    force: bool = False,
    name: str = "",
    digest: str | None = None,
    nodes: int | None = None,
) -> RemoteSubmission:
    """Stage ``target`` locally, upload it and submit it to Slurm with ``sbatch --parsable``.

    Returns the :class:`RemoteSubmission` recorded in ``workdir/remote.json``. The caller should
    have opened (and authenticated) the shared ssh connection; every command here uses
    ``BatchMode=yes`` and never prompts.
    """
    spec = spec or RunSpec()
    if isinstance(target, Workflow):
        workflow_target: Workflow | None = target
        calc_target: PwCalculation | None = None
        fallback_name = target.name
    elif isinstance(target, PwCalculation):
        workflow_target = None
        calc_target = target
        fallback_name = target.structure.label or target.structure.formula
    else:
        raise RemoteError(
            f"Cannot submit {type(target).__name__} to a cluster: expected a calculation or "
            "a workflow."
        )
    job_name = name or fallback_name
    workdir_path = (
        Path(workdir).resolve() if workdir is not None else _new_workdir(job_name).resolve()
    )
    conn = _submit_connection(profile, connection)
    package_digest = digest or package_hash()
    _ensure_runtime(conn, profile, package_digest)
    workdir_path.mkdir(parents=True, exist_ok=True)
    if workflow_target is not None:
        job, job_name = _stage_workflow(
            workflow_target, workdir_path, profile, spec, name=name, force=force
        )
        kind: Literal["single", "workflow"] = "workflow"
    elif calc_target is not None:
        job, job_name = _stage_single(
            calc_target, workdir_path, profile, spec, name=name, force=force
        )
        kind = "single"
    else:  # pragma: no cover - the branch above raises
        raise RemoteError("Expected a calculation or a workflow.")
    remote_dir = _remote_directory(conn, profile, workdir_path)
    script = batch_script(profile, spec, package_digest, remote_dir, name=job_name, nodes=nodes)
    (workdir_path / SCRIPT_NAME).write_text(script, encoding="utf-8")
    conn.put(f"{workdir_path}/", f"{remote_dir}/")
    command = sbatch_command(SCRIPT_NAME)
    result = conn.run(
        f"cd {shlex.quote(remote_dir)} && {shlex.join(command)}",
        timeout_s=SUBMIT_TIMEOUT_S,
    )
    if not result.ok:
        detail = (result.stderr or result.stdout).strip()
        raise RemoteError(
            f"sbatch failed on {profile.host} (exit {result.returncode})"
            + (f": {detail}" if detail else ".")
        )
    try:
        submission = parse_sbatch(result.stdout)
    except RemoteError as exc:
        raise RemoteError(f"sbatch on {profile.host}: {exc}") from None
    remote = RemoteSubmission(
        workdir=workdir_path,
        profile=profile.name,
        host=profile.host,
        remote_dir=remote_dir,
        job_id=submission.job_id,
        cluster=submission.cluster,
        script=SCRIPT_NAME,
        kind=kind,
        name=str(job.get("name", job_name)),
        submitted=float(job.get("submitted", now())),
    )
    write_remote(workdir_path, remote)
    return remote


def resume_remote(
    job: RemoteWorkflowJob, timeout_s: float | None = None, *, digest: str | None = None
) -> RemoteWorkflowJob:
    """Submit a stopped remote workflow again in its directory on the cluster
    (:func:`~pwgui.core.run.workflow.plan_resume`), with its batch script. The scratch files that
    ph.x continues from are still there. The connection must be open."""
    record, renames = plan_resume(job, timeout_s)
    for entry in record["steps"].values():
        if entry["state"] != "done":
            entry.pop("command", None)  # built on the compute node again
    package_digest = digest or package_hash()
    connection, workdir = job.connection, job.workdir
    _ensure_runtime(connection, job.profile, package_digest)
    script_path = workdir / job.submission.script
    try:
        # the job may have been submitted by an older PWGui, which cannot resume
        script = re.sub(r"\b[0-9a-f]{64}\b", package_digest, script_path.read_text("utf-8"))
    except OSError as exc:
        raise RemoteError(f"Cannot read {script_path}: {exc.strerror or exc}.") from None
    if timeout_s is not None:
        limit = f"#SBATCH --time={format_slurm_time(timeout_s)}"
        script = re.sub(r"(?m)^#SBATCH --time=.*$", limit, script)
    remote = job.submission.remote_dir.rstrip("/")
    moves = "".join(
        f"if [ -e {shlex.quote(old)} ]; then mv -f {shlex.quote(old)} {shlex.quote(new)}; fi; "
        for old, new in renames
    )
    connection.run(
        f"cd {shlex.quote(remote)} && test -f {JOB_FILE} && {{ rm -f {CANCEL_FILE}; {moves}}}",
        timeout_s=SUBMIT_TIMEOUT_S,
    ).check(f"preparing {remote} on {job.profile.host} (was it deleted?)")
    with tempfile.TemporaryDirectory(prefix="pwgui-resume-") as tmp:
        staged = Path(tmp)
        write_job(staged, record)
        (staged / job.submission.script).write_text(script, encoding="utf-8")
        for name in (JOB_FILE, job.submission.script):
            connection.put(staged / name, f"{remote}/{name}")
    submission = _submit_again(job, float(record["submitted"]))
    # Slurm has it: the mirror follows
    for old, new in renames:
        if (workdir / old).exists():
            os.replace(workdir / old, workdir / new)
    script_path.write_text(script, encoding="utf-8")
    write_job(workdir, record)
    write_remote(workdir, submission)
    return RemoteWorkflowJob(workdir, submission, profile=job.profile, connection=connection)


def _submit_again(job: RemoteWorkflowJob, submitted_at: float) -> RemoteSubmission:
    """Hand a job's directory on the cluster to Slurm once more."""
    remote = job.submission.remote_dir.rstrip("/")
    result = job.connection.run(
        f"cd {shlex.quote(remote)} && {shlex.join(sbatch_command(job.submission.script))}",
        timeout_s=SUBMIT_TIMEOUT_S,
    ).check(f"sbatch on {job.profile.host}")
    submitted = parse_sbatch(result.stdout)
    return dataclasses.replace(
        job.submission,
        job_id=submitted.job_id,
        cluster=submitted.cluster,
        submitted=submitted_at,
        complete=False,
    )


def retry_remote(
    job: RemoteWorkflowJob,
    workflow: Workflow,
    spec: RunSpec,
    *,
    profile: ClusterProfile | None = None,
    nodes: int | None = None,
    digest: str | None = None,
) -> RemoteWorkflowJob:
    """:func:`~pwgui.core.run.retry.retry_workflow` in a job's directory on the cluster, with a new
    batch script (``profile``: the cluster's, perhaps with other Slurm settings). The connection
    must be open."""
    from pwgui.core.run.retry import archive_commands, prepare_retry, tidy

    prepared = prepare_retry(job, workflow, spec)
    profile = profile or job.profile
    if profile.host != job.profile.host:
        raise RemoteError(
            f"The workflow's files are on {job.profile.host}: retry it there, or start a new "
            "calculation."
        )
    connection, workdir = job.connection, job.workdir
    package_digest = digest or package_hash()
    _ensure_runtime(connection, profile, package_digest)
    remote = job.submission.remote_dir.rstrip("/")
    record = prepared.record
    name = str(record.get("name") or prepared.workflow.name)
    with tempfile.TemporaryDirectory(prefix="pwgui-retry-") as tmp:
        staged = Path(tmp)
        job_record, _ = _stage_workflow(
            prepared.workflow, staged, profile, spec, name=name, force=False
        )
        for key in ("launcher", "serial_fallback", "host"):
            record[key] = job_record[key]
        write_job(staged, record)
        script = batch_script(profile, spec, package_digest, remote, name=name, nodes=nodes)
        (staged / job.submission.script).write_text(script, encoding="utf-8")
        connection.run(
            f"cd {shlex.quote(remote)} && test -f {JOB_FILE} && {{ rm -f {CANCEL_FILE}; "
            f"{archive_commands(prepared)}; }}",
            timeout_s=SUBMIT_TIMEOUT_S,
        ).check(f"preparing {remote} on {profile.host} (was it deleted?)")
        connection.put(f"{staged}/", f"{remote}/")
        submission = _submit_again(job, float(record["submitted"]))
        # Slurm has it: the mirror follows
        tidy(workdir, prepared)
        (workdir / CANCEL_FILE).unlink(missing_ok=True)
        shutil.copytree(staged, workdir, dirs_exist_ok=True)
    write_remote(workdir, submission)
    return RemoteWorkflowJob(workdir, submission, profile=job.profile, connection=connection)


# ---------------------------------------------------------------------- WP4: mirror, poll, fetch
#: Slurm query timeout for polling a mirror
QUERY_TIMEOUT_S = 30.0
#: how often ``cancel`` asks Slurm whether the supervisor has stopped
CANCEL_POLL_S = 5.0
#: Slurm can report COMPLETED before the shared file system shows the supervisor's last job.json:
#: wait this long and fetch once more before believing that it never wrote one
STALE_JOB_RETRY_S = 5.0


@dataclass(frozen=True)
class RemoteJobStatus:
    """A remote mirror's state at one poll: the mapped Slurm/local state plus display info."""

    state: JobState
    message: str = ""
    disconnected: bool = False
    error: str | None = None
    slurm: SlurmStatus | None = None

    @property
    def final(self) -> bool:
        return self.state in FINAL_STATES

    @property
    def slurm_terminal(self) -> bool:
        """Slurm already ended the allocation (its job.json may still say running)."""
        return self.slurm is not None and self.slurm.state not in ACTIVE_SLURM_STATES


def _fallback_profile(submission: RemoteSubmission) -> ClusterProfile:
    """A minimal profile when the configured one was removed: polling and fetching only need
    the host (the remote directory is already recorded in remote.json)."""
    return ClusterProfile(
        name=submission.profile,
        host=submission.host,
        workroot=os.path.dirname(submission.remote_dir.rstrip("/")) or DEFAULT_WORKROOT,
    )


def _resolve_profile(
    submission: RemoteSubmission,
    *,
    profile: ClusterProfile | None = None,
    config: Config | None = None,
) -> ClusterProfile:
    if profile is not None:
        return profile
    try:
        loaded = config or Config.load()
        return loaded.cluster(submission.profile)
    except PwguiError:
        return _fallback_profile(submission)


class RemoteJob(LocalJob):
    """A submitted job's local mirror, polled through Slurm and rsynced over the shared ssh
    connection (M4 WP4). ``status()`` maps Slurm plus the mirrored ``job.json``;
    :meth:`sync` pulls the small files a live monitor reads, :meth:`fetch` pulls the full
    results except wavefunctions, and :meth:`cancel` stops it without prompting."""

    def __init__(
        self,
        workdir: str | Path,
        submission: RemoteSubmission | None = None,
        *,
        profile: ClusterProfile | None = None,
        connection: Connection | None = None,
        config: Config | None = None,
    ) -> None:
        workdir = Path(workdir)
        super().__init__(workdir)
        if submission is None:
            submission = read_remote(workdir)
        if submission is None:
            raise RemoteError(f"{workdir} has no remote.json: it is not a remote job mirror.")
        self.submission = submission
        self.profile = _resolve_profile(submission, profile=profile, config=config)
        self.connection = connection or Connection(self.profile)
        self._polled: RemoteJobStatus | None = None

    def __repr__(self) -> str:
        return f"{type(self).__name__}({str(self.workdir)!r})"

    # ------------------------------------------------------------------ polling
    def status_from_query(
        self, query: SlurmQuery, info: Mapping[str, Any] | None = None
    ) -> RemoteJobStatus:
        """Map one cluster query's answer for this job (no network I/O)."""
        record = dict(info if info is not None else self.info())
        if record.get("state") in FINAL_STATES:
            final = cast(JobState, record["state"])
            message = str(record.get("error") or "")
            return RemoteJobStatus(final, message)
        if query.error is not None:
            current = record.get("state", "submitted")
            state = cast(JobState, current if current in ("submitted", "running") else "submitted")
            return RemoteJobStatus(
                state,
                f"disconnected: {query.error}",
                disconnected=True,
                error=query.error,
            )
        slurm = lookup_status(query.statuses, self.submission.job_id)
        if slurm is None and not query.squeue_ok:
            # only accounting answered and it does not know the job: it may well be running
            why = "squeue did not answer"
            current = record.get("state", "submitted")
            state = cast(JobState, current if current in ("submitted", "running") else "submitted")
            return RemoteJobStatus(state, f"disconnected: {why}", disconnected=True, error=why)
        mapped = map_slurm_state(slurm if slurm is not None else "", record)
        return RemoteJobStatus(mapped.state, mapped.message, slurm=slurm)

    def poll(self, *, timeout_s: float = QUERY_TIMEOUT_S) -> RemoteJobStatus:
        """Query Slurm (one BatchMode ssh call plus, if needed, one sacct) and map the state."""
        info = self.info()
        if info.get("state") in FINAL_STATES:
            return self.status_from_query(SlurmQuery(), info)
        try:
            query = query_slurm(
                self.connection,
                [self.submission.job_id],
                self.submission.cluster,
                timeout_s=timeout_s,
            )
        except RemoteError as exc:
            query = SlurmQuery(error=str(exc))
        return self.status_from_query(query, info)

    def apply_poll(self, status: RemoteJobStatus) -> None:
        """Keep the latest poll's result so GUI-thread reads never touch ssh."""
        self._polled = status

    def refresh(self) -> RemoteJobStatus:
        """Ask Slurm once, bring the mirror up to date (small files while the job runs,
        everything once it ended) and keep the result for :meth:`status`."""
        result = self.poll()
        if not result.disconnected:
            if (result.final or result.slurm_terminal) and not self.submission.complete:
                result = self.fetch_final(result)
            elif result.state == "running":
                self.sync()
        self.apply_poll(result)
        return result

    def fetch_final(self, status: RemoteJobStatus) -> RemoteJobStatus:
        """Fetch the mirror of a job that Slurm has ended; its fetched ``job.json`` decides the
        state. If Slurm says the job completed but the file is not final yet, fetch once more."""
        self.fetch()
        lagging = status.slurm is None or status.slurm.state == "COMPLETED"
        if self.info().get("state") not in FINAL_STATES and lagging:
            time.sleep(STALE_JOB_RETRY_S)
            self.fetch()
        info = self.info()
        if info.get("state") in FINAL_STATES:
            return self.status_from_query(SlurmQuery(), info)
        return status  # after e.g. scancel the record stays stale: Slurm's answer holds

    def status(self) -> JobState:
        if self._polled is not None:
            return self._polled.state
        info = self.info()
        if info.get("state") in FINAL_STATES:
            return cast(JobState, info["state"])
        return self.poll().state

    def wait(
        self,
        on_line: Any = None,
        cancel: Any = None,
        timeout_s: float | None = None,
        poll_s: float | None = None,
    ) -> JobState:
        """Follow the job until it ends (or the cluster stops answering), passing its output on
        as it is mirrored. Slurm is asked every ``poll_s`` (the profile's ``poll_interval_s``)."""
        interval = float(self.profile.poll_interval_s) if poll_s is None else poll_s
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        stop = False
        while True:
            result = self.refresh()
            lines = [] if isinstance(self, WorkflowJob) else self.read_output()
            if result.final and not isinstance(self, WorkflowJob):
                lines += self.read_output() + self.flush_output()
            if on_line is not None:
                for line in lines:
                    on_line(line)
            if result.final or result.disconnected:
                return result.state
            if cancel is not None and cancel.is_set() and not stop:
                self.cancel()
                stop = True
            if deadline is not None and time.monotonic() > deadline:
                return result.state
            pause = interval
            if deadline is not None:
                pause = min(pause, max(0.0, deadline - time.monotonic()) + 0.01)
            if cancel is not None and not stop:
                cancel.wait(pause)
            else:
                time.sleep(pause)

    # ------------------------------------------------------------------ transfers
    def set_complete(self, complete: bool) -> None:
        """Record whether the local mirror has everything (``fetch``), or must fetch again."""
        updated = dataclasses.replace(self.submission, complete=complete)
        if updated != self.submission:
            write_remote(self.workdir, updated)
            self.submission = updated

    def sync(self, *, timeout_s: float = SYNC_TIMEOUT_S) -> None:
        """Pull ``job.json`` and the outputs of running steps (small ``*.out``/``*.err`` files
        and the
        programs' own logs only, appended and verified) into the local mirror."""
        remote = self.submission.remote_dir.rstrip("/")
        job_local = self.workdir / JOB_FILE
        self.connection.get(
            f"{remote}/{JOB_FILE}",
            job_local,
            extra=("--checksum",),
            timeout_s=timeout_s,
        )
        include = (
            "--append-verify",
            f"--max-size={SYNC_MAX_SIZE}",
            "--include=/*.out",
            "--include=/*.err",
            "--include=/CRASH",
            "--include=/steps/",
            "--include=/steps/*/",
            "--include=/steps/*/*.out",
            "--include=/steps/*/*.err",
            "--include=/steps/*/CRASH",
            *_live_log_filters(),
            "--exclude=*",
        )
        self.connection.get(
            f"{remote}/",
            f"{self.workdir}/",
            extra=include,
            timeout_s=timeout_s,
        )
        if self.submission.complete:
            info = self.info()
            if info.get("state") not in FINAL_STATES:
                self.set_complete(False)

    def fetch(
        self, *, timeout_s: float = FETCH_TIMEOUT_S, include_wavefunctions: bool = False
    ) -> None:
        """Pull the whole mirror, leaving wavefunctions and mixing files on the cluster
        (unless ``include_wavefunctions``), and mark the mirror complete."""
        remote = self.submission.remote_dir.rstrip("/")
        extra: tuple[str, ...] = ()
        if not include_wavefunctions:
            extra = tuple(f"--exclude={pattern}" for pattern in EXCLUDE_PATTERNS)
        self.connection.get(
            f"{remote}/",
            f"{self.workdir}/",
            extra=extra,
            timeout_s=timeout_s,
        )
        self.set_complete(True)

    # ------------------------------------------------------------------ cancel / delete
    def cancel(self, *, timeout_s: float = 30.0, poll_s: float = CANCEL_POLL_S) -> None:
        """Pending → ``scancel``; running → write the remote ``cancel`` file, then ``scancel``
        if Slurm still runs it after :data:`CANCEL_SCANCEL_DELAY_S`."""
        if self.info().get("state") in FINAL_STATES:
            return
        result = self.poll(timeout_s=timeout_s)
        self.apply_poll(result)
        if result.final:
            return
        if result.disconnected:
            raise RemoteError(f"Cannot cancel {self.workdir}: {result.error or result.message}")
        if result.state == "submitted":
            self._scancel(timeout_s)
            return
        remote = self.submission.remote_dir.rstrip("/")
        marker = f"{remote}/{CANCEL_FILE}"
        command = f"mkdir -p {shlex.quote(remote)} && : > {shlex.quote(marker)}"
        response = self.connection.run(command, timeout_s=timeout_s)
        if not response.ok:
            detail = (response.stderr or response.stdout).strip()
            raise RemoteError(
                f"Cannot write the cancel file on {self.profile.host} (exit "
                f"{response.returncode})" + (f": {detail}" if detail else ".")
            )
        deadline = time.monotonic() + CANCEL_SCANCEL_DELAY_S
        while True:
            time.sleep(min(poll_s, max(0.0, deadline - time.monotonic())))
            current = self.poll(timeout_s=timeout_s)
            self.apply_poll(current)
            if current.final:
                return
            if current.disconnected:
                raise RemoteError(
                    f"Cannot check {self.workdir} while cancelling: "
                    f"{current.error or current.message}"
                )
            if current.state != "running":
                break
            if time.monotonic() >= deadline:
                break
        # Still queued/running after the grace period: ask Slurm to end the allocation.
        if current.state in ("submitted", "running"):
            self._scancel(timeout_s)

    def _scancel(self, timeout_s: float = 30.0) -> None:
        command = scancel_command(self.submission.job_id, self.submission.cluster)
        response = self.connection.run(command, timeout_s=timeout_s)
        if not response.ok:
            detail = (response.stderr or response.stdout).strip()
            raise RemoteError(
                f"scancel failed on {self.profile.host} (exit {response.returncode})"
                + (f": {detail}" if detail else ".")
            )

    def delete_remote(self, *, confirmed: bool = False) -> str:
        """Delete the remote directory explicitly (never automatic); needs confirmation."""
        return delete_remote(self.submission, connection=self.connection, confirmed=confirmed)


class RemoteWorkflowJob(RemoteJob, WorkflowJob):
    """A remote workflow mirror: Slurm polling, sync/fetch/cancel as for a single run, plus
    :class:`~pwgui.core.run.workflow.WorkflowJob`'s per-step state and outcomes."""


def delete_remote(
    submission: RemoteSubmission | RemoteJob,
    *,
    connection: Connection | None = None,
    confirmed: bool = False,
    timeout_s: float = 60.0,
) -> str:
    """Remove a remote job directory explicitly. Without ``confirmed=True`` it refuses with a
    message naming the host and path (the caller shows it and asks the user)."""
    sub = submission.submission if isinstance(submission, RemoteJob) else submission
    target = sub.remote_dir.rstrip("/") or "/"
    prompt = f"Delete {target} on {sub.host}? This cannot be undone."
    if not confirmed:
        raise RemoteError(prompt)
    if not _safe_delete_target(target):
        raise RemoteError(
            f"Refusing to delete {sub.remote_dir!r} on {sub.host}: it is not an absolute, "
            "normalized job directory at least two levels deep."
        )
    conn = connection or Connection(_resolve_profile(sub), runtime_dir=None)
    quoted = shlex.quote(target)
    # Only a PWGui job directory (it has job.json or job.sh) is ever removed.
    command = (
        f"if [ -f {quoted}/{JOB_FILE} ] || [ -f {quoted}/{SCRIPT_NAME} ]; "
        f"then rm -rf -- {quoted}; "
        f"else echo 'not a PWGui job directory (no {JOB_FILE} or {SCRIPT_NAME})' >&2; exit 3; fi"
    )
    result = conn.run(command, timeout_s=timeout_s)
    if not result.ok:
        detail = (result.stderr or result.stdout).strip()
        raise RemoteError(
            f"Could not delete {target} on {sub.host} (exit {result.returncode})"
            + (f": {detail}" if detail else ".")
        )
    return target


def _safe_delete_target(path: str) -> bool:
    """An absolute, normalized path with at least two components and no glob or ``~``."""
    if not path.startswith("/") or any(c in path for c in "*?[~\n\0"):
        return False
    parts = path.split("/")[1:]
    return len(parts) >= 2 and all(p not in ("", ".", "..") for p in parts)


def ensure_remote_fetched(job: LocalJob) -> bool:
    """Fetch a final remote mirror once (if it is not complete yet). Returns whether it fetched.

    File I/O and network: call off the GUI thread (or from an explicit CLI action/background
    check). Raises :class:`RemoteError` if the transfer fails; the mirror stays incomplete."""
    if not isinstance(job, RemoteJob) or job.submission.complete:
        return False
    status: RemoteJobStatus | None = None
    if job.info().get("state") not in FINAL_STATES:
        # The local job.json is not final yet: ask Slurm (the mirror may be stale).
        status = job.poll()
        job.apply_poll(status)  # later GUI-thread status() calls use this, not ssh
        if not (status.final or status.slurm_terminal):
            return False
    if status is None:  # the mirrored job.json is final already
        status = job.status_from_query(SlurmQuery())
    job.apply_poll(job.fetch_final(status))
    return True


def attach_remote(
    workdir: str | Path,
    *,
    submission: RemoteSubmission | None = None,
    profile: ClusterProfile | None = None,
    connection: Connection | None = None,
    config: Config | None = None,
) -> RemoteJob:
    """The :class:`RemoteJob` or :class:`RemoteWorkflowJob` mirroring ``workdir``."""
    workdir = Path(workdir)
    sub = submission or read_remote(workdir)
    if sub is None:
        raise RemoteError(f"{workdir} has no remote.json: it is not a remote job mirror.")
    cls = RemoteWorkflowJob if sub.kind == "workflow" else RemoteJob
    return cls(
        workdir,
        sub,
        profile=profile,
        connection=connection,
        config=config,
    )


__all__ = [
    "ACTIVE_SLURM_STATES",
    "CANCEL_SCANCEL_DELAY_S",
    "EXCLUDE_PATTERNS",
    "FETCH_TIMEOUT_S",
    "PSEUDO_DIR",
    "QUERY_TIMEOUT_S",
    "REMOTE_FORMAT",
    "SCRIPT_NAME",
    "SUBMIT_TIMEOUT_S",
    "SYNC_MAX_SIZE",
    "SYNC_TIMEOUT_S",
    "RemoteJob",
    "RemoteJobStatus",
    "RemoteSubmission",
    "RemoteWorkflowJob",
    "attach_remote",
    "delete_remote",
    "ensure_remote_fetched",
    "is_remote",
    "read_remote",
    "submit_remote",
    "write_remote",
]
