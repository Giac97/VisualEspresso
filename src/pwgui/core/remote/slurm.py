# SPDX-License-Identifier: GPL-3.0-or-later
"""Slurm submission scripts, commands, parsers and state mapping (M4 WP3).

The batch script is generated once, deterministically, with every value quoted. Slurm commands
are plain argv lists so the desktop can send them over the shared ssh connection. State mapping
is pure: squeue/sacct say what Slurm thinks, and once Slurm ended the mirrored ``job.json`` decides
whether the run truly finished.
"""

from __future__ import annotations

import math
import re
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from pwgui.core.remote.profiles import ClusterProfile
from pwgui.core.remote.runtime import runtime_python_expr
from pwgui.core.remote.ssh import Connection
from pwgui.core.run.jobfile import FINAL_STATES, JobState
from pwgui.errors import RemoteError

if TYPE_CHECKING:
    from pwgui.core.run.local import RunSpec

#: Slurm asks the supervisor to stop this long before the walltime (decision D9)
KILL_SIGNAL_SECONDS = 120
#: Slurm's default output file (relative to the submission directory)
SLURM_OUTPUT = "slurm-%j.out"

#: long and short Slurm job-state spellings (squeue --format=%T/%t, sacct)
_LONG_STATES = frozenset(
    {
        "PENDING",
        "CONFIGURING",
        "RUNNING",
        "COMPLETING",
        "COMPLETED",
        "FAILED",
        "CANCELLED",
        "TIMEOUT",
        "NODE_FAIL",
        "OUT_OF_MEMORY",
        "BOOT_FAIL",
        "PREEMPTED",
        "SUSPENDED",
        "STOPPED",
        "REQUEUED",
        "REQUEUE_HOLD",
        "REQUEUE_FED",
        "RESIZING",
        "SIGNALING",
        "STAGE_OUT",
        "DEADLINE",
        "REVOKED",
        "SPECIAL_EXIT",
    }
)
_SHORT_STATES = {
    "PD": "PENDING",
    "CF": "CONFIGURING",
    "R": "RUNNING",
    "CG": "COMPLETING",
    "CD": "COMPLETED",
    "F": "FAILED",
    "CA": "CANCELLED",
    "TO": "TIMEOUT",
    "NF": "NODE_FAIL",
    "OOM": "OUT_OF_MEMORY",
    "BF": "BOOT_FAIL",
    "PR": "PREEMPTED",
    "S": "SUSPENDED",
    "ST": "STOPPED",
    "RQ": "REQUEUED",
    "RH": "REQUEUE_HOLD",
    "RF": "REQUEUE_FED",
    "RD": "RESIZING",
    "RS": "RESIZING",
    "SI": "SIGNALING",
    "SO": "STAGE_OUT",
    "DL": "DEADLINE",
    "RV": "REVOKED",
    "SE": "SPECIAL_EXIT",
}
_ACTIVE_RUNNING = frozenset(
    {"RUNNING", "COMPLETING", "SUSPENDED", "STOPPED", "SIGNALING", "STAGE_OUT", "RESIZING"}
)
_ACTIVE_QUEUED = frozenset(
    {"PENDING", "CONFIGURING", "REQUEUED", "REQUEUE_HOLD", "REQUEUE_FED", "SPECIAL_EXIT"}
)
#: Slurm states of a job that is still queued or running (STOPPED keeps its allocation, and
#: SPECIAL_EXIT is a requeued job on hold)
ACTIVE_SLURM_STATES: frozenset[str] = _ACTIVE_RUNNING | _ACTIVE_QUEUED


@dataclass(frozen=True)
class SlurmSubmission:
    """The job ID returned by ``sbatch --parsable`` (and cluster for federated Slurm)."""

    job_id: str
    cluster: str | None = None


@dataclass(frozen=True)
class SlurmStatus:
    """One Slurm job state (normalized long state, raw state text and reason)."""

    state: str
    reason: str | None = None
    job_id: str | None = None
    exit_code: str | None = None
    raw_state: str | None = None


@dataclass(frozen=True)
class MappedState:
    """A job state mapped from Slurm, with the human-readable reason for the panel."""

    state: JobState
    message: str = ""


# ---------------------------------------------------------------------- batch script
def format_slurm_time(seconds: float) -> str:
    """Slurm ``--time`` for a wall-clock duration in seconds (minutes and seconds rounded up)."""
    total = max(1, math.ceil(float(seconds)))
    days, rest = divmod(total, 86400)
    hours, rest = divmod(rest, 3600)
    minutes, secs = divmod(rest, 60)
    if days:
        return f"{days}-{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def parse_slurm_time(text: str) -> float:
    """Seconds in a Slurm ``--time`` value (``min``, ``min:sec``, ``h:m:s``, ``d-h``,
    ``d-h:m``, ``d-h:m:s``). Raises :class:`RemoteError` for anything else."""
    match = re.fullmatch(r"(?:(\d+)-)?(\d+)(?::(\d{1,2}))?(?::(\d{1,2}))?", text.strip())
    if match is None:
        raise RemoteError(f"{text!r} is not a Slurm time (e.g. 24:00:00 or 1-00:00:00).")
    days, first, second, third = match.groups()
    numbers = [int(x) for x in (first, second, third) if x is not None]
    if days is not None:  # d-h[:m[:s]]
        hours, minutes, seconds = [*numbers, 0, 0][:3]
        total = int(days) * 86400 + hours * 3600 + minutes * 60 + seconds
    elif len(numbers) == 1:  # minutes
        total = numbers[0] * 60
    elif len(numbers) == 2:  # minutes:seconds
        total = numbers[0] * 60 + numbers[1]
    else:  # hours:minutes:seconds
        total = numbers[0] * 3600 + numbers[1] * 60 + numbers[2]
    if total <= 0:
        raise RemoteError(f"The time limit {text!r} must be longer than zero.")
    return float(total)


def _directive(name: str, value: object) -> str:
    return f"#SBATCH --{name}={shlex.quote(str(value))}"


def batch_script(
    profile: ClusterProfile,
    spec: RunSpec,
    digest: str,
    workdir: str,
    *,
    name: str = "",
    nodes: int | None = None,
) -> str:
    """The Slurm batch script of one remote job.

    ``spec`` is a :class:`~pwgui.core.run.local.RunSpec`. ``timeout_s`` (when set) becomes
    ``--time``, else the profile's default time limit is used. Values are quoted; the profile's
    setup lines run first, then OMP_NUM_THREADS and the runtime Python supervisor in the
    foreground.
    """
    job_name = name.replace("\n", " ").strip() or "pwgui"
    job_name = job_name[:128]
    nprocs = int(spec.nprocs)
    omp = int(spec.omp_threads)
    timeout = spec.timeout_s
    time_limit = format_slurm_time(timeout) if timeout is not None else profile.time_limit
    if nodes is None and profile.ranks_per_node > 1:
        nodes = max(1, math.ceil(nprocs / profile.ranks_per_node))
    lines = [
        "#!/bin/bash",
        _directive("job-name", job_name),
    ]
    if profile.partition:
        lines.append(_directive("partition", profile.partition))
    if profile.account:
        lines.append(_directive("account", profile.account))
    if profile.qos:
        lines.append(_directive("qos", profile.qos))
    lines += [
        _directive("time", time_limit),
        _directive("ntasks", nprocs),
        _directive("cpus-per-task", omp),
    ]
    if nodes is not None:
        lines.append(_directive("nodes", nodes))
    lines += [
        _directive("signal", f"B:USR1@{KILL_SIGNAL_SECONDS}"),
        _directive("output", SLURM_OUTPUT),
    ]
    lines += list(profile.setup)
    lines.append(f"export OMP_NUM_THREADS={shlex.quote(str(omp))}")
    # since Slurm 22.05 srun no longer takes --cpus-per-task from the allocation
    lines.append(f"export SRUN_CPUS_PER_TASK={shlex.quote(str(omp))}")
    lines.append(f"cd {shlex.quote(workdir)}")
    lines.append(
        f"exec {runtime_python_expr(profile, digest)} -m pwgui.core.run.supervisor "
        f"{shlex.quote(workdir)}"
    )
    return "\n".join(lines) + "\n"


# Alias matching the prose name.
render_batch_script = batch_script


# ---------------------------------------------------------------------- Slurm commands
def sbatch_command(script: str = "job.sh") -> list[str]:
    return ["sbatch", "--parsable", script]


def _job_ids(job_ids: str | Sequence[str]) -> str:
    if isinstance(job_ids, str):
        return job_ids
    return ",".join(str(job_id) for job_id in job_ids)


def squeue_command(job_ids: str | Sequence[str], cluster: str | None = None) -> list[str]:
    argv = ["squeue", "--noheader", "--jobs", _job_ids(job_ids), "--format=%i|%T|%r"]
    if cluster:
        argv.append(f"--clusters={cluster}")
    return argv


def sacct_command(job_ids: str | Sequence[str], cluster: str | None = None) -> list[str]:
    argv = [
        "sacct",
        "--noheader",
        "--parsable2",
        "--jobs",
        _job_ids(job_ids),
        "--format=JobID,State,ExitCode,Reason",
    ]
    if cluster:
        argv.append(f"--clusters={cluster}")
    return argv


def scancel_command(job_ids: str | Sequence[str], cluster: str | None = None) -> list[str]:
    argv = ["scancel"]
    if cluster:
        argv.append(f"--clusters={cluster}")
    if isinstance(job_ids, str):
        argv.append(job_ids)
    else:
        argv.extend(str(job_id) for job_id in job_ids)
    return argv


def parse_sbatch(text: str) -> SlurmSubmission:
    """Parse ``sbatch --parsable`` output: ``JOBID`` or ``JOBID;CLUSTER`` (federated Slurm)."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        raise RemoteError("sbatch did not return a job ID (empty output).")
    line = lines[-1]
    job_id, _, cluster = line.partition(";")
    job_id = job_id.strip()
    cluster_name = cluster.strip() or None
    if (
        not job_id
        or any(ch.isspace() for ch in job_id)
        or (cluster_name is not None and any(ch.isspace() for ch in cluster_name))
    ):
        raise RemoteError(f"sbatch returned an unreadable job ID: {text.strip()!r}")
    return SlurmSubmission(job_id, cluster_name)


def parse_sbatch_output(text: str) -> SlurmSubmission:
    return parse_sbatch(text)


# ---------------------------------------------------------------------- parsers
def normalize_slurm_state(raw: str | None) -> str:
    """Long upper-case Slurm state from ``%T``, ``%t`` short codes or sacct's state text."""
    text = (raw or "").strip().upper()
    if not text:
        return ""
    token = text.split()[0].rstrip("+.,;:")
    if token in _SHORT_STATES:
        return _SHORT_STATES[token]
    return token


def _clean_reason(raw: str | None) -> str | None:
    if raw is None:
        return None
    reason = raw.strip()
    if not reason or reason.lower() in {"none", "(null)", "null", "-"}:
        return None
    if reason.startswith("(") and reason.endswith(")"):
        reason = reason[1:-1].strip()
    return reason or None


def _match_job_id(found: str, wanted: str | None) -> bool:
    if not wanted:
        return True
    found = found.strip()
    if found == wanted:
        return True
    # array tasks or allocation sub-steps: compare the base id
    base = found.split("_", 1)[0].split(".", 1)[0]
    return base == wanted.split("_", 1)[0].split(".", 1)[0]


def _squeue_pipe_status(fields: list[str]) -> SlurmStatus | None:
    if len(fields) < 2:
        return None
    found_id = fields[0].strip()
    pipe_state = fields[1].strip()
    if not found_id or not pipe_state:
        return None
    reason = _clean_reason(fields[2] if len(fields) > 2 else None)
    return SlurmStatus(
        state=normalize_slurm_state(pipe_state),
        reason=reason,
        job_id=found_id,
        raw_state=pipe_state,
    )


def _squeue_line_status(line: str) -> SlurmStatus | None:
    stripped = line.strip()
    if not stripped or stripped.upper().startswith("JOBID"):
        return None
    if "|" in stripped:
        return _squeue_pipe_status([part.strip() for part in stripped.split("|")])
    tokens = stripped.split()
    if not tokens:
        return None
    state_index: int | None = None
    state_raw: str | None = None
    for i, token in enumerate(tokens[1:], 1):
        upper = token.upper().rstrip("+")
        if upper in _LONG_STATES or upper in _SHORT_STATES:
            state_index, state_raw = i, token
            break
    if state_index is None or state_raw is None:
        return None
    reason = None
    match = re.search(r"\(([^()]*)\)\s*$", stripped)
    if match:
        reason = _clean_reason(match.group(1))
    elif state_index + 1 < len(tokens):
        rest = tokens[state_index + 1 :]
        if len(rest) == 1:
            reason = _clean_reason(rest[0])
    return SlurmStatus(
        state=normalize_slurm_state(state_raw),
        reason=reason,
        job_id=tokens[0],
        raw_state=state_raw,
    )


def _iter_squeue_statuses(text: str) -> list[SlurmStatus]:
    out: list[SlurmStatus] = []
    for raw_line in text.splitlines():
        status = _squeue_line_status(raw_line)
        if status is not None:
            out.append(status)
    return out


def parse_squeue_all(text: str) -> dict[str, SlurmStatus]:
    """Every job in one ``squeue`` output, by job ID."""
    out: dict[str, SlurmStatus] = {}
    for status in _iter_squeue_statuses(text):
        if status.job_id:
            out[status.job_id] = status
    return out


def parse_squeue(text: str, job_id: str | None = None) -> SlurmStatus | None:
    """Parse ``squeue`` output (our ``%i|%T|%r`` format, or the usual whitespace table)."""
    for status in _iter_squeue_statuses(text):
        if _match_job_id(status.job_id or "", job_id):
            return status
    return None


def _split_sacct_line(line: str, max_fields: int | None = None) -> list[str]:
    if "|" in line:
        return [part.strip() for part in line.split("|")]
    if max_fields is not None and max_fields > 1:
        return line.split(None, max_fields - 1)
    return line.split()


def _sacct_rows(text: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    columns: list[str] | None = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or set(line) <= {"-", "=", " "}:
            continue
        fields = _split_sacct_line(raw_line.rstrip(), len(columns) if columns is not None else None)
        lower = [f.lower() for f in fields]
        if "jobid" in lower or "jobidraw" in lower:
            columns = ["jobid" if c in ("jobid", "jobidraw") else c for c in lower]
            continue
        if columns is not None and len(fields) < len(columns):
            fields += [""] * (len(columns) - len(fields))
        if columns is None:
            # our --format=JobID,State,ExitCode,Reason (pipe) or a whitespace sacct table
            columns = ["jobid", "state", "exitcode", "reason"]
            fields = [*fields, "", "", "", ""][:4]
        row = {
            name: (fields[i].strip() if i < len(fields) else "") for i, name in enumerate(columns)
        }
        rows.append(row)
    return rows


def _sacct_status(row: dict[str, str]) -> SlurmStatus:
    raw_state = row.get("state", "").strip()
    state = normalize_slurm_state(raw_state)
    reason = _clean_reason(row.get("reason"))
    if state == "CANCELLED" and not reason:
        # sacct sometimes leaves Reason=None and puts "CANCELLED by 123" in State
        parts = raw_state.split()
        if len(parts) > 2 and parts[1].lower() == "by":
            reason = "cancelled by " + " ".join(parts[2:])
        else:
            reason = None
    return SlurmStatus(
        state=state,
        reason=reason,
        job_id=row.get("jobid") or None,
        exit_code=row.get("exitcode") or None,
        raw_state=raw_state,
    )


def parse_sacct_all(text: str) -> dict[str, SlurmStatus]:
    """Every job in one ``sacct`` output, keyed by its base job ID.

    An allocation row (no ``.batch``/``.extern`` suffix) is preferred over the step rows.
    """
    groups: dict[str, list[dict[str, str]]] = {}
    order: list[str] = []
    for row in _sacct_rows(text):
        jobid = row.get("jobid", "").strip()
        if not jobid:
            continue
        base = jobid.split(".", 1)[0]
        if base not in groups:
            groups[base] = []
            order.append(base)
        groups[base].append(row)
    out: dict[str, SlurmStatus] = {}
    for base in order:
        candidates = groups[base]
        allocation = [r for r in candidates if "." not in r.get("jobid", "")]
        non_extern = [r for r in candidates if not r.get("jobid", "").endswith(".extern")]
        chosen = allocation[0] if allocation else (non_extern[0] if non_extern else candidates[0])
        out[base] = _sacct_status(chosen)
    return out


def parse_sacct(text: str, job_id: str | None = None) -> SlurmStatus | None:
    """Parse ``sacct --parsable2`` output (allocation row preferred over ``.batch``/``.extern``).

    Header rows, whitespace rows and trailing empty fields are tolerated; a job's state is the
    long Slurm state (``CANCELLED`` for ``CANCELLED by 123``), with its raw text and reason.
    """
    statuses = parse_sacct_all(text)
    if job_id is None:
        return next(iter(statuses.values()), None)
    found = lookup_status(statuses, job_id)
    return found


def lookup_status(statuses: Mapping[str, SlurmStatus], job_id: str) -> SlurmStatus | None:
    """The status of ``job_id`` (exact, or its base ID for arrays/steps)."""
    direct = statuses.get(job_id)
    if direct is not None:
        return direct
    for key, status in statuses.items():
        if _match_job_id(key, job_id) or _match_job_id(status.job_id or "", job_id):
            return status
    return None


# ---------------------------------------------------------------------- state mapping
def _job_state(job: Mapping[str, Any] | None) -> str | None:
    if not isinstance(job, Mapping):
        return None
    value = job.get("state")
    return str(value) if value is not None else None


def map_slurm_state(
    status: SlurmStatus | str,
    job: Mapping[str, Any] | None = None,
    *,
    reason: str | None = None,
) -> MappedState:
    """Map a Slurm state (and the mirrored job record, when present) to a job state.

    PENDING/CONFIGURING are ``submitted`` with ``queued: <reason>``; RUNNING/COMPLETING are
    ``running``; a final state already recorded in ``job.json`` always decides. When Slurm ended
    without a final ``job.json`` the job is ``failed``/``cancelled`` with Slurm's state/reason.
    """
    if isinstance(status, str):
        slurm = SlurmStatus(state=normalize_slurm_state(status), raw_state=status, reason=reason)
    else:
        slurm = status
        if reason is not None and slurm.reason is None:
            slurm = SlurmStatus(
                slurm.state,
                reason,
                slurm.job_id,
                slurm.exit_code,
                slurm.raw_state,
            )

    recorded = _job_state(job)
    if recorded in FINAL_STATES:
        message = ""
        if recorded == "failed" and isinstance(job, Mapping):
            error = job.get("error")
            if error:
                message = str(error)
        return MappedState(cast(JobState, recorded), message)

    base = normalize_slurm_state(slurm.state) or normalize_slurm_state(slurm.raw_state)
    raw = (slurm.raw_state or slurm.state or base).strip()
    clean_reason = _clean_reason(slurm.reason)

    if base in _ACTIVE_QUEUED:
        message = f"queued: {clean_reason}" if clean_reason else "queued"
        return MappedState("submitted", message)
    if base in _ACTIVE_RUNNING:
        return MappedState("running", "")
    if base in ("CANCELLED", "TIMEOUT", "DEADLINE"):
        state: JobState = "cancelled" if base == "CANCELLED" else "timeout"
        detail = raw if raw.upper() != base else base
        message = f"{state}: {detail}"
        if clean_reason and clean_reason.lower() not in message.lower():
            message += f" ({clean_reason})"
        return MappedState(state, message)
    if base == "COMPLETED":
        message = "failed: Slurm ended COMPLETED without a final job.json"
        if clean_reason:
            message += f" ({clean_reason})"
        return MappedState("failed", message)
    # FAILED, NODE_FAIL, OUT_OF_MEMORY, BOOT_FAIL, PREEMPTED, REVOKED, unknown terminal states
    if base in _LONG_STATES:
        message = f"failed: {raw or base}"
        if clean_reason and clean_reason.lower() not in message.lower():
            message += f" ({clean_reason})"
        return MappedState("failed", message)
    message = f"failed: unknown Slurm state {raw or base!r}"
    if clean_reason:
        message += f" ({clean_reason})"
    return MappedState("failed", message)


# Alias matching the prose name.
map_state = map_slurm_state


def slurm_status_lines(text: str, job_id: str | None = None) -> SlurmStatus | None:
    """Parse whichever of squeue/sacct output ``text`` is (for callers that combine them).

    Our squeue format has three pipe-separated columns (job, state, reason); our sacct format
    has four (job, state, exit code, reason). Headers or whitespace tables fall through to
    :func:`parse_sacct`, which also understands whitespace ``squeue``-like rows.
    """
    if "|" in text:
        first = next((line.strip() for line in text.splitlines() if line.strip()), "")
        if first and "|" in first:
            fields = first.split("|")
            if len(fields) == 3:
                status = parse_squeue(text, job_id)
                if status is not None:
                    return status
    return parse_sacct(text, job_id)


# ---------------------------------------------------------------------- cluster query
#: squeue exits 1 with this when every job asked for has left its memory (MinJobAge)
_INVALID_JOB_ID = "invalid job id"


@dataclass(frozen=True)
class SlurmQuery:
    """The Slurm states of a cluster's jobs, from one squeue and (if needed) one sacct call."""

    statuses: Mapping[str, SlurmStatus] = field(default_factory=dict)
    squeue_ok: bool = True
    sacct_ok: bool = True
    error: str | None = None


def query_slurm(
    connection: Connection,
    job_ids: Sequence[str],
    cluster: str | None = None,
    *,
    timeout_s: float = 30.0,
) -> SlurmQuery:
    """Query the Slurm states of ``job_ids`` with one call per cluster.

    ``squeue`` covers every active job in one call. Only IDs squeue did not report are looked
    up in one ``sacct`` call. When accounting is unavailable (or squeue fails), the other
    source still answers; if both fail the query carries ``error`` (typically disconnected).
    """
    ids = list(dict.fromkeys(str(job_id) for job_id in job_ids if str(job_id)))
    if not ids:
        return SlurmQuery()
    statuses: dict[str, SlurmStatus] = {}
    squeue_failure: str | None = None
    squeue_ok = False

    def detail(result: Any) -> str:
        text = (result.stderr or result.stdout or "").strip()
        return text or f"exit {result.returncode}"

    try:
        squeue = connection.run(squeue_command(ids, cluster), timeout_s=timeout_s)
    except RemoteError as exc:
        squeue = None
        squeue_failure = str(exc)
    if squeue is not None:
        if squeue.ok:
            squeue_ok = True
            for job_id, status in parse_squeue_all(squeue.stdout).items():
                statuses[job_id] = status
        elif _INVALID_JOB_ID in f"{squeue.stderr}{squeue.stdout}".lower():
            squeue_ok = True  # an answer: Slurm has forgotten the job, so it ended
        else:
            squeue_failure = detail(squeue)

    missing = [job_id for job_id in ids if lookup_status(statuses, job_id) is None]
    sacct_ok = False
    sacct_failure: str | None = None
    if missing:
        try:
            sacct = connection.run(sacct_command(missing, cluster), timeout_s=timeout_s)
        except RemoteError as exc:
            sacct = None
            sacct_failure = str(exc)
        if sacct is not None:
            if sacct.ok:
                sacct_ok = True
                parsed = parse_sacct_all(sacct.stdout)
                for job_id in missing:
                    found = lookup_status(parsed, job_id)
                    if found is not None:
                        statuses[job_id] = found
            else:
                sacct_failure = detail(sacct)

    if not squeue_ok and not sacct_ok:
        return SlurmQuery(
            {},
            squeue_ok,
            sacct_ok,
            error=sacct_failure or squeue_failure or "Slurm query failed",
        )
    return SlurmQuery(statuses, squeue_ok, sacct_ok)


__all__ = [
    "KILL_SIGNAL_SECONDS",
    "SLURM_OUTPUT",
    "MappedState",
    "SlurmQuery",
    "SlurmStatus",
    "SlurmSubmission",
    "batch_script",
    "format_slurm_time",
    "lookup_status",
    "map_slurm_state",
    "map_state",
    "normalize_slurm_state",
    "parse_sacct",
    "parse_sacct_all",
    "parse_sbatch",
    "parse_sbatch_output",
    "parse_squeue",
    "parse_squeue_all",
    "query_slurm",
    "render_batch_script",
    "sacct_command",
    "sbatch_command",
    "scancel_command",
    "slurm_status_lines",
    "squeue_command",
]
