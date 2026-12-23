# SPDX-License-Identifier: GPL-3.0-or-later
"""Slurm batch scripts, commands, parsers and state mapping (M4 WP3)."""

from __future__ import annotations

from pathlib import Path

import pytest

from pwgui.core.remote.profiles import ClusterProfile
from pwgui.core.remote.slurm import (
    KILL_SIGNAL_SECONDS,
    SLURM_OUTPUT,
    MappedState,
    SlurmStatus,
    SlurmSubmission,
    batch_script,
    format_slurm_time,
    map_slurm_state,
    normalize_slurm_state,
    parse_sacct,
    parse_sbatch,
    parse_slurm_time,
    parse_squeue,
    sacct_command,
    sbatch_command,
    scancel_command,
    slurm_status_lines,
    squeue_command,
)
from pwgui.core.run.local import RunSpec
from pwgui.errors import RemoteError

GOLDEN = Path(__file__).parents[2] / "data" / "golden" / "remote" / "job.sh"
DIGEST = "0123456789abcdef" * 4


def test_batch_script_is_deterministic_and_matches_golden() -> None:
    profile = ClusterProfile(
        name="lab",
        host="cluster.example",
        setup=("module load quantum-espresso/7.5", "module load python/3.11"),
        partition="work",
        account="project123",
        qos="normal",
        time_limit="24:00:00",
        ranks_per_node=2,
    )
    spec = RunSpec(nprocs=4, npool=2, omp_threads=2, timeout_s=3600)
    workdir = "/scratch/pwgui/jobs/si-bands"
    script = batch_script(profile, spec, DIGEST, workdir, name="Si bands")
    assert script == GOLDEN.read_text()
    assert script == batch_script(profile, spec, DIGEST, workdir, name="Si bands")
    assert f"#SBATCH --signal=B:USR1@{KILL_SIGNAL_SECONDS}" in script
    assert f"#SBATCH --output={SLURM_OUTPUT}" in script


def test_batch_script_omits_unset_directives_and_handles_quoting() -> None:
    profile = ClusterProfile(
        name="lab",
        host="h",
        setup=("module load qe",),
        launcher="mpirun",
        launcher_flag="-np",
        time_limit="1-00:00:00",
        ranks_per_node=1,
    )
    spec = RunSpec(nprocs=2, omp_threads=1)
    script = batch_script(
        profile,
        spec,
        DIGEST,
        "/scratch/a b/pwgui",
        name="line one\nline two",
    )
    lines = script.splitlines()
    assert lines[1] == "#SBATCH --job-name='line one line two'"
    assert not any(line.startswith("#SBATCH --partition") for line in lines)
    assert not any(line.startswith("#SBATCH --account") for line in lines)
    assert not any(line.startswith("#SBATCH --qos") for line in lines)
    assert not any(line.startswith("#SBATCH --nodes") for line in lines)
    assert "#SBATCH --time=1-00:00:00" in lines
    assert "#SBATCH --ntasks=2" in lines
    assert "#SBATCH --cpus-per-task=1" in lines
    assert "export OMP_NUM_THREADS=1" in lines
    assert "export SRUN_CPUS_PER_TASK=1" in lines  # srun ignores --cpus-per-task since 22.05
    assert "cd '/scratch/a b/pwgui'" in lines
    assert "-m pwgui.core.run.supervisor '/scratch/a b/pwgui'" in script


def test_batch_script_uses_profile_time_default_and_explicit_nodes() -> None:
    profile = ClusterProfile(
        name="lab",
        host="h",
        partition="gpu big",
        time_limit="02:30:00",
        ranks_per_node=4,
    )
    script = batch_script(profile, RunSpec(), DIGEST, "/w", name="job", nodes=3)
    assert "#SBATCH --partition='gpu big'" in script
    assert "#SBATCH --time=02:30:00" in script
    assert "#SBATCH --nodes=3" in script
    assert "#SBATCH --ntasks=1" in script
    assert "#SBATCH --cpus-per-task=1" in script


def test_batch_script_ranks_per_node_rounds_nodes_up() -> None:
    profile = ClusterProfile(name="lab", host="h", ranks_per_node=4)
    script = batch_script(profile, RunSpec(nprocs=9), DIGEST, "/w")
    assert "#SBATCH --nodes=3" in script
    assert "#SBATCH --ntasks=9" in script


@pytest.mark.parametrize(
    ("text", "seconds"),
    [
        ("30", 1800),
        ("5:30", 330),
        ("24:00:00", 86400),
        ("1-00:00:00", 86400),
        ("2-12", 2 * 86400 + 12 * 3600),
        ("1-02:30", 86400 + 2 * 3600 + 30 * 60),
    ],
)
def test_parse_slurm_time(text: str, seconds: float) -> None:
    assert parse_slurm_time(text) == seconds


@pytest.mark.parametrize("text", ["", "soon", "1:2:3:4", "0", "00:00:00", "-5", "1-"])
def test_parse_slurm_time_rejects(text: str) -> None:
    with pytest.raises(RemoteError):
        parse_slurm_time(text)


def test_parse_inverts_format() -> None:
    for seconds in (60, 3661, 86400, 200000):
        assert parse_slurm_time(format_slurm_time(seconds)) == seconds


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (0.01, "00:00:01"),
        (1, "00:00:01"),
        (59.1, "00:01:00"),
        (3600, "01:00:00"),
        (86400, "1-00:00:00"),
        (90061, "1-01:01:01"),
    ],
)
def test_format_slurm_time(seconds: float, expected: str) -> None:
    assert format_slurm_time(seconds) == expected


def test_slurm_commands() -> None:
    assert sbatch_command() == ["sbatch", "--parsable", "job.sh"]
    assert sbatch_command("run.sh") == ["sbatch", "--parsable", "run.sh"]
    assert squeue_command("123") == [
        "squeue",
        "--noheader",
        "--jobs",
        "123",
        "--format=%i|%T|%r",
    ]
    assert squeue_command("123", "alpha") == [
        "squeue",
        "--noheader",
        "--jobs",
        "123",
        "--format=%i|%T|%r",
        "--clusters=alpha",
    ]
    assert sacct_command("123", "alpha") == [
        "sacct",
        "--noheader",
        "--parsable2",
        "--jobs",
        "123",
        "--format=JobID,State,ExitCode,Reason",
        "--clusters=alpha",
    ]
    assert scancel_command("123") == ["scancel", "123"]
    assert scancel_command("123", "alpha") == ["scancel", "--clusters=alpha", "123"]


def test_parse_sbatch_simple_and_federated() -> None:
    assert parse_sbatch("12345\n") == SlurmSubmission("12345", None)
    assert parse_sbatch("Submitted warnings?\n12345;alpha\n") == SlurmSubmission("12345", "alpha")
    with pytest.raises(RemoteError, match="empty"):
        parse_sbatch(" \n")
    with pytest.raises(RemoteError, match="unreadable"):
        parse_sbatch("Submitted batch job 12345\n")
    with pytest.raises(RemoteError, match="unreadable"):
        parse_sbatch("12345;alpha beta\n")


def test_parse_squeue_generic_short_and_long_formats() -> None:
    status = parse_squeue("12345|PENDING|Resources\n")
    assert status == SlurmStatus("PENDING", "Resources", "12345", None, "PENDING")
    assert status is not None

    status = parse_squeue("12345|PD|Priority\n", "12345")
    assert status is not None
    assert status.state == "PENDING"
    assert status.reason == "Priority"

    running = parse_squeue("12345|RUNNING|None\n")
    assert running is not None
    assert (running.state, running.reason) == ("RUNNING", None)
    assert parse_squeue("99999|RUNNING|None\n", "12345") is None

    table = (
        "JOBID PARTITION NAME USER ST TIME NODES NODELIST(REASON)\n"
        "12345 work pw me PD 0:00 1 (Resources)\n"
    )
    parsed = parse_squeue(table, "12345")
    assert parsed == SlurmStatus("PENDING", "Resources", "12345", None, "PD")

    long_table = "12345 work pw me PENDING 0:00 1 (QOSMaxJobsPerUserLimit)\n"
    parsed = parse_squeue(long_table, "12345")
    assert parsed is not None
    assert (parsed.state, parsed.reason) == ("PENDING", "QOSMaxJobsPerUserLimit")


def test_parse_sacct_picks_allocation_and_reads_terminal_states() -> None:
    text = (
        "JobID|State|ExitCode|Reason\n"
        "12345|CANCELLED by 123|0:0|None\n"
        "12345.batch|CANCELLED|0:15|None\n"
        "12345.extern|COMPLETED|0:0|None\n"
    )
    status = parse_sacct(text, "12345")
    assert status is not None
    assert status.state == "CANCELLED"
    assert status.raw_state == "CANCELLED by 123"
    assert status.reason == "cancelled by 123"
    assert status.exit_code == "0:0"
    assert status.job_id == "12345"

    failed = parse_sacct(
        "JobID State ExitCode Reason\n"
        "12345 FAILED 1:0 OutOfMemory\n"
        "12345.batch FAILED 1:0 OutOfMemory\n",
        "12345",
    )
    assert failed is not None
    assert (failed.state, failed.reason, failed.exit_code) == (
        "FAILED",
        "OutOfMemory",
        "1:0",
    )

    timeout = parse_sacct(
        "JobID|State|ExitCode|Reason\n"
        "12345|TIMEOUT|0:15|DUE TO TIME LIMIT\n"
        "12345.batch|TIMEOUT|0:15|DUE TO TIME LIMIT\n",
        "12345",
    )
    assert timeout is not None
    assert (timeout.state, timeout.reason) == ("TIMEOUT", "DUE TO TIME LIMIT")
    spaced = parse_sacct(
        "JobID State ExitCode Reason\n12345 OUT_OF_MEMORY 0:125 Out of memory\n",
        "12345",
    )
    assert spaced is not None
    assert (spaced.state, spaced.reason) == ("OUT_OF_MEMORY", "Out of memory")
    assert parse_sacct(text, "99999") is None


def test_slurm_status_lines_distinguishes_formats() -> None:
    squeue = parse_squeue("12345|PENDING|Resources\n")
    assert slurm_status_lines("12345|PENDING|Resources\n", "12345") == squeue
    with_header = slurm_status_lines("JOBID|STATE|REASON\n12345|PENDING|Resources\n", "12345")
    assert with_header == squeue
    sacct = parse_sacct("12345|CANCELLED by 123|0:0|None\n", "12345")
    assert slurm_status_lines("12345|CANCELLED by 123|0:0|None\n", "12345") == sacct
    header = "JobID|State|ExitCode|Reason\n12345|COMPLETED|0:0|None\n"
    parsed = slurm_status_lines(header, "12345")
    assert parsed is not None
    assert (parsed.state, parsed.exit_code) == ("COMPLETED", "0:0")


def test_normalize_slurm_state() -> None:
    assert normalize_slurm_state("pd") == "PENDING"
    assert normalize_slurm_state("CANCELLED+") == "CANCELLED"
    assert normalize_slurm_state("cancelled by 123") == "CANCELLED"
    assert normalize_slurm_state(None) == ""


def test_map_active_states() -> None:
    pending = map_slurm_state(SlurmStatus("PENDING", "Resources"))
    assert pending == MappedState("submitted", "queued: Resources")
    configuring = map_slurm_state("CONFIGURING")
    assert configuring == MappedState("submitted", "queued")
    requeued = map_slurm_state(parse_squeue("12345|REQUEUED|None\n"))
    assert requeued == MappedState("submitted", "queued")
    assert map_slurm_state("RUNNING") == MappedState("running")
    assert map_slurm_state("COMPLETING") == MappedState("running")
    assert map_slurm_state("SUSPENDED") == MappedState("running")
    assert map_slurm_state("STOPPED") == MappedState("running")  # it keeps its allocation
    assert map_slurm_state("SPECIAL_EXIT") == MappedState("submitted", "queued")  # requeued, held


def test_map_terminal_states_without_job_file() -> None:
    cancelled = map_slurm_state(
        SlurmStatus("CANCELLED", "cancelled by 123", raw_state="CANCELLED by 123")
    )
    assert cancelled.state == "cancelled"
    assert cancelled.message.startswith("cancelled:")
    timeout = map_slurm_state(SlurmStatus("TIMEOUT", "DUE TO TIME LIMIT"))
    assert timeout.state == "timeout"
    assert "DUE TO TIME LIMIT" in timeout.message
    for raw in ("FAILED", "NODE_FAIL", "OUT_OF_MEMORY", "BOOT_FAIL", "PREEMPTED", "REVOKED"):
        mapped = map_slurm_state(SlurmStatus(raw, "site reason"))
        assert mapped.state == "failed"
        assert raw in mapped.message
        assert "site reason" in mapped.message
    completed = map_slurm_state("COMPLETED")
    assert completed.state == "failed"
    assert "without a final job.json" in completed.message
    unknown = map_slurm_state("WHAT")
    assert unknown.state == "failed"
    assert "unknown Slurm state" in unknown.message


def test_final_job_record_always_decides() -> None:
    done = map_slurm_state("FAILED", {"state": "done"})
    assert done == MappedState("done")
    failed = map_slurm_state("COMPLETED", {"state": "failed", "error": "pw.x failed"})
    assert failed == MappedState("failed", "pw.x failed")
    cancelled = map_slurm_state("TIMEOUT", {"state": "cancelled"})
    assert cancelled == MappedState("cancelled")
    # A non-final record does not hide an ended Slurm job.
    still_running = map_slurm_state("COMPLETED", {"state": "running"})
    assert still_running.state == "failed"
    # An active Slurm state does not hide a final job record either.
    done_while_polling = map_slurm_state("PENDING", {"state": "done"})
    assert done_while_polling == MappedState("done")
