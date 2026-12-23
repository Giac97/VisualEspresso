# SPDX-License-Identifier: GPL-3.0-or-later
"""Running a changed workflow in the directory of the one that stopped (M6 WP11).

:func:`~pwgui.core.workflow.revise.plan_retry` says which finished steps stay. The others run
again: those that start anew first move their inputs and outputs to ``steps/<name>/earlier/<n>/``
and lose their other files. ``workflow.<n>.json`` keeps the earlier workflow and the job record
lists every retry under ``retries``."""

from __future__ import annotations

import dataclasses
import json
import os
import posixpath
import shlex
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pwgui.config import Config
from pwgui.core.qe.pw_input import DEFAULT_OUTDIR
from pwgui.core.qe.pw_out import Diagnosis
from pwgui.core.qe.pw_rules import run_targets
from pwgui.core.run.jobfile import (
    CANCEL_FILE,
    FINAL_STATES,
    host_name,
    now,
    process_alive,
    write_job,
)
from pwgui.core.run.local import (
    RunSpec,
    build_command,
    run_environment,
    spec_from_dict,
    spec_to_dict,
    start_supervisor,
    xml_path_for,
)
from pwgui.core.run.workflow import (
    EARLIER_DIR,
    STEPS_DIR,
    WORKFLOW_FILE,
    WorkflowJob,
    attach_workflow,
    check_workflow,
    reset_record,
    reset_step,
    step_spec,
)
from pwgui.core.workflow.model import Workflow
from pwgui.core.workflow.render import render_all
from pwgui.core.workflow.revise import RetryPlan, plan_retry
from pwgui.errors import RunError, ValidationError

if TYPE_CHECKING:
    from pwgui.core.remote.profiles import ClusterProfile

#: larger files of a step that starts anew are scratch or data, not its input or output
KEPT_FILE_KIB = 5120


def failures(job: WorkflowJob) -> list[tuple[str, Diagnosis]]:
    """Why ``job``'s steps failed, as (step, diagnosis). Reads outputs: off the GUI thread."""
    done = {n for n, state in job.step_states().items() if state == "done"}
    _, check = check_workflow(job.workdir, known=done)
    outcomes = check.outcomes if check is not None else {}
    return [(step, d) for step, outcome in outcomes.items() for d in outcome.diagnoses]


def retry_plan(
    job: WorkflowJob,
    workflow: Workflow,
    spec: RunSpec | None = None,
    current: Workflow | None = None,
) -> RetryPlan:
    """What running ``workflow`` in ``job``'s place would keep and run again (``current``: the
    job's workflow, if it is loaded already). Changes nothing."""
    info = job.info()
    old = spec_from_dict(info)
    started = {n for n, e in info.get("steps", {}).items() if e.get("started") is not None}
    return plan_retry(
        current or job.workflow(), workflow, job.step_states(), started, (old, spec or old)
    )


@dataclasses.dataclass(frozen=True)
class PreparedRetry:
    """A retry worked out but not started."""

    plan: RetryPlan
    workflow: Workflow
    record: dict[str, Any]  # the new job record
    renames: list[tuple[str, str]]  # outputs of steps that go on
    attempt: int
    scratch: str | None  # ph.x's scratch directory to delete (relative to the job directory)


def prepare_retry(job: WorkflowJob, workflow: Workflow, spec: RunSpec) -> PreparedRetry:
    """The new job record and what has to be moved or deleted first. Changes nothing itself.

    Raises RunError when the workflow still runs or nothing would run, ValidationError for inputs
    with errors and WorkflowError for a change that needs a new calculation."""
    state = job.status()
    if state not in FINAL_STATES:
        raise RunError(f"The workflow in {job.workdir} is still {state}: stop it first.")
    old = job.workflow()
    workflow = dataclasses.replace(workflow, name=old.name)
    plan = retry_plan(job, workflow, spec, old)
    if not plan.again:
        raise RunError("Nothing to run: every step has finished with these settings.")
    rendered = render_all(workflow)
    errors = [(s, i) for s, r in rendered.items() for i in r.issues if i.level == "error"]
    if errors:
        summary = "; ".join(f"{step}: {i.message}" for step, i in errors[:3])
        raise ValidationError(f"The workflow has errors: {summary}", [i for _, i in errors])
    record = json.loads(json.dumps(job.info()))
    earlier: dict[str, dict[str, Any]] = record.get("steps", {})
    attempt = int(record.get("resumes", 0)) + 1
    entries: dict[str, dict[str, Any]] = {}
    renames: list[tuple[str, str]] = []
    for step in workflow.steps:
        if step.name in plan.kept:
            entries[step.name] = earlier[step.name]
            continue
        entry: dict[str, Any] = {}
        if step.name in earlier and step.name not in plan.fresh:
            entry = earlier[step.name]
            renames += reset_step(job, step.name, entry, attempt)
        entry.update(state="pending", kind=step.kind, program=step.program, parent=step.parent)
        entry.pop("command", None)
        calc = rendered[step.name].calculation
        if calc is not None:
            entry["xml"] = str(xml_path_for(calc, Path(".")))
            entry["targets"] = run_targets(calc.params()).to_dict()
        entries[step.name] = entry
    reset_record(record, attempt)
    record.update(spec_to_dict(spec))
    record.update(steps=entries, order=[s.name for s in workflow.steps])
    record["retries"] = [
        *record.get("retries", []),
        {"attempt": attempt, "time": now(), **plan.record()},
    ]
    return PreparedRetry(plan, workflow, record, renames, attempt, _phonon_scratch(old, plan))


def _phonon_scratch(old: Workflow, plan: RetryPlan) -> str | None:
    """What a ph.x that starts anew would otherwise go on from, in the outdir of a kept SCF."""
    for name in plan.repeated:
        step = old.step(name)
        if step.kind != "ph" or step.parent not in plan.kept:
            continue
        outdir = posixpath.normpath(str(old.root.get("control", "outdir", DEFAULT_OUTDIR)))
        if posixpath.isabs(outdir) or outdir.startswith(".."):
            raise RunError(f"The scratch files of step {name} are outside its workflow: {outdir}.")
        return posixpath.join(STEPS_DIR, str(step.parent), outdir, "_ph0")
    return None


def archive_step(stepdir: Path, attempt: int) -> None:
    """Move a step's inputs and outputs to ``earlier/<attempt>/`` and delete its other files."""
    if not stepdir.is_dir():
        return
    target = stepdir / EARLIER_DIR / str(attempt)
    for path in list(stepdir.iterdir()):
        if path.name == EARLIER_DIR:
            continue
        if path.is_symlink():
            path.unlink()
        elif path.is_dir():
            shutil.rmtree(path)
        elif path.stat().st_size <= KEPT_FILE_KIB * 1024:
            target.mkdir(parents=True, exist_ok=True)
            os.replace(path, target / path.name)
        else:
            path.unlink()


def archive_commands(prepared: PreparedRetry) -> str:
    """:func:`tidy` as shell commands, run in the job directory of a cluster."""
    parts = [
        f"if [ -e {shlex.quote(old)} ]; then mv -f {shlex.quote(old)} {shlex.quote(new)}; fi"
        for old, new in prepared.renames
    ]
    keep = f"{EARLIER_DIR}/{prepared.attempt}"
    for name in prepared.plan.repeated:
        where = shlex.quote(f"{STEPS_DIR}/{name}")
        parts.append(
            f"if [ -d {where} ]; then (cd {where} && mkdir -p {keep} && "
            f"find . -maxdepth 1 -type f -size -{KEPT_FILE_KIB + 1}k -exec mv -f {{}} {keep}/ \\; "
            f"&& find . -mindepth 1 -maxdepth 1 ! -name {EARLIER_DIR} -exec rm -rf {{}} +) "
            "|| exit 1; fi"
        )
    if prepared.scratch is not None:
        parts.append(f"rm -rf {shlex.quote(prepared.scratch)}")
    number = prepared.attempt
    # an attempt that sbatch refused has put its own workflow there already
    parts.append(f"[ -e workflow.{number}.json ] || cp {WORKFLOW_FILE} workflow.{number}.json")
    return "; ".join(parts)


def tidy(workdir: Path, prepared: PreparedRetry) -> None:
    """Make room for the new attempt in ``workdir`` (the job directory or a cluster's mirror)."""
    for old, new in prepared.renames:
        if (workdir / old).exists():
            os.replace(workdir / old, workdir / new)
    for name in prepared.plan.repeated:
        archive_step(workdir / STEPS_DIR / name, prepared.attempt)
    if prepared.scratch is not None and (workdir / prepared.scratch).exists():
        shutil.rmtree(workdir / prepared.scratch)
    shutil.copy2(workdir / WORKFLOW_FILE, workdir / f"workflow.{prepared.attempt}.json")


def retry_workflow(
    workdir: Path,
    workflow: Workflow,
    cfg: Config,
    spec: RunSpec | None = None,
    *,
    profile: ClusterProfile | None = None,
    nodes: int | None = None,
) -> WorkflowJob:
    """Run ``workflow``, a changed version of the stopped one in ``workdir``, in its place:
    finished steps whose input stays the same are kept (:func:`retry_plan`), the others run. A
    cluster job is submitted again (its connection must be open; ``profile`` and ``nodes`` are its
    Slurm settings, by default the cluster's)."""
    workdir = Path(workdir).resolve()
    job = attach_workflow(workdir)
    if job is None:
        raise RunError(f"No workflow job in {workdir}: its files were moved or deleted.")
    info = job.info()
    spec = spec or spec_from_dict(info)
    from pwgui.core.remote.jobs import RemoteWorkflowJob, retry_remote

    if isinstance(job, RemoteWorkflowJob):
        return retry_remote(job, workflow, spec, profile=profile, nodes=nodes)
    if info.get("host") not in (None, host_name()):
        raise RunError(f"The workflow in {workdir} ran on {info['host']}: retry it there.")
    prepared = prepare_retry(job, workflow, spec)
    if process_alive(info.get("pid"), info.get("pw_start")):
        raise RunError(
            f"A program of the workflow in {workdir} still runs (process {info['pid']}) although "
            "its supervisor stopped: cancel the job first."
        )
    record = prepared.record
    for step in prepared.workflow.steps:
        entry = record["steps"][step.name]
        if entry["state"] != "done":
            command = build_command(
                cfg, step.program, step_spec(step, spec), step.input_name, step.arguments
            )
            entry["command"] = [str(c) for c in command]
    record["serial_fallback"] = spec.nprocs > 1 and not cfg.mpirun
    tidy(workdir, prepared)
    text = json.dumps(prepared.workflow.to_dict(), indent=1, sort_keys=True)
    (workdir / WORKFLOW_FILE).write_text(text)
    (workdir / CANCEL_FILE).unlink(missing_ok=True)
    write_job(workdir, record)
    return WorkflowJob(workdir, start_supervisor(workdir, run_environment(cfg, spec)))


def retry_lines(info: dict[str, Any]) -> list[str]:
    """What earlier retries changed, from a job record (or a project's)."""
    return [
        f"attempt {int(r['attempt']) + 1}: {'; '.join(r['changes']) or 'same settings'}"
        for r in info.get("retries", [])
    ]


__all__ = [
    "PreparedRetry",
    "archive_step",
    "failures",
    "prepare_retry",
    "retry_lines",
    "retry_plan",
    "retry_workflow",
    "tidy",
]
