# SPDX-License-Identifier: GPL-3.0-or-later
"""Local job queue for the GUI: detached pw.x runs, polled off the GUI thread.

A thin layer over :mod:`pwgui.core.run.local`. Each job runs under its own supervisor process
(:func:`~pwgui.core.run.local.submit`), so it survives closing the window. The manager starts up
to ``run.max_parallel`` jobs at once (several MPI runs would otherwise oversubscribe the machine)
and polls the running ones every :data:`POLL_MS` in one short background task: new pw.out lines,
state, and, once a job is final, its results and diagnoses (:func:`~pwgui.core.run.local.collect`).
Jobs found again when a project opens are adopted (:meth:`JobManager.adopt`).

A workflow (:meth:`JobManager.submit_workflow`) is one job: its supervisor runs the steps in
order. The poll reads the steps' states and times and streams each step's output in turn, under
a header line per step; pw.x steps are parsed (a new parser per step), so ``Job.progress`` and
``Job.targets`` are those of the latest pw.x step (``Job.progress_step``). When steps finish,
the poll checks them (:func:`~pwgui.core.run.workflow.check_workflow`, which also analyzes them)
and leaves the new outcomes in ``Job.check`` for the main window to record.
"""

from __future__ import annotations

import datetime as _dt
import itertools
import logging
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from PySide6.QtCore import QObject, QTimer, Signal

from pwgui.config import Config, default_runs_dir
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.qe.pw_out import Diagnosis, PwOutParser, PwProgress
from pwgui.core.qe.pw_rules import RunTargets, run_targets
from pwgui.core.qe.results import PwResults
from pwgui.core.run.jobfile import FINAL_STATES
from pwgui.core.run.local import LocalJob, RunOutcome, RunResult, RunSpec, collect, submit
from pwgui.core.run.workflow import (
    STEP_FINAL_STATES,
    StepInfo,
    WorkflowCheck,
    WorkflowJob,
    attach_workflow,
    check_workflow,
    submit_workflow,
)
from pwgui.core.workflow.analysis import analysis_summary
from pwgui.core.workflow.model import Workflow
from pwgui.errors import RunError
from pwgui.gui.workers import run_in_background

log = logging.getLogger("pwgui.jobs")

JobStatus = Literal[
    "queued", "running", "done", "failed", "cancelled", "timeout", "interrupted", "error"
]
FINAL: frozenset[str] = frozenset(
    {"done", "failed", "cancelled", "timeout", "interrupted", "error"}
)
#: output lines kept per job in memory (the full output is in pw.out)
MAX_LINES = 5000
#: how often running jobs are polled
POLL_MS = 500
#: steps whose output is complete (the supervisor has moved on)
_TAIL_DONE = STEP_FINAL_STATES | {"interrupted"}


def step_header(name: str, program: str) -> str:
    """The line that starts a workflow step's output in the job's output."""
    return f"──── step {name} ({program}) ────"


@dataclass(eq=False)
class Job:
    id: int
    name: str
    calc: PwCalculation | None  # None for a job adopted without its input
    spec: RunSpec
    workdir: Path
    status: JobStatus = "queued"
    started: _dt.datetime | None = None
    start_monotonic: float | None = None
    elapsed_s: float | None = None
    run: RunResult | None = None
    results: PwResults | None = None
    #: why the run failed or did not converge (core diagnosis, computed off the GUI thread)
    diagnoses: list[Diagnosis] = field(default_factory=list)
    message: str = ""  # one-line outcome
    output: list[str] = field(default_factory=list)
    #: (project root, calculation id) when the job belongs to a project calculation
    project_calc: tuple[Path, str] | None = None
    #: the detached run, once submitted
    local: LocalJob | None = None
    pbc: tuple[bool, bool, bool] = (True, True, True)
    stop_requested: bool = False
    #: what the run is checked against (from the calculation, or from job.json when adopted)
    targets: RunTargets | None = None
    #: live state parsed from pw.out (a frozen snapshot, replaced at each poll that brings news)
    progress: PwProgress | None = None
    #: fed by the poll task only (one at a time); the GUI reads ``progress``
    parser: PwOutParser = field(default_factory=PwOutParser, repr=False)
    #: a workflow job: its supervisor runs the workflow's steps (None when adopted)
    workflow: Workflow | None = None
    #: (project root, workflow id) when the workflow belongs to a project
    project_workflow: tuple[Path, str] | None = None
    is_workflow: bool = False
    steps: dict[str, str] = field(default_factory=dict)  # each step's state, in run order
    step: str | None = None  # the step running now
    #: outcomes of steps that finished since the last time the main window recorded them
    check: WorkflowCheck | None = None
    #: steps whose outcome was checked already (the poll does not read them again)
    known_steps: set[str] = field(default_factory=set)
    #: each step's state, program and times (from the job file)
    step_info: tuple[StepInfo, ...] = ()
    #: one line per finished step: its energy, analysis or failure
    step_messages: dict[str, str] = field(default_factory=dict)
    #: the pw.x step that ``progress`` and ``targets`` belong to
    progress_step: str | None = None
    #: poll task only: steps whose output was read to the end, and the step being read
    tail_done: set[str] = field(default_factory=set, repr=False)
    tail_step: str | None = field(default=None, repr=False)

    @property
    def finished(self) -> bool:
        return self.status in FINAL

    def elapsed(self) -> float | None:
        if self.elapsed_s is not None:
            return self.elapsed_s
        if self.start_monotonic is not None:
            return time.monotonic() - self.start_monotonic
        return None


def work_directory(name: str, job_id: int, root: Path | None = None) -> Path:
    """``<runs>/<YYYYmmdd-HHMMSS>-<name>-<id>``, with the name reduced to safe characters."""
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "job"
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    return (root or default_runs_dir()) / f"{stamp}-{safe}-{job_id}"


@dataclass
class _Update:
    job: Job
    lines: list[str]
    state: str
    started: float | None
    outcome: RunOutcome | None
    progress: PwProgress | None = None  # None: nothing new
    targets: RunTargets | None = None
    steps: dict[str, str] | None = None  # workflows: each step's state
    current: str | None = None  # workflows: the running step
    message: str = ""  # workflows: what the jobs panel says
    check: WorkflowCheck | None = None  # workflows: steps that finished since the last poll
    step_info: tuple[StepInfo, ...] = ()  # workflows
    progress_step: str | None = None  # workflows: the pw.x step ``progress`` belongs to


def _tail_steps(
    job: Job, local: WorkflowJob, steps: Sequence[StepInfo], final: bool
) -> tuple[list[str], str | None, RunTargets | None]:
    """New output of the steps that ran, in run order: every line of a step that started and
    finished between two polls too. Returns the lines, the pw.x step whose lines were parsed
    (its parser is new when the step is) and that step's targets when it is new."""
    lines: list[str] = []
    parsed: str | None = None
    targets: RunTargets | None = None
    for step in steps:
        if step.name in job.tail_done or step.started is None:
            continue
        pw = step.program == "pw.x"
        if job.tail_step != step.name:
            job.tail_step = step.name
            lines.append(step_header(step.name, step.program))
            if pw:
                job.parser = PwOutParser()
                targets = local.step_targets(step.name)
        new = local.read_step_output(step.name)
        complete = final or step.state in _TAIL_DONE
        if complete:
            new += local.read_step_output(step.name) + local.flush_step_output(step.name)
            job.tail_done.add(step.name)
        if pw:
            for line in new:
                job.parser.feed(line + "\n")
            if complete:
                job.parser.finish()
            parsed = step.name
        lines += new
        if not complete:
            break  # steps run one at a time: the later ones have not started
    return lines, parsed, targets


def _poll_workflow(job: Job, known: frozenset[str]) -> _Update:
    local = job.local
    assert isinstance(local, WorkflowJob)
    state = local.status()
    info = local.info()
    step_info = tuple(local.steps())
    steps = {s.name: s.state for s in step_info}
    current = local.current_step()
    final = state in FINAL_STATES
    lines, parsed, targets = _tail_steps(job, local, step_info, final)
    finished = {n for n, s in steps.items() if s in _TAIL_DONE}
    check = None
    if final or finished - known:
        _, check = check_workflow(job.workdir, job.pbc, known)
    order = list(steps)
    if final:
        message = _workflow_outcome(state, steps, check)
    elif current in steps:
        program = next(s.program for s in step_info if s.name == current)
        message = f"step {order.index(current) + 1} of {len(order)}: {current} ({program})"
    else:
        message = f"{len(order)} steps"
    started = info.get("started") if job.started is None else None
    return _Update(
        job,
        lines[-MAX_LINES:],
        state,
        started,
        None,
        progress=job.parser.progress if parsed is not None else None,
        targets=targets,
        steps=steps,
        current=current,
        message=message,
        check=check,
        step_info=step_info,
        progress_step=parsed,
    )


def workflow_view(workdir: Path, name: str, step_messages: Mapping[str, str]) -> Job:
    """A workflow that no job of this window follows (it finished before), as a job the monitor
    can show: its steps with their times, every step's output and the last pw.x step's progress.
    Reads files: call it off the GUI thread."""
    local = attach_workflow(workdir)
    if local is None:
        raise RunError(f"No workflow job in {workdir}: its files were moved or deleted.")
    state = local.status()
    job = Job(0, name, None, RunSpec(), workdir)
    job.is_workflow, job.local = True, local
    job.status = state if state in FINAL else "running"  # type: ignore[assignment]
    job.step_info = tuple(local.steps())
    job.steps = {s.name: s.state for s in job.step_info}
    job.step_messages = dict(step_messages)
    lines, parsed, targets = _tail_steps(job, local, job.step_info, final=True)
    job.output = lines[-MAX_LINES:]
    if parsed is not None:
        job.progress, job.progress_step, job.targets = job.parser.progress, parsed, targets
    info = local.info()
    started, finished = info.get("started"), info.get("finished")
    if started:
        job.started = _dt.datetime.fromtimestamp(float(started))
        if finished:
            job.elapsed_s = float(finished) - float(started)
    job.message = _workflow_outcome(state, job.steps, None) if job.finished else ""
    return job


def step_message(outcome: RunOutcome) -> str:
    """One line for a finished step: the energy of an SCF, what an analysis found, or why the
    step failed."""
    run = outcome.run
    if not run.ok:
        return run.summary()
    if outcome.results is not None:
        text = f"E = {outcome.results.energy_ev:.6f} eV"
        return text if outcome.results.converged else text + " (SCF not converged)"
    if outcome.analysis_error:
        return f"analysis failed: {outcome.analysis_error}"
    return analysis_summary(outcome.analysis) or run.summary()


def _workflow_outcome(state: str, steps: dict[str, str], check: WorkflowCheck | None) -> str:
    done = sum(1 for s in steps.values() if s == "done")
    if state == "done":
        return f"{done} of {len(steps)} steps finished"
    failed = next((n for n, s in steps.items() if s in ("failed", "timeout")), None)
    if failed is not None:
        outcome = check.outcomes.get(failed) if check is not None else None
        reason = outcome.run.summary() if outcome is not None else "failed"
        return f"step {failed}: {reason}"
    return f"{state} after {done} of {len(steps)} steps"


def _poll_jobs(jobs: Sequence[Job]) -> list[_Update]:
    """Background task: new output, parsed progress, state and (when final) the outcome of each
    job."""
    updates = []
    for job in jobs:
        if job.is_workflow:
            updates.append(_poll_workflow(job, frozenset(job.known_steps)))
            continue
        local = job.local
        assert local is not None
        state = local.status()
        lines = local.read_output()
        outcome = None
        final = state in FINAL_STATES
        if final:
            lines += local.read_output() + local.flush_output()
        for line in lines:
            job.parser.feed(line + "\n")
        if final:
            job.parser.finish()
            outcome = collect(local.result(), pbc=job.pbc)
        progress = job.parser.progress if lines or final else None
        started = local.info().get("started") if job.started is None else None
        targets = local.targets() if job.targets is None else None
        updates.append(_Update(job, lines[-MAX_LINES:], state, started, outcome, progress, targets))
    return updates


class JobManager(QObject):
    job_added = Signal(object)  # Job
    job_changed = Signal(object)  # Job
    job_output = Signal(object, str)  # Job, line
    job_progress = Signal(object)  # Job: its ``progress`` changed

    def __init__(self, config: Config, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.config = config
        self.jobs: list[Job] = []
        self._ids = itertools.count(1)
        self._polling = False
        self._shut_down = False
        self._timer = QTimer(self)
        self._timer.setInterval(POLL_MS)
        self._timer.timeout.connect(self._poll)

    # ------------------------------------------------------------------ queue
    def submit(
        self,
        calc: PwCalculation,
        spec: RunSpec,
        name: str,
        workdir: Path | None = None,
        project_calc: tuple[Path, str] | None = None,
    ) -> Job:
        """Queue a run; it starts when fewer than ``run.max_parallel`` jobs are running."""
        job_id = next(self._ids)
        job = Job(job_id, name, calc, spec, workdir or work_directory(name, job_id))
        job.project_calc = project_calc
        job.pbc = calc.structure.pbc
        job.targets = run_targets(calc.params())
        self.jobs.append(job)
        log.info("Job %d (%s) queued in %s", job.id, name, job.workdir)
        self.job_added.emit(job)
        self._start_next()
        return job

    def adopt(
        self,
        local: LocalJob,
        name: str,
        pbc: tuple[bool, bool, bool] = (True, True, True),
        project_calc: tuple[Path, str] | None = None,
        spec: RunSpec | None = None,
    ) -> Job:
        """Follow a run started earlier (e.g. before the GUI was restarted)."""
        job = Job(next(self._ids), name, None, spec or RunSpec(), local.workdir)
        job.local, job.pbc, job.project_calc = local, pbc, project_calc
        job.status = "running"
        self.jobs.append(job)
        log.info("Job %d (%s) attached in %s", job.id, name, job.workdir)
        self.job_added.emit(job)
        self._timer.start()
        return job

    def submit_workflow(
        self,
        workflow: Workflow,
        spec: RunSpec,
        name: str,
        workdir: Path | None = None,
        project_workflow: tuple[Path, str] | None = None,
    ) -> Job:
        """Queue a workflow; it counts as one running job while its steps run."""
        job_id = next(self._ids)
        job = Job(job_id, name, None, spec, workdir or work_directory(name, job_id))
        job.workflow, job.is_workflow = workflow, True
        job.project_workflow = project_workflow
        job.pbc = workflow.root.structure.pbc
        job.steps = {s.name: "pending" for s in workflow.steps}
        job.message = f"{len(workflow.steps)} steps"
        self.jobs.append(job)
        log.info("Workflow job %d (%s) queued in %s", job.id, name, job.workdir)
        self.job_added.emit(job)
        self._start_next()
        return job

    def adopt_workflow(
        self,
        local: WorkflowJob,
        name: str,
        pbc: tuple[bool, bool, bool] = (True, True, True),
        project_workflow: tuple[Path, str] | None = None,
        spec: RunSpec | None = None,
        known: set[str] | None = None,
    ) -> Job:
        """Follow a workflow started earlier; ``known`` steps are recorded already."""
        job = Job(next(self._ids), name, None, spec or RunSpec(), local.workdir)
        job.local, job.pbc, job.is_workflow = local, pbc, True
        job.project_workflow = project_workflow
        job.known_steps = set(known or ())
        job.status = "running"
        self.jobs.append(job)
        log.info("Workflow job %d (%s) attached in %s", job.id, name, job.workdir)
        self.job_added.emit(job)
        self._timer.start()
        return job

    def running(self) -> list[Job]:
        return [j for j in self.jobs if j.status == "running"]

    def active(self) -> list[Job]:
        return [j for j in self.jobs if not j.finished]

    def stop(self, job: Job) -> None:
        if job.status == "queued":
            job.status = "cancelled"
            job.message = "removed from the queue"
            self.job_changed.emit(job)
            self._start_next()
        elif job.status == "running":
            job.stop_requested = True
            if job.local is not None:
                job.local.cancel()  # the supervisor stops pw.x; polling reports "cancelled"

    def stop_all(self) -> None:
        for job in self.active():
            self.stop(job)

    def set_config(self, config: Config) -> None:
        """New settings (e.g. a higher ``run.max_parallel``): start what may start now."""
        self.config = config
        self._start_next()

    def shutdown(self) -> None:
        """Stop following jobs (the window is closing): no more polling and no new starts.
        Running jobs go on under their supervisors; queued ones stay queued in their project."""
        self._shut_down = True
        self._timer.stop()

    def _start_next(self) -> None:
        if self._shut_down:
            return
        while len(self.running()) < max(1, self.config.max_parallel):
            job = next((j for j in self.jobs if j.status == "queued"), None)
            if job is None:
                return
            self._start(job)

    def _start(self, job: Job) -> None:
        calc, workflow = job.calc, job.workflow
        assert calc is not None or workflow is not None
        job.status = "running"
        job.started = _dt.datetime.now()
        job.start_monotonic = time.monotonic()
        self.job_changed.emit(job)
        workdir, config, spec, name = job.workdir, self.config, job.spec, job.name

        def started(local: LocalJob) -> None:
            job.local = local
            if job.stop_requested:
                local.cancel()
            self._timer.start()

        def start() -> LocalJob:
            if workflow is not None:
                return submit_workflow(workflow, workdir, config, spec, name=name)
            assert calc is not None
            return submit(calc, workdir, config, spec, name=name)

        run_in_background(
            start,
            started,
            lambda exc: self._error(job, exc),
            self,
        )

    # ------------------------------------------------------------------ polling
    def _poll(self) -> None:
        if self._polling or self._shut_down:
            return
        jobs = [j for j in self.jobs if j.status == "running" and j.local is not None]
        if not jobs:
            if not self.running():
                self._timer.stop()
            return
        self._polling = True
        run_in_background(lambda: _poll_jobs(jobs), self._apply, self._poll_failed, self)

    def _poll_failed(self, exc: BaseException) -> None:
        self._polling = False
        log.error("Cannot poll the running jobs: %s", exc)

    def _apply(self, updates: list[_Update]) -> None:
        self._polling = False
        if self._shut_down:
            return
        for u in updates:
            for line in u.lines:
                self.job_output.emit(u.job, line)
            if u.progress_step is not None and u.progress_step != u.job.progress_step:
                u.job.progress_step = u.progress_step  # a new pw.x step: its own targets
                u.job.targets = u.targets
            elif u.targets is not None and u.job.targets is None:
                u.job.targets = u.targets
            if u.progress is not None:
                u.job.progress = u.progress
                self.job_progress.emit(u.job)
            if u.started is not None and u.job.started is None:
                u.job.started = _dt.datetime.fromtimestamp(float(u.started))
                u.job.start_monotonic = time.monotonic() - (time.time() - float(u.started))
                self.job_changed.emit(u.job)
            if u.outcome is not None:
                self._finished(u.job, u.outcome)
            if u.steps is not None:
                self._workflow_update(u)
        self._start_next()

    def _workflow_update(self, u: _Update) -> None:
        job = u.job
        assert u.steps is not None
        changed = (u.steps, u.current, u.message, u.step_info) != (
            job.steps,
            job.step,
            job.message,
            job.step_info,
        )
        job.steps, job.step, job.message, job.step_info = (
            u.steps,
            u.current,
            u.message,
            u.step_info,
        )
        if u.check is not None:
            job.known_steps |= set(u.check.outcomes)
            for name, outcome in u.check.outcomes.items():
                job.step_messages[name] = step_message(outcome)
                job.diagnoses.extend(outcome.diagnoses)
            for name, error in u.check.errors.items():
                job.step_messages.setdefault(name, error)
            job.check = u.check
            changed = True
        if u.state in FINAL_STATES:
            job.status = u.state  # type: ignore[assignment]  # a final job state
            job.elapsed_s = job.elapsed()
            level = logging.INFO if u.state in ("done", "cancelled") else logging.ERROR
            log.log(level, "Workflow job %d (%s): %s", job.id, job.name, job.message)
            for name, outcome in (u.check.outcomes if u.check else {}).items():
                for d in outcome.diagnoses:
                    log.warning(
                        "Job %d, step %s: %s Fix: %s", job.id, name, d.message, d.suggestion
                    )
            changed = True
        if changed:
            self.job_changed.emit(job)

    def _finished(self, job: Job, outcome: RunOutcome) -> None:
        result, results = outcome.run, outcome.results
        job.run = result
        job.results = results
        job.diagnoses = list(outcome.diagnoses)
        job.elapsed_s = result.elapsed_s
        job.status = result.status
        job.message = result.summary()
        for note in result.notes:
            log.warning("Job %d: %s", job.id, note)
        if results is not None and result.ok:
            job.message = f"E = {results.energy_ev:.6f} eV" + (
                "" if results.converged else " (SCF not converged)"
            )
            log.info("Job %d (%s) finished in %.1f s", job.id, job.name, result.elapsed_s)
            for line in results.summary_lines():
                log.info("  %s", line)
        elif result.ok and outcome.results_error:
            log.warning("Job %d: results not readable: %s", job.id, outcome.results_error)
        elif not result.ok:
            level = logging.INFO if result.status == "cancelled" else logging.ERROR
            log.log(
                level,
                "Job %d (%s) %s. Output: %s",
                job.id,
                job.name,
                job.message,
                result.stdout_path,
            )
        for d in job.diagnoses:
            log.warning("Job %d: %s Fix: %s [%s]", job.id, d.message, d.suggestion, d.code)
        self.job_changed.emit(job)

    def _error(self, job: Job, exc: BaseException) -> None:
        job.status = "error"
        job.elapsed_s = job.elapsed()
        job.message = str(exc)
        log.error("Job %d (%s) could not run: %s", job.id, job.name, exc)
        self.job_changed.emit(job)
        self._start_next()

    def record_output(self, job: Job, line: str) -> None:
        job.output.append(line)
        if len(job.output) > MAX_LINES:
            del job.output[: len(job.output) - MAX_LINES]


__all__ = [
    "FINAL",
    "POLL_MS",
    "Job",
    "JobManager",
    "JobStatus",
    "step_header",
    "step_message",
    "work_directory",
    "workflow_view",
]
