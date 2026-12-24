# SPDX-License-Identifier: GPL-3.0-or-later
"""Detached workflows: one supervisor runs a workflow's steps in order (M2 decision D1).

:func:`submit_workflow` validates every step (rendered with the structures known before the
run), resolves each step's command, writes ``workflow.json`` and ``job.json`` and starts the
supervisor. The supervisor (:func:`supervise_workflow`) renders each step just before it runs,
from its parent's outputs, in ``steps/<name>/``. It is the only writer of ``job.json`` from then
on, as for a single run.

- A failed step marks its descendants ``skipped``; independent branches still run.
- Cancelling stops the current step and marks the rest ``cancelled``. A timeout covers the whole
  workflow.
- ``bands`` and ``nscf`` steps start from a copy of their parent's outdir, without wavefunctions
  (decision D3). dos.x, projwfc.x and pp.x read their parent's outdir in place.

:class:`WorkflowJob` is a :class:`~pwgui.core.run.local.LocalJob` (status, cancel, wait work the
same) with each step's state and outcome.
"""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pwgui.config import Config
from pwgui.core.codes.registry import code_of
from pwgui.core.codes.registry import program as program_rules
from pwgui.core.qe.progress import StepProgress, TimeLeft, read_progress, time_left_text
from pwgui.core.qe.pw_input import DEFAULT_OUTDIR, PwCalculation
from pwgui.core.qe.pw_rules import RunTargets, run_targets
from pwgui.core.run.jobfile import (
    CANCEL_FILE,
    FINAL_STATES,
    FORMAT,
    JOB_FILE,
    SUPERVISOR_LOG,
    JobState,
    final_state,
    has_nan,
    host_name,
    now,
    process_alive,
    tail_text,
    write_job,
)
from pwgui.core.run.local import (
    LocalJob,
    OutputTail,
    RunOutcome,
    RunResult,
    RunSpec,
    build_command,
    collect,
    run_environment,
    run_result,
    spec_from_dict,
    start_supervisor,
    xml_path_for,
)
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.model import SELF_CONSISTENT, Step, Workflow
from pwgui.errors import PwguiError, RemoteError, RunError, ValidationError

WORKFLOW_FILE = "workflow.json"
STEPS_DIR = "steps"
#: in a step's directory: the inputs and outputs of attempts with other settings (core.run.retry)
EARLIER_DIR = "earlier"
StepState = Literal["pending", "running", "done", "failed", "cancelled", "timeout", "skipped"]
#: files a copied outdir leaves out: wavefunctions and mixing history (decision D3)
_NOT_COPIED = ("*.wfc*", "wfc*.dat", "wfc*.hdf5", "*.mix*")


#: what a job record says about its processes: gone when it is resumed
_PROCESS_KEYS = (
    "pid",
    "pgid",
    "pw_start",
    "supervisor_pid",
    "supervisor_start",
    "started",
    "finished",
    "error",
)


def step_spec(step: Step, spec: RunSpec) -> RunSpec:
    """The run settings of one step: serial programs (core.codes.registry) get one process."""
    if not program_rules(step.program).mpi:
        return RunSpec(nprocs=1, omp_threads=spec.omp_threads)
    return spec


def copy_outdir(source: Path, target: Path) -> None:
    """Copy a parent's outdir (charge density, XML, pseudopotentials) without wavefunctions."""
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(source, target, ignore=shutil.ignore_patterns(*_NOT_COPIED))


def link_file(source: Path, target: Path) -> None:
    """A relative link (the job directory can be moved or mirrored), replacing an earlier one."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink():
        target.unlink()
    target.symlink_to(os.path.relpath(source, target.parent))


def clear_step(stepdir: Path) -> None:
    """Empty a step's directory except for the outputs of its earlier attempts."""
    for path in stepdir.iterdir():
        if path.is_symlink() or path.is_file():
            if path.suffix not in (".out", ".err"):
                path.unlink()
        elif path.name != EARLIER_DIR:
            shutil.rmtree(path)  # does not follow links


def submit_workflow(
    workflow: Workflow,
    workdir: Path,
    cfg: Config,
    spec: RunSpec | None = None,
    force: bool = False,
    name: str = "",
) -> WorkflowJob:
    """Start ``workflow`` in ``workdir`` under a detached supervisor and return at once.

    Raises ValidationError when a step's input has errors (unless ``force``), and RunError when a
    program is not found or the supervisor cannot start."""
    from pwgui.core.workflow.render import render_all

    spec = spec or RunSpec()
    rendered = render_all(workflow)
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
    workdir = Path(workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    for stale in (CANCEL_FILE, JOB_FILE, SUPERVISOR_LOG, WORKFLOW_FILE):
        (workdir / stale).unlink(missing_ok=True)
    if (workdir / STEPS_DIR).exists():
        shutil.rmtree(workdir / STEPS_DIR)
    steps: dict[str, dict[str, Any]] = {}
    for step in workflow.steps:
        command = build_command(
            cfg, step.program, step_spec(step, spec), step.input_name, step.arguments
        )
        entry: dict[str, Any] = {
            "state": "pending",
            "kind": step.kind,
            "program": step.program,
            "parent": step.parent,
            "command": [str(c) for c in command],
        }
        calc = rendered[step.name].calculation
        if calc is not None:
            entry["xml"] = str(xml_path_for(calc, Path(".")))
            # thresholds depend on the parameters only, not on the structure a relaxation gives
            entry["targets"] = run_targets(calc.params()).to_dict()
        steps[step.name] = entry
    (workdir / WORKFLOW_FILE).write_text(json.dumps(workflow.to_dict(), indent=1, sort_keys=True))
    write_job(
        workdir,
        {
            "format": FORMAT,
            "kind": "workflow",
            "state": "submitted",
            "name": name or workflow.name,
            "order": [s.name for s in workflow.steps],
            "steps": steps,
            "current": None,
            "nprocs": spec.nprocs,
            "npool": spec.npool,
            "omp_threads": spec.omp_threads,
            "timeout_s": spec.timeout_s,
            "serial_fallback": spec.nprocs > 1 and not cfg.mpirun,
            "submitted": now(),
            "host": host_name(),
        },
    )
    return WorkflowJob(workdir, start_supervisor(workdir, run_environment(cfg, spec)))


def earlier_outputs(output: Path) -> list[Path]:
    """The outputs a step wrote before it was resumed (``ph.1.out``, ``ph.2.out``), oldest
    first."""
    found = []
    for path in output.parent.glob(f"{output.stem}.*{output.suffix}"):
        number = path.name[len(output.stem) + 1 : -len(output.suffix)]
        if number.isdigit():
            found.append((int(number), path))
    return [path for _, path in sorted(found)]


def reset_step(
    job: WorkflowJob, name: str, entry: dict[str, Any], attempt: int
) -> list[tuple[str, str]]:
    """Make a step's ``entry`` pending again; return the outputs to rename first."""
    if entry.get("started") is not None:
        entry["resumed"] = True  # the supervisor clears what the failed attempt left
    renames = []
    stem = str(entry.get("program", "pw.x")).removesuffix(".x")
    for suffix in (".out", ".err"):
        if (job.step_dir(name) / f"{stem}{suffix}").exists():
            base = f"{STEPS_DIR}/{name}/{stem}"
            renames.append((f"{base}{suffix}", f"{base}.{attempt}{suffix}"))
    for key in ("started", "finished", "returncode", "error", "unneeded"):
        entry.pop(key, None)
    entry["state"] = "pending"
    return renames


def reset_record(record: dict[str, Any], attempt: int) -> None:
    """Make a job record one that has been submitted again."""
    for key in _PROCESS_KEYS:
        record.pop(key, None)
    record.update(state="submitted", current=None, submitted=now(), resumes=attempt)


def plan_resume(
    job: WorkflowJob, timeout_s: float | None = None
) -> tuple[dict[str, Any], list[tuple[str, str]]]:
    """What resuming ``job`` changes: the new job record, and the outputs to rename first (paths
    relative to the job directory), so the earlier attempt's output is kept. Finished steps stay;
    the others run again. Changes nothing itself.

    Raises RunError when the workflow still runs or has nothing left to do."""
    state = job.status()
    if state not in FINAL_STATES:
        raise RunError(f"The workflow in {job.workdir} is still {state}: stop it first.")
    record = json.loads(json.dumps(job.info()))
    entries: dict[str, dict[str, Any]] = record.get("steps", {})
    unfinished = [n for n in record.get("order", []) if entries[n].get("state") != "done"]
    if all(entries[n].get("unneeded") for n in unfinished):
        raise RunError(f"Every step of the workflow in {job.workdir} has finished.")
    attempt = int(record.get("resumes", 0)) + 1
    renames = []
    for name in unfinished:
        renames += reset_step(job, name, entries[name], attempt)
    reset_record(record, attempt)
    if timeout_s is not None:
        record["timeout_s"] = timeout_s
    return record, renames


def resume_workflow(workdir: Path, cfg: Config, timeout_s: float | None = None) -> WorkflowJob:
    """Continue a stopped, failed or interrupted workflow in its directory: finished steps are
    kept, the others run again with the same settings (``timeout_s`` replaces the time limit).
    ph.x continues from the representations it finished; other programs start their step anew.
    A cluster job is submitted again (its connection must be open)."""
    workdir = Path(workdir).resolve()
    job = attach_workflow(workdir)
    if job is None:
        raise RunError(f"No workflow job in {workdir}: its files were moved or deleted.")
    from pwgui.core.remote.jobs import RemoteWorkflowJob, resume_remote

    if isinstance(job, RemoteWorkflowJob):
        return resume_remote(job, timeout_s)
    info = job.info()
    if info.get("host") not in (None, host_name()):
        raise RunError(f"The workflow in {workdir} ran on {info['host']}: resume it there.")
    record, renames = plan_resume(job, timeout_s)
    if process_alive(info.get("pid"), info.get("pw_start")):
        raise RunError(
            f"A program of the workflow in {workdir} still runs (process {info['pid']}) although "
            "its supervisor stopped: cancel the job first."
        )
    spec = spec_from_dict(record)
    for step in job.workflow().steps:
        entry = record["steps"][step.name]
        if entry["state"] != "done":  # programs may have moved or been installed since
            entry["command"] = [
                str(c)
                for c in build_command(
                    cfg, step.program, step_spec(step, spec), step.input_name, step.arguments
                )
            ]
    record["serial_fallback"] = spec.nprocs > 1 and not cfg.mpirun
    for old, new in renames:
        os.replace(workdir / old, workdir / new)
    (workdir / CANCEL_FILE).unlink(missing_ok=True)
    write_job(workdir, record)
    return WorkflowJob(workdir, start_supervisor(workdir, run_environment(cfg, spec)))


@dataclass(frozen=True)
class StepInfo:
    """A step of a running or finished workflow, as its job file records it."""

    name: str
    kind: str
    program: str
    parent: str | None
    state: str
    started: float | None = None  # epoch seconds
    finished: float | None = None
    error: str | None = None  # why the step did not run or failed before its program ran

    @property
    def elapsed_s(self) -> float | None:
        return self.finished - self.started if self.started and self.finished else None


class WorkflowJob(LocalJob):
    """A detached workflow, known by its directory. ``status()`` is the workflow's state."""

    def __init__(self, workdir: Path, proc: Any = None) -> None:
        super().__init__(workdir, proc)
        self._step_tails: dict[str, OutputTail] = {}
        self._log_tails: dict[Path, OutputTail] = {}

    def workflow(self) -> Workflow:
        return Workflow.load(self.workdir / WORKFLOW_FILE)

    def step_states(self) -> dict[str, str]:
        """Each step's state, in run order. Steps that had not finished when the workflow ended
        without its supervisor recording them (it died, or Slurm ended the job) are
        ``interrupted``."""
        info = self.info()
        steps = info.get("steps", {})
        states = {n: str(steps.get(n, {}).get("state", "pending")) for n in info.get("order", [])}
        if self.status() in FINAL_STATES:
            states = {n: s if s in STEP_FINAL_STATES else "interrupted" for n, s in states.items()}
        return states

    def current_step(self) -> str | None:
        current = self.info().get("current")
        return str(current) if current else None

    def step_dir(self, name: str) -> Path:
        return self.workdir / STEPS_DIR / name

    def steps(self) -> list[StepInfo]:
        """Every step, in run order, with its state and times."""
        info = self.info()
        entries = info.get("steps", {})
        states = self.step_states()
        out = []
        for name, state in states.items():
            e = entries.get(name, {})
            out.append(
                StepInfo(
                    name=name,
                    kind=str(e.get("kind", "")),
                    program=str(e.get("program", "")),
                    parent=e.get("parent"),
                    state=state,
                    started=e.get("started"),
                    finished=e.get("finished"),
                    error=e.get("error"),
                )
            )
        return out

    def step_targets(self, name: str) -> RunTargets | None:
        """A pw.x step's thresholds (None for post-processing steps)."""
        data = self.info().get("steps", {}).get(name, {}).get("targets")
        return RunTargets.from_dict(data) if isinstance(data, dict) else None

    def step_output_path(self, name: str) -> Path:
        program = str(self.info().get("steps", {}).get(name, {}).get("program", "pw.x"))
        return self.step_dir(name) / f"{program.removesuffix('.x')}.out"

    def read_step_output(self, name: str) -> list[str]:
        """Complete lines of a step's output written since the last call for that step."""
        tail = self._step_tails.get(name)
        if tail is None:
            tail = self._step_tails[name] = OutputTail(self.step_output_path(name))
        return tail.read()

    def live_log(self, name: str) -> Path | None:
        """The file a step's program reports its progress to beside its output (Yambo's log,
        Wannier90's ``.wout``); None if it has none (yet)."""
        program = str(self.info().get("steps", {}).get(name, {}).get("program", "pw.x"))
        patterns = program_rules(program).live_logs
        found = [p for g in patterns for p in self.step_dir(name).glob(g) if p.is_file()]
        return max(found, key=lambda p: (p.stat().st_mtime, p.name), default=None)

    def read_step_log(self, name: str) -> list[str]:
        """Complete lines of a step's :meth:`live_log` written since the last call."""
        path = self.live_log(name)
        if path is None:
            return []
        if path not in self._log_tails:
            self._log_tails[path] = OutputTail(path)
        return self._log_tails[path].read()

    def step_progress(self) -> StepProgress:
        """How far the running step got. Reads its whole output."""
        current = self.current_step()
        if current is None:
            return StepProgress()
        output, log = self.step_output_path(current), self.live_log(current)
        paths = [*earlier_outputs(output), output, *([log] if log is not None else [])]
        program = str(self.info()["steps"][current].get("program"))
        return read_progress(program, paths, self.step_dir(current))

    def step_started(self, name: str) -> float | None:
        """When a step began, if it began from nothing (None for a resumed one)."""
        entry = self.info().get("steps", {}).get(name, {})
        started = entry.get("started")
        return float(started) if started and not entry.get("resumed") else None

    def progress_text(self) -> str:
        """The running step's progress in one line, with the time left if it can be told."""
        progress, current = self.step_progress(), self.current_step()
        if not progress.text or current is None:
            return progress.text
        left = TimeLeft(self.step_started(current)).update(progress, now())
        parts = [progress.text, time_left_text(left, progress.stage)]
        return ", ".join(p for p in parts if p)

    def flush_step_output(self, name: str) -> list[str]:
        """A step's last line if its output does not end with a newline (once it finished)."""
        tail = self._step_tails.get(name)
        return tail.flush() if tail is not None else []

    def step_result(self, name: str) -> RunResult | None:
        """The outcome of a finished step (None if it has not run or was skipped)."""
        info = self.info()
        entry = info.get("steps", {}).get(name)
        if entry is None:
            raise RunError(f"No step {name!r} in the workflow in {self.workdir}.")
        state = self.step_states().get(name, "pending")
        if state not in FINAL_STATES or entry.get("started") is None:
            return None
        program = str(entry.get("program", "pw.x")).removesuffix(".x")
        merged = {
            **entry,
            "serial_fallback": info.get("serial_fallback"),
            "nprocs": info.get("nprocs"),
        }
        final: JobState = state  # type: ignore[assignment]  # one of FINAL_STATES
        return run_result(self.step_dir(name), merged, final, f"{program}.out", f"{program}.err")

    def result(self) -> RunResult:
        raise RunError(f"{self.workdir} holds a workflow: read each step with step_result(name).")


STEP_FINAL_STATES = frozenset({"done", "failed", "cancelled", "timeout", "skipped"})
#: steps whose XML :func:`~pwgui.core.qe.results.read_pw_xml` reads (SCF, relaxation and variant
#: runs; a bands or nscf XML has no total energy and says it did not converge)
_RESULT_KINDS = SELF_CONSISTENT | {"variant", "final", "environ"}


@dataclass(frozen=True)
class WorkflowCheck:
    """A workflow's state as :func:`check_workflow` found it."""

    state: str  # the workflow's job state (``interrupted`` if its supervisor died)
    steps: Mapping[str, str]  # each step's state, in run order
    #: steps that ran and are final, with their outcome (not those in ``known``)
    outcomes: Mapping[str, RunOutcome] = field(default_factory=dict)
    errors: Mapping[str, str] = field(default_factory=dict)  # why a step did not run


def check_workflow(
    workdir: Path,
    pbc: Sequence[bool] | None = None,
    known: Collection[str] = (),
    *,
    job: WorkflowJob | None = None,
) -> tuple[WorkflowJob | None, WorkflowCheck | None]:
    """The workflow in ``workdir`` and its state, with the outcome of every final step that ran
    and is not in ``known`` (steps already recorded). SCF and relaxation steps are read like a
    single run (:func:`~pwgui.core.run.local.collect`). File I/O: off the GUI thread.

    ``(None, None)`` if the directory has no workflow job."""
    from pwgui.core.qe.post_diagnose import diagnose_post
    from pwgui.core.qe.pw_out import diagnose_run
    from pwgui.core.workflow.analysis import analyze_step

    if job is None:
        job = attach_workflow(workdir)
    if job is None:
        return None, None
    from pwgui.core.remote.jobs import RemoteJob, RemoteJobStatus, ensure_remote_fetched

    try:
        ensure_remote_fetched(job)
    except RemoteError as exc:
        # like check_job: not over until its results are here, so the next check tries again
        assert isinstance(job, RemoteJob)
        state = job.info().get("state")
        job.apply_poll(
            RemoteJobStatus(
                state if state in ("submitted", "running") else "running",
                f"disconnected: {exc}",
                disconnected=True,
                error=str(exc),
            )
        )
    info = job.info()
    entries: dict[str, dict[str, Any]] = info.get("steps", {})
    states = job.step_states()
    outcomes: dict[str, RunOutcome] = {}
    workflow: Workflow | None = None
    for name, state in states.items():
        if name in known or state not in STEP_FINAL_STATES | {"interrupted"}:
            continue
        run = job.step_result(name)
        if run is None:
            continue
        entry = entries.get(name, {})
        if entry.get("kind") in _RESULT_KINDS:
            outcome = collect(run, pbc)
        elif entry.get("program") == "pw.x":
            outcome = RunOutcome(run, None, None, tuple(diagnose_run(run)))
        else:
            outcome = RunOutcome(run, None, None, tuple(diagnose_post(run)))
        if run.ok and entry.get("kind") not in _RESULT_KINDS:
            try:
                workflow = workflow or job.workflow()
                analysis = analyze_step(
                    job.workdir / STEPS_DIR,
                    workflow.step(name),
                    workflow.root.structure.kinds,
                    entries,
                )
                outcome = dataclasses.replace(outcome, analysis=analysis)
            except (OSError, ValueError, KeyError, PwguiError) as exc:
                outcome = dataclasses.replace(outcome, analysis_error=str(exc))
        outcomes[name] = outcome
    errors = {n: str(e["error"]) for n, e in entries.items() if e.get("error")}
    return job, WorkflowCheck(job.status(), states, outcomes, errors)


def attach_workflow(workdir: Path) -> WorkflowJob | None:
    """The workflow job in ``workdir`` (None if there is none, or a single run)."""
    from pwgui.core.run.local import attach

    job = attach(workdir)
    return job if isinstance(job, WorkflowJob) else None


# ---------------------------------------------------------------------- supervisor side
def _scf_unconverged(calc: PwCalculation | None, output: Path) -> bool:
    """Whether pw.x ended without a converged density, which later steps must not read. It then
    exits normally all the same. ``scf_must_converge = .false.`` accepts it."""
    if calc is None or calc.get("electrons", "scf_must_converge", True) is False:
        return False
    text = output.read_text(errors="replace")
    return text.rfind("convergence NOT achieved") > text.rfind("\n!")


def supervise_workflow(
    workdir: Path, job: dict[str, Any], stopping: list[str], deadline: float | None
) -> int:
    """Run every step of the workflow in ``workdir`` (called by the supervisor process)."""
    from pwgui.core.qe import phonon
    from pwgui.core.qe.results import read_pw_xml
    from pwgui.core.run.supervisor import execute
    from pwgui.core.workflow.analysis import read_fermi
    from pwgui.core.workflow.render import KPATH_FILE, render_step

    steps: dict[str, dict[str, Any]] = job["steps"]
    job.update(state="running", started=now())
    write_job(workdir, job)
    try:
        workflow = Workflow.load(workdir / WORKFLOW_FILE)
    except (OSError, ValueError, KeyError, PwguiError) as exc:
        for entry in steps.values():
            entry["state"] = "skipped"
        job.update(state="failed", finished=now(), error=f"Cannot read the workflow: {exc}")
        write_job(workdir, job)
        return 0
    structures: dict[str, Structure] = {}
    fermi: dict[str, float] = {}  # SCF steps' Fermi energies (eV), for Wannier90 steps
    wants_fermi = any(s.kind == "w90" for s in workflow.steps)
    has_neb = any(s.kind == "neb" for s in workflow.steps)
    stop: str | None = None  # cancelled / timeout: the rest is not run

    def remember(step: Step, calc: PwCalculation | None) -> None:
        """What later steps need of a finished one: its final structure and Fermi energy."""
        entry, stepdir = steps[step.name], workdir / STEPS_DIR / step.name
        ends = has_neb and step.kind in ("pw", "final")
        if ends or any(c.kind in ("scf", "calc", "variant") for c in workflow.children(step.name)):
            try:
                if calc is None:
                    raise RunError("no calculation")
                xml = xml_path_for(calc, stepdir)
                structures[step.name] = read_pw_xml(xml, pbc=calc.structure.pbc).structure
            except (OSError, PwguiError) as exc:
                entry.update(state="failed", error=f"Cannot read the final structure: {exc}")
        if wants_fermi and entry["state"] == "done" and step.kind in SELF_CONSISTENT:
            try:
                if calc is not None:
                    level = read_fermi(xml_path_for(calc, stepdir))
                    if level is not None:
                        fermi[step.name] = level
            except (OSError, PwguiError):
                pass  # the Wannier90 steps then say the Fermi energy is missing

    for step in workflow.steps:
        entry = steps[step.name]
        if entry["state"] == "done":  # a resumed workflow
            try:
                remember(step, render_step(workflow, step.name, structures, fermi).calculation)
            except PwguiError as exc:
                entry.update(state="failed", error=f"Cannot read the finished step: {exc}")
            continue
        if stop is None and (stopping or (workdir / CANCEL_FILE).exists()):
            # SIGTERM writes a cancel file (or records "cancelled"); SIGUSR1 records "timeout".
            stop = stopping[0] if stopping else "cancelled"
        if stop is not None:
            entry["state"] = stop
            continue
        sources = [step.parent, *step.needs] if step.parent is not None else [*step.needs]
        unneeded = next((e for n in sources if (e := steps.get(n, {})).get("unneeded")), None)
        if unneeded is not None:
            entry.update(state="skipped", unneeded=True, error=unneeded.get("error"))
            continue
        if step.parent is not None and steps[step.parent]["state"] != "done":
            entry["state"] = "skipped"
            entry["error"] = f"Not run: step {step.parent!r} did not finish."
            continue
        missing = [n for n in step.needs if steps.get(n, {}).get("state") != "done"]
        if missing:
            entry["state"] = "skipped"
            entry["error"] = f"Not run: step {missing[0]!r} did not finish."
            continue
        if step.options.get("wannier_compare") and steps.get("w90", {}).get("state") != "done":
            # the DFT bands at Wannier90's interpolation points need its output
            entry["state"] = "skipped"
            entry["error"] = "Not run: step 'w90' did not finish."
            continue
        stepdir = workdir / STEPS_DIR / step.name
        stepdir.mkdir(parents=True, exist_ok=True)
        job["current"] = step.name
        entry.update(state="running", started=now())
        write_job(workdir, job)
        try:
            rendered = render_step(workflow, step.name, structures, fermi, workdir / STEPS_DIR)
            if not rendered.ok or rendered.text is None:
                problems = [i.message for i in rendered.issues if i.level == "error"]
                raise RunError("; ".join(problems) or "no input could be written")
            if rendered.unneeded:
                entry.update(
                    state="skipped", unneeded=True, finished=now(), error=rendered.unneeded
                )
                write_job(workdir, job)
                continue
            if rendered.copy_from is not None and rendered.calculation is not None:
                # the step keeps its parent's outdir (relative to each step's directory)
                outdir = str(rendered.calculation.get("control", "outdir", DEFAULT_OUTDIR))
                copy_outdir(workdir / STEPS_DIR / rendered.copy_from / outdir, stepdir / outdir)
            if entry.get("resumed") and (rendered.links or has_nan(stepdir, step.program)):
                # EPW would take the stopped attempt's scratch for its own, Yambo a NaN database
                clear_step(stepdir)
            for source, name in rendered.links:
                link_file(workdir / STEPS_DIR / source, stepdir / name)
            for source, filename in rendered.copy_files:
                shutil.copy2(workdir / STEPS_DIR / source / filename, stepdir / filename)
            if entry.get("resumed"):
                for pattern in program_rules(step.program).fail_files:
                    for stale in stepdir.glob(pattern):  # or the step would look failed again
                        stale.unlink()
            if rendered.recovers is not None:
                phonon.clear_restart_files(stepdir / rendered.recovers)
            (stepdir / step.input_name).write_text(rendered.text)
            for filename, content in rendered.files:
                (stepdir / filename).write_text(content)
            if rendered.kpath is not None:
                (stepdir / KPATH_FILE).write_text(json.dumps(rendered.kpath.to_dict()) + "\n")
        except (OSError, PwguiError) as exc:
            entry.update(state="failed", finished=now(), error=f"Cannot prepare the step: {exc}")
            write_job(workdir, job)
            continue
        command = entry.get("command")
        if command is None:
            # Remote step: build the command here, on the compute node (M4 WP3, decision D7).
            try:
                from pwgui.core.remote.launcher import resolve_command
                from pwgui.core.run.local import spec_from_dict

                resolved = resolve_command(
                    job,
                    step.program,
                    step_spec(step, spec_from_dict(job)),
                    step.input_name,
                    step.arguments,
                )
            except RunError as exc:
                entry.update(state="failed", finished=now(), error=str(exc))
                write_job(workdir, job)
                continue
            command = [str(c) for c in resolved]
            entry["command"] = command
        stopped, returncode, start_error = execute(
            workdir,
            job,
            [str(c) for c in command],
            stepdir,
            stepdir / step.output_name,
            stepdir / step.error_name,
            stopping,
            deadline,
        )
        state: str
        if start_error is not None:
            state = "failed"
            entry["error"] = start_error
        else:
            state = stopped or final_state(
                stepdir, returncode, step.output_name, step.program, step.done_marker
            )
            if state == "done" and _scf_unconverged(
                rendered.calculation, stepdir / step.output_name
            ):
                state = "failed"
                entry["error"] = "The SCF did not converge."
            rules = program_rules(step.program)
            printed = tail_text(stepdir / step.output_name)
            if rules.build_mark and "JOB DONE" in printed and str(rules.done_marker) not in printed:
                entry["error"] = (
                    f"This {rules.file_name} was built without {code_of(step.program).title} and "
                    "ignored its input."
                )
        entry.update(state=state, returncode=returncode, finished=now())
        if stopped is not None:
            stop = stopped
        if state == "done":
            remember(step, rendered.calculation)
        write_job(workdir, job)
    states = {"done" if e.get("unneeded") else e["state"] for e in steps.values()}
    overall: JobState
    if stop == "cancelled":
        overall = "cancelled"
    elif stop == "timeout":
        overall = "timeout"
    elif states <= {"done"}:
        overall = "done"
    else:
        overall = "failed"
    job.update(state=overall, current=None, finished=now())
    write_job(workdir, job)
    return 0


__all__ = [
    "EARLIER_DIR",
    "STEPS_DIR",
    "WORKFLOW_FILE",
    "StepInfo",
    "StepState",
    "WorkflowCheck",
    "WorkflowJob",
    "attach_workflow",
    "check_workflow",
    "copy_outdir",
    "earlier_outputs",
    "plan_resume",
    "reset_record",
    "reset_step",
    "resume_workflow",
    "step_spec",
    "submit_workflow",
    "supervise_workflow",
]
