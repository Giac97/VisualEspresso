# SPDX-License-Identifier: GPL-3.0-or-later
"""Local job queue for the GUI: one pw.x run at a time, off the GUI thread.

A thin layer over :func:`pwgui.core.run.local.run_pw` and :func:`pwgui.core.qe.results.read_pw_xml`.
Jobs run sequentially (several MPI runs at once would oversubscribe the machine). Output lines and
state changes reach the GUI thread through queued signals.
"""

from __future__ import annotations

import datetime as _dt
import itertools
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from PySide6.QtCore import QObject, Signal

from pwgui.config import Config, default_runs_dir
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.qe.pw_out import Diagnosis, diagnose_run
from pwgui.core.qe.results import PwResults, read_pw_xml
from pwgui.core.run.local import RunResult, RunSpec, run_pw
from pwgui.errors import PwguiError
from pwgui.gui.workers import run_in_background

log = logging.getLogger("pwgui.jobs")

JobStatus = Literal["queued", "running", "done", "failed", "cancelled", "timeout", "error"]
FINAL: frozenset[str] = frozenset({"done", "failed", "cancelled", "timeout", "error"})
#: output lines kept per job in memory (the full output is in pw.out)
MAX_LINES = 5000


@dataclass(eq=False)
class Job:
    id: int
    name: str
    calc: PwCalculation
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
    cancel: threading.Event = field(default_factory=threading.Event)
    #: (project root, calculation id) when the job belongs to a project calculation
    project_calc: tuple[Path, str] | None = None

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


class JobManager(QObject):
    job_added = Signal(object)  # Job
    job_changed = Signal(object)  # Job
    job_output = Signal(object, str)  # Job, line

    def __init__(self, config: Config, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.config = config
        self.jobs: list[Job] = []
        self._ids = itertools.count(1)

    # ------------------------------------------------------------------ queue
    def submit(
        self,
        calc: PwCalculation,
        spec: RunSpec,
        name: str,
        workdir: Path | None = None,
        project_calc: tuple[Path, str] | None = None,
    ) -> Job:
        job_id = next(self._ids)
        job = Job(job_id, name, calc, spec, workdir or work_directory(name, job_id))
        job.project_calc = project_calc
        self.jobs.append(job)
        log.info("Job %d (%s) queued in %s", job.id, name, job.workdir)
        self.job_added.emit(job)
        self._start_next()
        return job

    def running(self) -> Job | None:
        return next((j for j in self.jobs if j.status == "running"), None)

    def active(self) -> list[Job]:
        return [j for j in self.jobs if not j.finished]

    def stop(self, job: Job) -> None:
        if job.status == "queued":
            job.status = "cancelled"
            job.message = "removed from the queue"
            self.job_changed.emit(job)
        elif job.status == "running":
            job.cancel.set()  # the worker terminates pw.x and reports "cancelled"

    def stop_all(self) -> None:
        for job in self.active():
            self.stop(job)

    def _start_next(self) -> None:
        if self.running() is not None:
            return
        job = next((j for j in self.jobs if j.status == "queued"), None)
        if job is None:
            return
        job.status = "running"
        job.started = _dt.datetime.now()
        job.start_monotonic = time.monotonic()
        self.job_changed.emit(job)
        config = self.config

        def work() -> tuple[RunResult, PwResults | None, str | None, list[Diagnosis]]:
            result = run_pw(
                job.calc,
                job.workdir,
                config,
                job.spec,
                on_line=lambda line: self.job_output.emit(job, line),
                cancel=job.cancel,
            )
            diagnoses = diagnose_run(result)
            if result.xml_path is None:
                return result, None, None, diagnoses
            try:
                results = read_pw_xml(
                    result.xml_path, pbc=job.calc.structure.pbc, pw_out=result.stdout_path
                )
            except PwguiError as exc:
                return result, None, str(exc), diagnoses
            return result, results, None, diagnoses

        run_in_background(
            work, lambda out: self._finished(job, *out), lambda exc: self._error(job, exc), self
        )

    def _finished(
        self,
        job: Job,
        result: RunResult,
        results: PwResults | None,
        xml_error: str | None,
        diagnoses: list[Diagnosis],
    ) -> None:
        job.run = result
        job.results = results
        job.diagnoses = diagnoses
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
        elif result.ok and xml_error:
            log.warning("Job %d: results not readable: %s", job.id, xml_error)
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
        for d in diagnoses:
            log.warning("Job %d: %s Fix: %s [%s]", job.id, d.message, d.suggestion, d.code)
        self.job_changed.emit(job)
        self._start_next()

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


__all__ = ["FINAL", "Job", "JobManager", "JobStatus", "work_directory"]
