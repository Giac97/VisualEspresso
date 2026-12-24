# SPDX-License-Identifier: GPL-3.0-or-later
"""Project store: ``<Name>.pwgui/`` with ``project.sqlite``, ``structures/<id>.json`` and
``calcs/<uuid>/`` (one work directory per calculation or workflow).

Structures are stored exactly (:meth:`Structure.to_dict`), keyed by content id, so adding the same
structure twice is a no-op. Calculations keep their input (:meth:`PwCalculation.to_dict`), status,
results summary and work directory.

A workflow (M2) is a row of ``workflows`` (its recipe, :meth:`Workflow.recipe`) and one
calculation per step, with ``workflow_id`` and ``step`` set. The root step's input is its
:class:`PwCalculation`; the other steps store their step (they are rendered at run time). The
workflow runs in ``calcs/<workflow uuid>/``, and each step's work directory is
``steps/<name>/`` there. Steps are deleted with their workflow, never alone.
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
import shutil
import sqlite3
import uuid as _uuid
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from pwgui import __version__
from pwgui.core.project.db import ProjectError, connect
from pwgui.core.qe.pseudos import PseudoInfo, PseudoLibrary
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.qe.pw_out import Diagnosis, diagnose_run
from pwgui.core.qe.results import PwResults
from pwgui.core.run.local import LocalJob, RunResult, RunSpec, check_job, spec_to_dict
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.model import SELF_CONSISTENT, Step, Workflow

if TYPE_CHECKING:
    from pwgui.core.run.workflow import WorkflowCheck, WorkflowJob

log = logging.getLogger(__name__)

PROJECT_SUFFIX = ".pwgui"
#: geometry changes below this (Å) are numerical noise, not a new structure
GEOMETRY_TOL_ANG = 1e-6
DB_NAME = "project.sqlite"
CalcStatus = Literal["draft", "queued", "running", "finished", "failed", "cancelled", "skipped"]
ACTIVE: tuple[CalcStatus, ...] = ("queued", "running")
#: a workflow step's state (the job file) → the status of its calculation, before it is recorded
_STEP_STATUS: dict[str, CalcStatus] = {
    "pending": "queued",
    "running": "running",
    "done": "finished",
    "failed": "failed",
    "timeout": "failed",
    "cancelled": "cancelled",
    "skipped": "skipped",
    "interrupted": "failed",
}
#: the workflow's job state → its status
_WORKFLOW_STATUS: dict[str, CalcStatus] = {
    "submitted": "running",
    "running": "running",
    "done": "finished",
    "failed": "failed",
    "timeout": "failed",
    "interrupted": "failed",
    "cancelled": "cancelled",
}


def _final_label(structure: Structure) -> str:
    label = structure.label or structure.formula
    return label if label.endswith(" (final)") else f"{label} (final)"


def _step_input(
    workflow: Workflow, step: Step, md5: Callable[[PseudoInfo], str] | None = None
) -> dict[str, Any]:
    """What is stored as a step's input: the root's calculation; for other steps the recipe's step,
    and the settings of those that are calculations of their own (their energies count)."""
    if step.parent is None:
        return workflow.root.to_dict(md5=md5)
    data: dict[str, Any] = {"step": step.to_dict()}
    if step.kind in SELF_CONSISTENT:
        planned = workflow.calculation_of(step.name).to_dict(md5=md5)
        data |= {k: planned[k] for k in ("parameters", "per_kind", "kpoints", "hubbard", "pseudos")}
    return data


def _checked_label(label: str) -> str:
    label = " ".join(label.split())
    if not label:
        raise ProjectError("A name cannot be empty.")
    return label


def _now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


@dataclass(frozen=True)
class StructureRecord:
    """A row of the structures table (the structure itself: :meth:`Project.get_structure`)."""

    id: str
    parent_id: str | None
    label: str
    formula: str
    nat: int
    created_at: str


@dataclass(frozen=True)
class CalculationRecord:
    """A calculation's metadata, status and results summary (``results_json``)."""

    id: str
    structure_id: str
    program: str
    label: str
    status: CalcStatus
    workdir: Path
    qe_version: str | None
    created_at: str
    finished_at: str | None
    results: dict[str, Any] | None
    submitted_at: str | None = None
    job: dict[str, Any] | None = None  # {"spec": RunSpec as JSON} for queued/submitted runs
    workflow_id: str | None = None  # set for the steps of a workflow
    step: str | None = None  # the step's name in its workflow
    batch_id: str | None = None  # set up together with others (workflow steps: see theirs)

    @property
    def energy_ev(self) -> float | None:
        value = (self.results or {}).get("energy_ev")
        return None if value is None else float(value)


@dataclass(frozen=True)
class WorkflowRecord:
    """A workflow's metadata and status. Its steps are calculations
    (:meth:`Project.workflow_steps`); its recipe is :meth:`Workflow.recipe`."""

    id: str
    structure_id: str
    label: str
    status: CalcStatus
    workdir: Path
    created_at: str
    submitted_at: str | None
    finished_at: str | None
    recipe: dict[str, Any]
    job: dict[str, Any] | None = None  # {"spec": RunSpec as JSON} once submitted
    batch_id: str | None = None

    @property
    def step_names(self) -> list[str]:
        return [str(s["name"]) for s in self.recipe.get("steps", [])]


@dataclass(frozen=True)
class BatchRecord:
    """Calculations and workflows set up together (:mod:`pwgui.core.batch`); they are
    independent runs (:meth:`Project.batch_members`)."""

    id: str
    name: str
    created_at: str


@dataclass(frozen=True)
class DiagramRecord:
    """A stored phase diagram: its spec (:class:`~pwgui.core.thermo.phases.PhaseDiagramSpec`)."""

    id: str
    name: str
    spec: dict[str, Any]
    created_at: str


def results_to_dict(
    run: RunResult, results: PwResults | None, diagnoses: Sequence[Diagnosis] = ()
) -> dict[str, Any]:
    """JSON summary of a run (what the project keeps; the full output stays in the workdir)."""
    data: dict[str, Any] = {
        "run_status": run.status,
        "summary": run.summary(),
        "returncode": run.returncode,
        "elapsed_s": round(run.elapsed_s, 3),
        "command": list(run.command),
        "diagnoses": [
            {"code": d.code, "message": d.message, "suggestion": d.suggestion} for d in diagnoses
        ],
    }
    if results is not None:
        data.update(results.to_dict())
    return data


@dataclass(frozen=True)
class DeletionPlan:
    """What :meth:`Project.delete` removes, computed by :meth:`Project.plan_deletion` (the GUI
    shows it before asking)."""

    calculations: tuple[CalculationRecord, ...]  # workflow steps included
    structures: tuple[StructureRecord, ...]  # children before their parents
    #: final structures of deleted calculations that stay, with the reason
    kept: tuple[tuple[StructureRecord, str], ...] = ()
    workflows: tuple[WorkflowRecord, ...] = ()

    @property
    def empty(self) -> bool:
        return not self.calculations and not self.structures and not self.workflows

    def summary(self) -> str:
        """ "2 calculations (their work directories) and 1 structure" style text."""
        parts = []
        n_wf = len(self.workflows)
        if n_wf:
            n_steps = sum(1 for c in self.calculations if c.workflow_id is not None)
            parts.append(
                f"{n_wf} workflow{'s' if n_wf != 1 else ''} (with {n_steps} "
                f"step{'s' if n_steps != 1 else ''} and "
                f"{'their work directories' if n_wf != 1 else 'its work directory'})"
            )
        n_calc = sum(1 for c in self.calculations if c.workflow_id is None)
        n_struct = len(self.structures)
        if n_calc:
            parts.append(
                f"{n_calc} calculation{'s' if n_calc != 1 else ''} (with "
                f"{'their work directories' if n_calc != 1 else 'its work directory'})"
            )
        if n_struct:
            parts.append(f"{n_struct} structure{'s' if n_struct != 1 else ''}")
        return " and ".join(parts) or "nothing"


@dataclass(frozen=True)
class JobSync:
    """What :meth:`Project.sync_jobs` found."""

    recorded: list[str]  # finished while nobody watched: results stored now
    running: list[tuple[CalculationRecord, LocalJob]]
    queued: list[CalculationRecord]  # waiting for a GUI queue (start them again)
    lost: list[str]  # marked running, but no job in the work directory
    #: workflows (ids) that finished while nobody watched: their steps are recorded now
    workflows_recorded: list[str] = field(default_factory=list)
    workflows_running: list[tuple[WorkflowRecord, WorkflowJob]] = field(default_factory=list)
    workflows_lost: list[str] = field(default_factory=list)


class Project:
    """An open project. Use as a context manager or call :meth:`close`."""

    def __init__(self, root: Path, conn: sqlite3.Connection) -> None:
        self.root = root
        self._conn = conn

    # ------------------------------------------------------------------ lifecycle
    @classmethod
    def create(cls, path: str | Path, name: str | None = None) -> Project:
        """Create ``path`` (``.pwgui`` is appended if missing). Refuses an existing non-empty
        directory."""
        root = Path(path)
        if root.suffix != PROJECT_SUFFIX:
            root = root.with_name(root.name + PROJECT_SUFFIX)
        if root.exists() and (not root.is_dir() or any(root.iterdir())):
            raise ProjectError(f"{root} already exists. Open it, or choose another name.")
        try:
            (root / "structures").mkdir(parents=True, exist_ok=True)
            (root / "calcs").mkdir(exist_ok=True)
        except OSError as exc:
            raise ProjectError(f"Cannot create {root}: {exc.strerror or exc}.") from exc
        conn = connect(root / DB_NAME)
        with conn:
            conn.executemany(
                "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                [
                    ("name", name or root.stem),
                    ("created_at", _now()),
                    ("created_by", f"PWGui {__version__}"),
                ],
            )
        return cls(root, conn)

    @classmethod
    def open(cls, path: str | Path) -> Project:
        """Open an existing project (``<Name>.pwgui`` or its ``project.sqlite``)."""
        root = Path(path)
        if root.name == DB_NAME:
            root = root.parent
        if not (root / DB_NAME).is_file():
            raise ProjectError(f"{root} is not a PWGui project (no {DB_NAME}).")
        project = cls(root, connect(root / DB_NAME))
        (root / "structures").mkdir(exist_ok=True)
        (root / "calcs").mkdir(exist_ok=True)
        return project

    @classmethod
    def open_or_create(cls, path: str | Path) -> Project:
        """Open ``path`` or ``path.pwgui`` if it is a project, else create ``path``."""
        root = Path(path)
        candidates = [root, root.with_name(root.name + PROJECT_SUFFIX)]
        for candidate in candidates:
            if (candidate / DB_NAME).is_file():
                return cls.open(candidate)
        return cls.create(root)

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> Project:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    @property
    def name(self) -> str:
        row = self._conn.execute("SELECT value FROM meta WHERE key = 'name'").fetchone()
        return str(row[0]) if row else self.root.stem

    # ------------------------------------------------------------------ structures
    def _structure_path(self, structure_id: str) -> Path:
        return self.root / "structures" / f"{structure_id}.json"

    def add_structure(self, structure: Structure) -> str:
        """Store a structure (idempotent by content id) and return its id."""
        sid = structure.id
        if self.has_structure(sid):
            return sid
        path = self._structure_path(sid)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(structure.to_dict()) + "\n")
        tmp.replace(path)
        parent = structure.provenance.get("parent")
        parent_id = parent if isinstance(parent, str) and self.has_structure(parent) else None
        with self._conn:
            self._conn.execute(
                "INSERT INTO structures (id, parent_id, label, formula, nat, created_at, "
                "provenance_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    sid,
                    parent_id,
                    structure.label,
                    structure.formula,
                    structure.nat,
                    _now(),
                    json.dumps(structure.to_dict()["provenance"]),
                ),
            )
        return sid

    def rename_structure(self, structure_id: str, label: str) -> None:
        """Change a structure's label (its id, a content hash, stays)."""
        label = _checked_label(label)
        structure = self.get_structure(structure_id)
        data = structure.to_dict()
        data["label"] = label
        path = self._structure_path(structure_id)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data) + "\n")
        tmp.replace(path)
        with self._conn:
            self._conn.execute(
                "UPDATE structures SET label = ? WHERE id = ?", (label, structure_id)
            )

    def has_structure(self, structure_id: str) -> bool:
        row = self._conn.execute("SELECT 1 FROM structures WHERE id = ?", (structure_id,))
        return row.fetchone() is not None

    def get_structure(self, structure_id: str) -> Structure:
        if not self.has_structure(structure_id):
            raise ProjectError(f"No structure {structure_id[:12]} in project {self.name}.")
        try:
            data = json.loads(self._structure_path(structure_id).read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise ProjectError(
                f"Structure file of {structure_id[:12]} is missing or damaged ({exc})."
            ) from None
        return Structure.from_dict(data)

    def list_structures(self) -> list[StructureRecord]:
        rows = self._conn.execute(
            "SELECT id, parent_id, label, formula, nat, created_at FROM structures "
            "ORDER BY created_at, rowid"
        )
        return [
            StructureRecord(r["id"], r["parent_id"], r["label"] or "", r["formula"], r["nat"],
                            r["created_at"])
            for r in rows
        ]  # fmt: skip

    # ------------------------------------------------------------------ calculations
    def add_calculation(
        self,
        calc: PwCalculation,
        label: str = "",
        md5: Callable[[PseudoInfo], str] | None = None,
    ) -> str:
        """Store a calculation as a draft (its structure too) and return its uuid. Its work
        directory is :meth:`calc_dir`."""
        self.add_structure(calc.structure)
        calc_id = str(_uuid.uuid4())
        workdir = self.calc_dir(calc_id)
        workdir.mkdir(parents=True, exist_ok=True)
        with self._conn:
            self._conn.execute(
                "INSERT INTO calculations (id, structure_id, program, label, status, input_json, "
                "workdir, qe_version, created_at) VALUES (?, ?, 'pw.x', ?, 'draft', ?, ?, ?, ?)",
                (
                    calc_id,
                    calc.structure.id,
                    label or calc.structure.label or calc.structure.formula,
                    json.dumps(calc.to_dict(md5=md5)),
                    str(workdir.relative_to(self.root)),
                    calc.schema.qe_version,
                    _now(),
                ),
            )
        return calc_id

    def calc_dir(self, calc_id: str) -> Path:
        return self.root / "calcs" / calc_id

    def rename_calculation(self, calc_id: str, label: str) -> None:
        label = _checked_label(label)
        with self._conn:
            cur = self._conn.execute(
                "UPDATE calculations SET label = ? WHERE id = ?", (label, calc_id)
            )
        if cur.rowcount == 0:
            raise ProjectError(f"No calculation {calc_id} in project {self.name}.")

    # ------------------------------------------------------------------ deletion
    def _produced_by(self) -> dict[str, str]:
        """Structure id → the calculation whose result it is (provenance ``calculation``)."""
        out: dict[str, str] = {}
        for row in self._conn.execute("SELECT id, provenance_json FROM structures"):
            try:
                calc = json.loads(row["provenance_json"] or "{}").get("calculation")
            except (json.JSONDecodeError, AttributeError):
                continue
            if isinstance(calc, str):
                out[row["id"]] = calc
        return out

    def plan_deletion(
        self,
        calc_ids: Sequence[str] = (),
        structure_ids: Sequence[str] = (),
        workflow_ids: Sequence[str] = (),
    ) -> DeletionPlan:
        """What deleting these calculations, structures and workflows removes.

        A structure goes with its derived structures and every calculation and workflow of any
        of them. A calculation goes with its final structure, unless that structure is still
        used elsewhere (by a calculation or a derived structure that stays). A workflow step
        goes with its whole workflow. Calculations and workflows that are queued or running
        cannot be deleted: cancel them first."""
        structures = {r.id: r for r in self.list_structures()}
        calcs = {c.id: c for c in self.list_calculations()}
        workflows = {w.id: w for w in self.list_workflows()}
        for cid in calc_ids:
            if cid not in calcs:
                raise ProjectError(f"No calculation {cid} in project {self.name}.")
        for sid in structure_ids:
            if sid not in structures:
                raise ProjectError(f"No structure {sid[:12]} in project {self.name}.")
        for wid in workflow_ids:
            if wid not in workflows:
                raise ProjectError(f"No workflow {wid} in project {self.name}.")
        children: dict[str, list[str]] = {}
        for r in structures.values():
            if r.parent_id:
                children.setdefault(r.parent_id, []).append(r.id)
        produced = self._produced_by()
        gone_s: set[str] = set()
        gone_c: set[str] = set(calc_ids)
        gone_w: set[str] = set(workflow_ids)
        todo = list(structure_ids)
        kept: dict[str, str] = {}
        while True:
            while todo:  # a structure takes its derived structures and their calculations
                sid = todo.pop()
                if sid in gone_s:
                    continue
                gone_s.add(sid)
                todo.extend(children.get(sid, []))
                gone_c.update(c.id for c in calcs.values() if c.structure_id == sid)
                gone_w.update(w.id for w in workflows.values() if w.structure_id == sid)
            # a step takes its workflow, and a workflow all its steps
            gone_w.update(calcs[c].workflow_id or "" for c in gone_c)
            gone_w.discard("")
            gone_c.update(c.id for c in calcs.values() if c.workflow_id in gone_w)
            for cid in sorted(gone_c):  # a calculation takes its final structure if unused
                final = (calcs[cid].results or {}).get("final_structure_id")
                if (
                    not isinstance(final, str)
                    or final in gone_s
                    or final not in structures
                    or final == calcs[cid].structure_id
                    or produced.get(final) != cid
                ):
                    continue
                users = [
                    c.label or c.id[:8]
                    for c in calcs.values()
                    if c.id not in gone_c
                    and (
                        c.structure_id == final
                        or (c.results or {}).get("final_structure_id") == final
                    )
                ]
                derived = [s for s in children.get(final, []) if s not in gone_s]
                if users:
                    kept[final] = f"used by {', '.join(users)}"
                elif derived:
                    kept[final] = "other structures derive from it"
                else:
                    kept.pop(final, None)
                    todo.append(final)
            if not todo:
                break
        active_w = [workflows[w] for w in sorted(gone_w) if workflows[w].status in ACTIVE]
        if active_w:
            names = ", ".join(w.label for w in active_w)
            raise ProjectError(
                f"Cannot delete the workflow {names}: it is queued or running. Cancel it first."
            )
        active = [calcs[c] for c in sorted(gone_c) if calcs[c].status in ACTIVE]
        if active:
            names = ", ".join(c.label for c in active)
            raise ProjectError(
                f"Cannot delete {names}: {'its run is' if len(active) == 1 else 'their runs are'}"
                " queued or running. Cancel it in the Jobs panel first."
            )
        order = [r for r in structures.values() if r.id in gone_s]
        depth = {r.id: self._depth(r.id, structures) for r in order}
        order.sort(key=lambda r: -depth[r.id])  # children first (parent_id references)
        return DeletionPlan(
            tuple(c for c in calcs.values() if c.id in gone_c),
            tuple(order),
            tuple((structures[sid], why) for sid, why in kept.items() if sid not in gone_s),
            tuple(w for w in workflows.values() if w.id in gone_w),
        )

    @staticmethod
    def _depth(sid: str, structures: dict[str, StructureRecord]) -> int:
        depth, seen = 0, set()
        while (parent := structures[sid].parent_id) and parent in structures and sid not in seen:
            seen.add(sid)
            sid, depth = parent, depth + 1
        return depth

    def delete(
        self,
        calc_ids: Sequence[str] = (),
        structure_ids: Sequence[str] = (),
        workflow_ids: Sequence[str] = (),
    ) -> DeletionPlan:
        """Delete what :meth:`plan_deletion` lists: database rows first (one transaction),
        then the work directories of calculations and workflows (``calcs/<uuid>`` only, never
        anything else) and the structure files. Returns the plan that was carried out."""
        plan = self.plan_deletion(calc_ids, structure_ids, workflow_ids)
        with self._conn:
            for c in plan.calculations:
                self._conn.execute("DELETE FROM calculations WHERE id = ?", (c.id,))
            for w in plan.workflows:
                self._conn.execute("DELETE FROM workflows WHERE id = ?", (w.id,))
            for r in plan.structures:
                self._conn.execute("DELETE FROM structures WHERE id = ?", (r.id,))
            batches = {c.batch_id for c in plan.calculations}
            batches |= {w.batch_id for w in plan.workflows}
            for batch_id in batches - {None}:
                self._conn.execute(  # the last member takes its batch with it
                    "DELETE FROM batches WHERE id = ?1 AND NOT EXISTS "
                    "(SELECT 1 FROM calculations WHERE batch_id = ?1) AND NOT EXISTS "
                    "(SELECT 1 FROM workflows WHERE batch_id = ?1)",
                    (batch_id,),
                )
        calcs_root = (self.root / "calcs").resolve()
        owners: list[tuple[str, Path]] = [
            (c.id, c.workdir) for c in plan.calculations if c.workflow_id is None
        ]
        owners += [(w.id, w.workdir) for w in plan.workflows]
        for owner, path in owners:
            workdir = path.resolve()
            if workdir.parent != calcs_root or workdir.name != owner:
                log.warning("Not removing %s: not a work directory of this project", workdir)
                continue
            shutil.rmtree(workdir, ignore_errors=True)
        for r in plan.structures:
            self._structure_path(r.id).unlink(missing_ok=True)
        return plan

    def set_status(self, calc_id: str, status: CalcStatus) -> None:
        with self._conn:
            cur = self._conn.execute(
                "UPDATE calculations SET status = ? WHERE id = ?", (status, calc_id)
            )
        if cur.rowcount == 0:
            raise ProjectError(f"No calculation {calc_id} in project {self.name}.")

    def mark_submitted(
        self, calc_id: str, spec: RunSpec, status: Literal["queued", "running"]
    ) -> None:
        """A run of the calculation is queued (waiting in the GUI's queue) or running (handed
        to a supervisor in :meth:`calc_dir`). The run spec is kept, so a queued run can be
        started again after a restart."""
        with self._conn:
            cur = self._conn.execute(
                "UPDATE calculations SET status = ?, submitted_at = COALESCE(submitted_at, ?), "
                "job_json = ? WHERE id = ?",
                (status, _now(), json.dumps({"spec": spec_to_dict(spec)}), calc_id),
            )
        if cur.rowcount == 0:
            raise ProjectError(f"No calculation {calc_id} in project {self.name}.")

    def active_calculations(self) -> list[CalculationRecord]:
        """Calculations (not workflow steps) whose run is queued or running, in creation
        order. Workflows: :meth:`active_workflows`."""
        rows = self._conn.execute(
            "SELECT * FROM calculations WHERE status IN ('queued', 'running') "
            "AND workflow_id IS NULL ORDER BY created_at, rowid"
        )
        return [self._record(r) for r in rows]

    def record_lost(self, calc_id: str) -> None:
        """A calculation marked running whose work directory has no job (e.g. a run of an older
        PWGui that did not survive): failed, with a note."""
        data = {"run_status": "failed", "summary": "the run was lost (no job in its directory)"}
        with self._conn:
            self._conn.execute(
                "UPDATE calculations SET status = 'failed', results_json = ?, finished_at = ? "
                "WHERE id = ?",
                (json.dumps(data), _now(), calc_id),
            )

    def sync_jobs(self) -> JobSync:
        """Bring running calculations up to date with their detached jobs: finished ones are
        recorded (results, diagnoses, final structure), lost ones fail. Blocking file I/O."""
        recorded, lost = [], []
        running: list[tuple[CalculationRecord, LocalJob]] = []
        queued: list[CalculationRecord] = []
        for record in self.active_calculations():
            if record.status == "queued":
                queued.append(record)
                continue
            pbc = self.get_structure(record.structure_id).pbc
            job, outcome = check_job(record.workdir, pbc)
            if job is None:
                self.record_lost(record.id)
                lost.append(record.id)
            elif outcome is not None:
                self.record_result(record.id, outcome.run, outcome.results, outcome.diagnoses)
                recorded.append(record.id)
            else:
                running.append((record, job))
        sync = JobSync(recorded, running, queued, lost)
        for wf in self.active_workflows():
            self._sync_workflow(wf, sync)
        return sync

    def _sync_workflow(self, wf: WorkflowRecord, sync: JobSync) -> None:
        from pwgui.core.run.workflow import check_workflow

        if wf.status == "queued":
            return
        pbc = self.get_structure(wf.structure_id).pbc
        job, check = check_workflow(wf.workdir, pbc, self.recorded_steps(wf.id))
        if job is None or check is None:
            self.record_workflow_lost(wf.id)
            sync.workflows_lost.append(wf.id)
            return
        self.record_workflow(wf.id, check)
        if job.finished:
            sync.workflows_recorded.append(wf.id)
        else:
            sync.workflows_running.append((self.get_workflow(wf.id), job))

    def record_result(
        self,
        calc_id: str,
        run: RunResult,
        results: PwResults | None,
        diagnoses: Sequence[Diagnosis] | None = None,
        final_structure: bool = True,
        start: str | None = None,
        analysis: Mapping[str, Any] | None = None,
        analysis_error: str | None = None,
    ) -> None:
        """Store the outcome of a run. The final structure (if any, and if ``final_structure``)
        is added as a child of the input structure, or of ``start``, the structure the run started
        from (a step below a relaxation). ``diagnoses`` default to
        :func:`~pwgui.core.qe.pw_out.diagnose_run`."""
        record = self.get_calculation(calc_id)
        if diagnoses is None:
            diagnoses = diagnose_run(run)
        data = results_to_dict(run, results, diagnoses)
        if analysis is not None:  # a workflow step's summary (gap, work function, …)
            data["electronic"] = dict(analysis)
        if analysis_error is not None:
            data["analysis_error"] = analysis_error
        original = self.get_structure(start or record.structure_id)
        if results is not None and results.structure.nat != original.nat:
            data["note"] = (
                f"the results have {results.structure.nat} atoms but the input structure has "
                f"{original.nat} atoms; the final structure was not stored"
            )
        elif results is not None and final_structure:
            final = results.structure
            final = Structure(
                cell=final.cell,
                positions=final.positions,
                numbers=final.numbers,
                pbc=original.pbc,
                kinds=final.kinds,
                fixed=original.fixed,
                label=_final_label(original),
                provenance={"parent": original.id, "op": "pw.x result", "calculation": calc_id},
            )
            moved = not (
                np.allclose(final.cell, original.cell, atol=GEOMETRY_TOL_ANG, rtol=0)
                and np.allclose(final.positions, original.positions, atol=GEOMETRY_TOL_ANG, rtol=0)
            )
            # an SCF returns the input geometry (up to the bohr ↔ Å round trip): no new structure
            data["final_structure_id"] = self.add_structure(final) if moved else original.id
        if run.ok and (results is None or results.converged):
            status: CalcStatus = "finished"
        elif run.status == "cancelled":
            status = "cancelled"
        else:
            status = "failed"
        with self._conn:
            self._conn.execute(
                "UPDATE calculations SET status = ?, results_json = ?, finished_at = ?, "
                "qe_version = COALESCE(?, qe_version) WHERE id = ?",
                (status, json.dumps(data), _now(), data.get("qe_version"), calc_id),
            )

    def _record(self, row: sqlite3.Row) -> CalculationRecord:
        return CalculationRecord(
            id=row["id"],
            structure_id=row["structure_id"],
            program=row["program"],
            label=row["label"] or "",
            status=row["status"],
            workdir=self.root / row["workdir"],
            qe_version=row["qe_version"],
            created_at=row["created_at"],
            finished_at=row["finished_at"],
            results=json.loads(row["results_json"]) if row["results_json"] else None,
            submitted_at=row["submitted_at"],
            job=json.loads(row["job_json"]) if row["job_json"] else None,
            workflow_id=row["workflow_id"],
            step=row["step"],
            batch_id=row["batch_id"],
        )

    def get_calculation(self, calc_id: str) -> CalculationRecord:
        row = self._conn.execute("SELECT * FROM calculations WHERE id = ?", (calc_id,)).fetchone()
        if row is None:
            raise ProjectError(f"No calculation {calc_id} in project {self.name}.")
        return self._record(row)

    def list_calculations(self, structure_id: str | None = None) -> list[CalculationRecord]:
        if structure_id is None:
            rows = self._conn.execute("SELECT * FROM calculations ORDER BY created_at, rowid")
        else:
            rows = self._conn.execute(
                "SELECT * FROM calculations WHERE structure_id = ? ORDER BY created_at, rowid",
                (structure_id,),
            )
        return [self._record(r) for r in rows]

    def calculation_input(self, calc_id: str) -> dict[str, Any]:
        """The stored input (:meth:`PwCalculation.to_dict`), without loading pseudopotentials."""
        row = self._conn.execute(
            "SELECT input_json FROM calculations WHERE id = ?", (calc_id,)
        ).fetchone()
        if row is None:
            raise ProjectError(f"No calculation {calc_id} in project {self.name}.")
        data: dict[str, Any] = json.loads(row["input_json"])
        return data

    def find_calculation(self, prefix: str) -> CalculationRecord:
        """The calculation whose id starts with ``prefix`` (as printed by ``project show``)."""
        matches = [c for c in self.list_calculations() if c.id.startswith(prefix)]
        if len(matches) != 1:
            what = "No" if not matches else "More than one"
            raise ProjectError(
                f"{what} calculation in project {self.name} starts with {prefix!r}; "
                "`pwgui project show` lists them."
            )
        return matches[0]

    def resolve(self, prefix: str) -> tuple[Literal["calculation", "structure", "workflow"], str]:
        """The calculation, structure or workflow whose id starts with ``prefix`` (as
        ``project show`` prints them)."""
        prefix = prefix.strip()
        calcs = [c.id for c in self.list_calculations() if prefix and c.id.startswith(prefix)]
        structs = [r.id for r in self.list_structures() if prefix and r.id.startswith(prefix)]
        flows = [w.id for w in self.list_workflows() if prefix and w.id.startswith(prefix)]
        if len(calcs) + len(structs) + len(flows) != 1:
            what = "Nothing" if not (calcs or structs or flows) else "More than one item"
            raise ProjectError(
                f"{what} in project {self.name} starts with {prefix!r}; "
                "`pwgui project show` lists the ids."
            )
        if calcs:
            return "calculation", calcs[0]
        return ("structure", structs[0]) if structs else ("workflow", flows[0])

    def load_calculation(self, calc_id: str, library: PseudoLibrary) -> PwCalculation:
        """Rebuild the stored input (pseudopotentials from ``library``, md5-checked)."""
        row = self._conn.execute(
            "SELECT input_json, structure_id, step FROM calculations WHERE id = ?", (calc_id,)
        ).fetchone()
        if row is None:
            raise ProjectError(f"No calculation {calc_id} in project {self.name}.")
        data = json.loads(row["input_json"])
        if "step" in data:
            raise ProjectError(
                f"Step {row['step']!r} of a workflow has no input of its own until it runs: "
                f"its input is in {self.get_calculation(calc_id).workdir}."
            )
        structure = self.get_structure(row["structure_id"])
        return PwCalculation.from_dict(data, structure, library)

    # ------------------------------------------------------------------ workflows
    def workflow_dir(self, workflow_id: str) -> Path:
        return self.root / "calcs" / workflow_id

    def add_workflow(
        self,
        workflow: Workflow,
        label: str = "",
        md5: Callable[[PseudoInfo], str] | None = None,
    ) -> str:
        """Store a workflow as a draft, with one calculation per step, and return its uuid. It
        runs in :meth:`workflow_dir`, each step in ``steps/<name>/`` there."""
        from pwgui.core.run.workflow import STEPS_DIR

        root = workflow.root
        self.add_structure(root.structure)
        ends = {
            s.name: self.add_structure(Structure.from_dict(s.options["structure"]))
            for s in workflow.steps
            if s.kind == "final"
        }
        wf_id = str(_uuid.uuid4())
        workdir = self.workflow_dir(wf_id)
        workdir.mkdir(parents=True, exist_ok=True)
        label = label or workflow.name or root.structure.label or root.structure.formula
        now = _now()
        with self._conn:
            self._conn.execute(
                "INSERT INTO workflows (id, structure_id, label, status, recipe_json, workdir, "
                "created_at) VALUES (?, ?, ?, 'draft', ?, ?, ?)",
                (
                    wf_id,
                    root.structure.id,
                    label,
                    json.dumps(workflow.recipe()),
                    str(workdir.relative_to(self.root)),
                    now,
                ),
            )
            for step in workflow.steps:
                structure_id = root.structure.id
                if step.kind == "final":  # the other end of a transition-state search
                    structure_id = ends[step.name]
                # the root's input is known; the other steps are rendered when they run
                data = _step_input(workflow, step, md5)
                self._conn.execute(
                    "INSERT INTO calculations (id, structure_id, program, label, status, "
                    "input_json, workdir, qe_version, created_at, workflow_id, step) "
                    "VALUES (?, ?, ?, ?, 'draft', ?, ?, ?, ?, ?, ?)",
                    (
                        str(_uuid.uuid4()),
                        structure_id,
                        step.program,
                        _step_label(label, step.name),
                        json.dumps(data),
                        str((workdir / STEPS_DIR / step.name).relative_to(self.root)),
                        root.schema.qe_version,
                        now,
                        wf_id,
                        step.name,
                    ),
                )
        return wf_id

    def _workflow(self, row: sqlite3.Row) -> WorkflowRecord:
        return WorkflowRecord(
            id=row["id"],
            structure_id=row["structure_id"],
            label=row["label"] or "",
            status=row["status"],
            workdir=self.root / row["workdir"],
            created_at=row["created_at"],
            submitted_at=row["submitted_at"],
            finished_at=row["finished_at"],
            recipe=json.loads(row["recipe_json"]),
            job=json.loads(row["job_json"]) if row["job_json"] else None,
            batch_id=row["batch_id"],
        )

    def get_workflow(self, workflow_id: str) -> WorkflowRecord:
        row = self._conn.execute("SELECT * FROM workflows WHERE id = ?", (workflow_id,)).fetchone()
        if row is None:
            raise ProjectError(f"No workflow {workflow_id} in project {self.name}.")
        return self._workflow(row)

    def list_workflows(self, structure_id: str | None = None) -> list[WorkflowRecord]:
        if structure_id is None:
            rows = self._conn.execute("SELECT * FROM workflows ORDER BY created_at, rowid")
        else:
            rows = self._conn.execute(
                "SELECT * FROM workflows WHERE structure_id = ? ORDER BY created_at, rowid",
                (structure_id,),
            )
        return [self._workflow(r) for r in rows]

    def active_workflows(self) -> list[WorkflowRecord]:
        """Workflows that are queued or running, in creation order."""
        rows = self._conn.execute(
            "SELECT * FROM workflows WHERE status IN ('queued', 'running') "
            "ORDER BY created_at, rowid"
        )
        return [self._workflow(r) for r in rows]

    def find_workflow(self, prefix: str) -> WorkflowRecord:
        """The workflow whose id starts with ``prefix`` (as printed by ``project show``)."""
        matches = [w for w in self.list_workflows() if prefix and w.id.startswith(prefix)]
        if len(matches) != 1:
            what = "No" if not matches else "More than one"
            raise ProjectError(
                f"{what} workflow in project {self.name} starts with {prefix!r}; "
                "`pwgui project show` lists them."
            )
        return matches[0]

    def workflow_steps(self, workflow_id: str) -> list[CalculationRecord]:
        """The workflow's steps, in run order."""
        order = {name: i for i, name in enumerate(self.get_workflow(workflow_id).step_names)}
        rows = self._conn.execute(
            "SELECT * FROM calculations WHERE workflow_id = ?", (workflow_id,)
        )
        return sorted((self._record(r) for r in rows), key=lambda c: order.get(c.step or "", 0))

    def load_workflow(self, workflow_id: str, library: PseudoLibrary) -> Workflow:
        """Rebuild the workflow (its root's pseudopotentials from ``library``, md5-checked)."""
        record = self.get_workflow(workflow_id)
        root = self.workflow_steps(workflow_id)[0]
        return Workflow.from_recipe(record.recipe, self.load_calculation(root.id, library))

    def rename_workflow(self, workflow_id: str, label: str) -> None:
        """Rename a workflow; its steps are named after it."""
        label = _checked_label(label)
        with self._conn:
            cur = self._conn.execute(
                "UPDATE workflows SET label = ? WHERE id = ?", (label, workflow_id)
            )
            if cur.rowcount == 0:
                raise ProjectError(f"No workflow {workflow_id} in project {self.name}.")
            for row in self._conn.execute(
                "SELECT id, step FROM calculations WHERE workflow_id = ?", (workflow_id,)
            ).fetchall():
                self._conn.execute(
                    "UPDATE calculations SET label = ? WHERE id = ?",
                    (_step_label(label, row["step"]), row["id"]),
                )

    def mark_workflow_submitted(
        self,
        workflow_id: str,
        spec: RunSpec,
        status: Literal["queued", "running"],
        *,
        keep: Collection[str] = (),
    ) -> None:
        """The workflow is queued or running (handed to a supervisor in its directory); its
        steps are queued until they start, except those to ``keep`` (finished before the
        workflow is resumed)."""
        now = _now()
        job = {**(self.get_workflow(workflow_id).job or {}), "spec": spec_to_dict(spec)}
        with self._conn:
            cur = self._conn.execute(
                "UPDATE workflows SET status = ?, submitted_at = COALESCE(submitted_at, ?), "
                "finished_at = NULL, job_json = ? WHERE id = ?",
                (status, now, json.dumps(job), workflow_id),
            )
            if cur.rowcount == 0:
                raise ProjectError(f"No workflow {workflow_id} in project {self.name}.")
            self._conn.execute(
                "UPDATE calculations SET status = 'queued', submitted_at = ?, "
                "results_json = NULL, finished_at = NULL WHERE workflow_id = ?"
                f" AND step NOT IN ({', '.join('?' * len(keep))})",
                (now, workflow_id, *keep),
            )

    def record_retry(self, workflow_id: str, workflow: Workflow, retry: Mapping[str, Any]) -> None:
        """The workflow runs again with other settings (core.run.retry): its recipe and its steps
        become those of ``workflow``, and ``retry`` (``RetryPlan.record()``) joins its history.
        Steps it no longer has leave the project; their files stay."""
        from pwgui.core.run.workflow import STEPS_DIR

        record = self.get_workflow(workflow_id)
        rows = {c.step: c for c in self.workflow_steps(workflow_id)}
        ends = {
            s.name: self.add_structure(Structure.from_dict(s.options["structure"]))
            for s in workflow.steps
            if s.kind == "final"
        }
        job = dict(record.job or {})
        job["retries"] = [*job.get("retries", []), {"time": _now(), **retry}]
        names = {s.name for s in workflow.steps}
        with self._conn:
            self._conn.execute(
                "UPDATE workflows SET recipe_json = ?, job_json = ? WHERE id = ?",
                (json.dumps(workflow.recipe()), json.dumps(job), workflow_id),
            )
            for name, row in rows.items():
                if name not in names:
                    self._conn.execute("DELETE FROM calculations WHERE id = ?", (row.id,))
            for step in workflow.steps:
                root = workflow.root
                data = _step_input(workflow, step)
                structure_id = ends.get(step.name, root.structure.id)
                if step.name in rows:
                    self._conn.execute(
                        "UPDATE calculations SET input_json = ?, structure_id = ? WHERE id = ?",
                        (json.dumps(data), structure_id, rows[step.name].id),
                    )
                    continue
                self._conn.execute(
                    "INSERT INTO calculations (id, structure_id, program, label, status, "
                    "input_json, workdir, qe_version, created_at, workflow_id, step) "
                    "VALUES (?, ?, ?, ?, 'draft', ?, ?, ?, ?, ?, ?)",
                    (
                        str(_uuid.uuid4()),
                        structure_id,
                        step.program,
                        _step_label(record.label, step.name),
                        json.dumps(data),
                        str((record.workdir / STEPS_DIR / step.name).relative_to(self.root)),
                        root.schema.qe_version,
                        _now(),
                        workflow_id,
                        step.name,
                    ),
                )

    def set_workflow_status(self, workflow_id: str, status: CalcStatus) -> None:
        """Set a workflow's status; steps that had not finished share a final one."""
        final = status not in ACTIVE and status != "draft"
        with self._conn:
            cur = self._conn.execute(
                "UPDATE workflows SET status = ?, finished_at = ? WHERE id = ?",
                (status, _now() if final else None, workflow_id),
            )
            if cur.rowcount == 0:
                raise ProjectError(f"No workflow {workflow_id} in project {self.name}.")
            if final:
                self._conn.execute(
                    "UPDATE calculations SET status = ? WHERE workflow_id = ? "
                    "AND status IN ('queued', 'running')",
                    ("cancelled" if status == "cancelled" else "failed", workflow_id),
                )

    def recorded_steps(self, workflow_id: str) -> set[str]:
        """Steps whose outcome is stored (their results need not be read again)."""
        rows = self._conn.execute(
            "SELECT step FROM calculations WHERE workflow_id = ? AND results_json IS NOT NULL",
            (workflow_id,),
        )
        return {r["step"] for r in rows}

    def record_workflow(self, workflow_id: str, check: WorkflowCheck) -> None:
        """Bring the workflow and its steps up to date with its job
        (:func:`~pwgui.core.run.workflow.check_workflow`): finished steps get their results
        (the root's final structure is stored, as for a single run), the others their state."""
        record = self.get_workflow(workflow_id)
        steps = {c.step: c for c in self.workflow_steps(workflow_id)}
        kinds = {str(s["name"]): s.get("kind") for s in record.recipe.get("steps", [])}
        parents = {str(s["name"]): s.get("parent") for s in record.recipe.get("steps", [])}
        ends = {n for n, kind in kinds.items() if kind in SELF_CONSISTENT | {"final"}}
        last = {
            name: str(calc.results["final_structure_id"])
            for name, calc in steps.items()
            if calc.results is not None and calc.results.get("final_structure_id")
        }
        for name, state in check.steps.items():
            calc = steps.get(name)
            if calc is None:
                continue
            outcome = check.outcomes.get(name)
            if outcome is not None:
                above = last.get(str(parents.get(name)))
                self.record_result(
                    calc.id,
                    outcome.run,
                    outcome.results,
                    outcome.diagnoses,
                    final_structure=name in ends,
                    start=above if kinds.get(name) in ("scf", "calc") else None,
                    analysis=outcome.analysis,
                    analysis_error=outcome.analysis_error,
                )
                if name in ends:
                    stored = self.get_calculation(calc.id).results or {}
                    if stored.get("final_structure_id"):
                        last[name] = str(stored["final_structure_id"])
                continue
            if calc.results is not None:
                continue  # recorded earlier
            status = _STEP_STATUS.get(state, "failed")
            reason = check.errors.get(name)
            if status in ("skipped", "cancelled", "failed") and state != "done":
                summary = reason or {
                    "skipped": "not run: an earlier step did not finish",
                    "cancelled": "not run: the workflow was stopped",
                }.get(status, "not run: the workflow's supervisor stopped")
                data = {"run_status": state, "summary": summary}
                with self._conn:
                    self._conn.execute(
                        "UPDATE calculations SET status = ?, results_json = ?, finished_at = ? "
                        "WHERE id = ?",
                        (status, json.dumps(data), _now(), calc.id),
                    )
            elif status != calc.status:
                self.set_status(calc.id, status)
        status = _WORKFLOW_STATUS.get(check.state, "failed")
        final = status not in ACTIVE
        with self._conn:
            self._conn.execute(
                "UPDATE workflows SET status = ?, "
                "finished_at = CASE WHEN ? THEN COALESCE(finished_at, ?) ELSE NULL END "
                "WHERE id = ?",
                (status, final, _now(), workflow_id),
            )

    def record_workflow_lost(self, workflow_id: str) -> None:
        """A workflow marked running whose directory has no job: failed, with its steps."""
        self.set_workflow_status(workflow_id, "failed")
        data = {
            "run_status": "failed",
            "summary": "the workflow was lost (no job in its directory)",
        }
        with self._conn:
            self._conn.execute(
                "UPDATE calculations SET results_json = ? WHERE workflow_id = ? "
                "AND results_json IS NULL",
                (json.dumps(data), workflow_id),
            )

    # ------------------------------------------------------------------ phase diagrams (M5 WP6a)
    # ------------------------------------------------------------------ batches
    def add_batch(self, name: str, calc_ids: Sequence[str], workflow_ids: Sequence[str]) -> str:
        """Record that these calculations and workflows belong together; returns the id."""
        batch_id = str(_uuid.uuid4())
        with self._conn:
            self._conn.execute(
                "INSERT INTO batches (id, name, created_at) VALUES (?, ?, ?)",
                (batch_id, _checked_label(name), _now()),
            )
            for table, ids in (("calculations", calc_ids), ("workflows", workflow_ids)):
                for ident in ids:
                    cur = self._conn.execute(
                        f"UPDATE {table} SET batch_id = ? WHERE id = ?", (batch_id, ident)
                    )
                    if cur.rowcount == 0:
                        raise ProjectError(f"No run {ident} in project {self.name}.")
        return batch_id

    def list_batches(self) -> list[BatchRecord]:
        rows = self._conn.execute(
            "SELECT id, name, created_at FROM batches ORDER BY created_at, rowid"
        )
        return [BatchRecord(r["id"], r["name"] or "", r["created_at"]) for r in rows]

    def find_batch(self, prefix: str = "") -> BatchRecord:
        """The batch whose id or name starts with ``prefix`` (default: the latest)."""
        batches = self.list_batches()
        if not prefix and batches:
            return batches[-1]
        matches = [b for b in batches if prefix and b.id.startswith(prefix)]
        matches = matches or [b for b in batches if prefix and b.name.startswith(prefix)]
        if len(matches) != 1:
            what = "More than one" if matches else "No"
            named = f" starts with {prefix!r}" if prefix else ""
            raise ProjectError(
                f"{what} batch in project {self.name}{named}; `pwgui batch show` lists them."
            )
        return matches[0]

    def batch_members(self, batch_id: str) -> list[CalculationRecord | WorkflowRecord]:
        """The batch's calculations and workflows, in the order they were added."""
        calcs = self._conn.execute(
            "SELECT * FROM calculations WHERE batch_id = ? ORDER BY created_at, rowid", (batch_id,)
        )
        flows = self._conn.execute(
            "SELECT * FROM workflows WHERE batch_id = ? ORDER BY created_at, rowid", (batch_id,)
        )
        return [*(self._record(r) for r in calcs), *(self._workflow(r) for r in flows)]

    # ------------------------------------------------------------------ phase diagrams
    def add_diagram(self, spec: Mapping[str, Any]) -> str:
        """Store a diagram's spec (``PhaseDiagramSpec.to_dict()``); returns its id."""
        diagram_id = _uuid.uuid4().hex
        with self._conn:
            self._conn.execute(
                "INSERT INTO diagrams (id, name, spec_json, created_at) VALUES (?, ?, ?, ?)",
                (diagram_id, str(spec.get("name", "")), json.dumps(dict(spec)), _now()),
            )
        return diagram_id

    def update_diagram(self, diagram_id: str, spec: Mapping[str, Any]) -> None:
        self.get_diagram(diagram_id)
        with self._conn:
            self._conn.execute(
                "UPDATE diagrams SET name = ?, spec_json = ? WHERE id = ?",
                (str(spec.get("name", "")), json.dumps(dict(spec)), diagram_id),
            )

    def get_diagram(self, diagram_id: str) -> DiagramRecord:
        row = self._conn.execute("SELECT * FROM diagrams WHERE id = ?", (diagram_id,)).fetchone()
        if row is None:
            raise ProjectError(f"No phase diagram {diagram_id} in project {self.name}.")
        return DiagramRecord(
            row["id"], row["name"] or "", json.loads(row["spec_json"]), row["created_at"]
        )

    def list_diagrams(self) -> list[DiagramRecord]:
        rows = self._conn.execute("SELECT * FROM diagrams ORDER BY created_at, rowid").fetchall()
        return [
            DiagramRecord(r["id"], r["name"] or "", json.loads(r["spec_json"]), r["created_at"])
            for r in rows
        ]

    def delete_diagram(self, diagram_id: str) -> None:
        self.get_diagram(diagram_id)
        with self._conn:
            self._conn.execute("DELETE FROM diagrams WHERE id = ?", (diagram_id,))


def _step_label(workflow: str, step: str) -> str:
    return f"{workflow} · {step}"


__all__ = [
    "ACTIVE",
    "PROJECT_SUFFIX",
    "BatchRecord",
    "CalculationRecord",
    "DeletionPlan",
    "JobSync",
    "Project",
    "ProjectError",
    "StructureRecord",
    "WorkflowRecord",
    "results_to_dict",
]
