# SPDX-License-Identifier: GPL-3.0-or-later
"""Project store: ``<Name>.pwgui/`` with ``project.sqlite``, ``structures/<id>.json`` and
``calcs/<uuid>/`` (one work directory per calculation).

Structures are stored exactly (:meth:`Structure.to_dict`), keyed by content id, so adding the same
structure twice is a no-op. Calculations keep their input (:meth:`PwCalculation.to_dict`), status,
results summary and work directory.
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
import shutil
import sqlite3
import uuid as _uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Literal

import numpy as np

from pwgui import __version__
from pwgui.core.project.db import ProjectError, connect
from pwgui.core.qe.pseudos import PseudoInfo, PseudoLibrary
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.qe.pw_out import Diagnosis, diagnose_run
from pwgui.core.qe.results import PwResults
from pwgui.core.run.local import LocalJob, RunResult, RunSpec, check_job, spec_to_dict
from pwgui.core.structure.model import Structure

log = logging.getLogger(__name__)

PROJECT_SUFFIX = ".pwgui"
#: geometry changes below this (Å) are numerical noise, not a new structure
GEOMETRY_TOL_ANG = 1e-6
DB_NAME = "project.sqlite"
CalcStatus = Literal["draft", "queued", "running", "finished", "failed", "cancelled"]
ACTIVE: tuple[CalcStatus, ...] = ("queued", "running")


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

    @property
    def energy_ev(self) -> float | None:
        value = (self.results or {}).get("energy_ev")
        return None if value is None else float(value)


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

    calculations: tuple[CalculationRecord, ...]
    structures: tuple[StructureRecord, ...]  # children before their parents
    #: final structures of deleted calculations that stay, with the reason
    kept: tuple[tuple[StructureRecord, str], ...] = ()

    @property
    def empty(self) -> bool:
        return not self.calculations and not self.structures

    def summary(self) -> str:
        """ "2 calculations (their work directories) and 1 structure" style text."""
        parts = []
        n_calc, n_struct = len(self.calculations), len(self.structures)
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
        self, calc_ids: Sequence[str] = (), structure_ids: Sequence[str] = ()
    ) -> DeletionPlan:
        """What deleting these calculations and structures removes.

        A structure goes with its derived structures and every calculation of any of them. A
        calculation goes with its final structure, unless that structure is still used
        elsewhere (by a calculation or a derived structure that stays). Calculations that are
        queued or running cannot be deleted: cancel them first."""
        structures = {r.id: r for r in self.list_structures()}
        calcs = {c.id: c for c in self.list_calculations()}
        for cid in calc_ids:
            if cid not in calcs:
                raise ProjectError(f"No calculation {cid} in project {self.name}.")
        for sid in structure_ids:
            if sid not in structures:
                raise ProjectError(f"No structure {sid[:12]} in project {self.name}.")
        children: dict[str, list[str]] = {}
        for r in structures.values():
            if r.parent_id:
                children.setdefault(r.parent_id, []).append(r.id)
        produced = self._produced_by()
        gone_s: set[str] = set()
        gone_c: set[str] = set(calc_ids)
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
        )

    @staticmethod
    def _depth(sid: str, structures: dict[str, StructureRecord]) -> int:
        depth, seen = 0, set()
        while (parent := structures[sid].parent_id) and parent in structures and sid not in seen:
            seen.add(sid)
            sid, depth = parent, depth + 1
        return depth

    def delete(
        self, calc_ids: Sequence[str] = (), structure_ids: Sequence[str] = ()
    ) -> DeletionPlan:
        """Delete what :meth:`plan_deletion` lists: database rows first (one transaction),
        then the calculations' work directories (``calcs/<uuid>`` only, never anything else)
        and the structure files. Returns the plan that was carried out."""
        plan = self.plan_deletion(calc_ids, structure_ids)
        with self._conn:
            for c in plan.calculations:
                self._conn.execute("DELETE FROM calculations WHERE id = ?", (c.id,))
            for r in plan.structures:
                self._conn.execute("DELETE FROM structures WHERE id = ?", (r.id,))
        calcs_root = (self.root / "calcs").resolve()
        for c in plan.calculations:
            workdir = c.workdir.resolve()
            if workdir.parent != calcs_root or workdir.name != c.id:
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
        """Calculations whose run is queued or running (in creation order)."""
        rows = self._conn.execute(
            "SELECT * FROM calculations WHERE status IN ('queued', 'running') "
            "ORDER BY created_at, rowid"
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
        return JobSync(recorded, running, queued, lost)

    def record_result(
        self,
        calc_id: str,
        run: RunResult,
        results: PwResults | None,
        diagnoses: Sequence[Diagnosis] | None = None,
    ) -> None:
        """Store the outcome of a run. The final structure (if any) is added as a child of the
        input structure. ``diagnoses`` default to :func:`~pwgui.core.qe.pw_out.diagnose_run`."""
        record = self.get_calculation(calc_id)
        if diagnoses is None:
            diagnoses = diagnose_run(run)
        data = results_to_dict(run, results, diagnoses)
        original = self.get_structure(record.structure_id)
        if results is not None and results.structure.nat != original.nat:
            data["note"] = (
                f"the results have {results.structure.nat} atoms but the input structure has "
                f"{original.nat} atoms; the final structure was not stored"
            )
        elif results is not None:
            final = results.structure
            final = Structure(
                cell=final.cell,
                positions=final.positions,
                numbers=final.numbers,
                pbc=original.pbc,
                kinds=final.kinds,
                fixed=original.fixed,
                label=f"{original.label or original.formula} (final)",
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

    def resolve(self, prefix: str) -> tuple[Literal["calculation", "structure"], str]:
        """The calculation or structure whose id starts with ``prefix`` (as ``project show``
        prints them)."""
        prefix = prefix.strip()
        calcs = [c.id for c in self.list_calculations() if prefix and c.id.startswith(prefix)]
        structs = [r.id for r in self.list_structures() if prefix and r.id.startswith(prefix)]
        if len(calcs) + len(structs) != 1:
            what = "Nothing" if not calcs and not structs else "More than one item"
            raise ProjectError(
                f"{what} in project {self.name} starts with {prefix!r}; "
                "`pwgui project show` lists the ids."
            )
        return ("calculation", calcs[0]) if calcs else ("structure", structs[0])

    def load_calculation(self, calc_id: str, library: PseudoLibrary) -> PwCalculation:
        """Rebuild the stored input (pseudopotentials from ``library``, md5-checked)."""
        row = self._conn.execute(
            "SELECT input_json, structure_id FROM calculations WHERE id = ?", (calc_id,)
        ).fetchone()
        if row is None:
            raise ProjectError(f"No calculation {calc_id} in project {self.name}.")
        structure = self.get_structure(row["structure_id"])
        return PwCalculation.from_dict(json.loads(row["input_json"]), structure, library)


__all__ = [
    "ACTIVE",
    "PROJECT_SUFFIX",
    "CalculationRecord",
    "DeletionPlan",
    "JobSync",
    "Project",
    "ProjectError",
    "StructureRecord",
    "results_to_dict",
]
