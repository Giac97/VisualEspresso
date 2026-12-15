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

PROJECT_SUFFIX = ".pwgui"
#: geometry changes below this (Å) are numerical noise, not a new structure
GEOMETRY_TOL_ANG = 1e-6
DB_NAME = "project.sqlite"
CalcStatus = Literal["draft", "queued", "running", "finished", "failed", "cancelled"]
ACTIVE: tuple[CalcStatus, ...] = ("queued", "running")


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
        data.update(
            qe_version=results.qe_version,
            converged=results.converged,
            n_scf_steps=results.n_scf_steps,
            energy_ev=results.energy_ev,
            fermi_ev=results.fermi_ev,
            homo_ev=results.homo_ev,
            lumo_ev=results.lumo_ev,
            gap_ev=results.gap_ev,
            pressure_gpa=results.pressure_gpa,
            max_force_ev_ang=results.max_force_ev_ang,
            forces_ev_ang=None if results.forces_ev_ang is None else results.forces_ev_ang.tolist(),
            stress_gpa=None if results.stress_gpa is None else results.stress_gpa.tolist(),
            nsym=results.nsym,
            functional=results.functional,
            total_magnetization=results.total_magnetization,
            absolute_magnetization=results.absolute_magnetization,
            site_magnetizations=None
            if results.site_magnetizations is None
            else list(results.site_magnetizations),
            wall_time_s=results.wall_time_s,
            steps=[
                {
                    "energy_ev": s.energy_ev,
                    "max_force_ev_ang": s.max_force_ev_ang,
                    "pressure_gpa": s.pressure_gpa,
                    "scf_iterations": s.scf_iterations,
                }
                for s in results.steps
            ],
        )
    return data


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
    "JobSync",
    "Project",
    "ProjectError",
    "StructureRecord",
    "results_to_dict",
]
