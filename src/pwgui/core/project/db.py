# SPDX-License-Identifier: GPL-3.0-or-later
"""SQLite layer of the project store: connection settings and schema migrations.

``MIGRATIONS[i]`` upgrades the schema from version ``i`` to ``i + 1``; the version is kept in the
``meta`` table. Never edit a released migration: append a new one.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from pwgui.errors import PwguiError


class ProjectError(PwguiError):
    """A project cannot be created, opened or updated."""


MIGRATIONS: list[str] = [
    # 0 → 1: initial schema (M0 WP9)
    """
    CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
    CREATE TABLE structures (
        id TEXT PRIMARY KEY,
        parent_id TEXT REFERENCES structures(id),
        label TEXT,
        formula TEXT,
        nat INTEGER,
        created_at TEXT,
        provenance_json TEXT
    );
    CREATE TABLE calculations (
        id TEXT PRIMARY KEY,
        structure_id TEXT NOT NULL REFERENCES structures(id),
        program TEXT,
        label TEXT,
        status TEXT CHECK (status IN ('draft', 'running', 'finished', 'failed', 'cancelled')),
        input_json TEXT,
        results_json TEXT,
        workdir TEXT,
        qe_version TEXT,
        created_at TEXT,
        finished_at TEXT
    );
    CREATE INDEX calculations_structure ON calculations(structure_id);
    """,
    # 1 → 2: detached runs (M1 WP3): status 'queued', submitted_at, job_json (the run spec).
    # SQLite cannot change a CHECK constraint in place: rebuild the table.
    """
    CREATE TABLE calculations_v2 (
        id TEXT PRIMARY KEY,
        structure_id TEXT NOT NULL REFERENCES structures(id),
        program TEXT,
        label TEXT,
        status TEXT CHECK (status IN
            ('draft', 'queued', 'running', 'finished', 'failed', 'cancelled')),
        input_json TEXT,
        results_json TEXT,
        workdir TEXT,
        qe_version TEXT,
        created_at TEXT,
        finished_at TEXT,
        submitted_at TEXT,
        job_json TEXT
    );
    INSERT INTO calculations_v2 (id, structure_id, program, label, status, input_json,
        results_json, workdir, qe_version, created_at, finished_at)
        SELECT id, structure_id, program, label, status, input_json, results_json, workdir,
            qe_version, created_at, finished_at
        FROM calculations ORDER BY rowid;
    DROP TABLE calculations;
    ALTER TABLE calculations_v2 RENAME TO calculations;
    CREATE INDEX calculations_structure ON calculations(structure_id);
    """,
    # 2 → 3: workflows (M2 WP4). A workflow's steps are calculations with workflow_id and step;
    # a step that never ran because its parent failed is 'skipped'. Rebuild for the CHECK.
    """
    CREATE TABLE workflows (
        id TEXT PRIMARY KEY,
        structure_id TEXT NOT NULL REFERENCES structures(id),
        label TEXT,
        status TEXT CHECK (status IN
            ('draft', 'queued', 'running', 'finished', 'failed', 'cancelled')),
        recipe_json TEXT,
        workdir TEXT,
        created_at TEXT,
        submitted_at TEXT,
        finished_at TEXT,
        job_json TEXT
    );
    CREATE INDEX workflows_structure ON workflows(structure_id);
    CREATE TABLE calculations_v3 (
        id TEXT PRIMARY KEY,
        structure_id TEXT NOT NULL REFERENCES structures(id),
        program TEXT,
        label TEXT,
        status TEXT CHECK (status IN
            ('draft', 'queued', 'running', 'finished', 'failed', 'cancelled', 'skipped')),
        input_json TEXT,
        results_json TEXT,
        workdir TEXT,
        qe_version TEXT,
        created_at TEXT,
        finished_at TEXT,
        submitted_at TEXT,
        job_json TEXT,
        workflow_id TEXT REFERENCES workflows(id),
        step TEXT
    );
    INSERT INTO calculations_v3 (id, structure_id, program, label, status, input_json,
        results_json, workdir, qe_version, created_at, finished_at, submitted_at, job_json)
        SELECT id, structure_id, program, label, status, input_json, results_json, workdir,
            qe_version, created_at, finished_at, submitted_at, job_json
        FROM calculations ORDER BY rowid;
    DROP TABLE calculations;
    ALTER TABLE calculations_v3 RENAME TO calculations;
    CREATE INDEX calculations_structure ON calculations(structure_id);
    CREATE INDEX calculations_workflow ON calculations(workflow_id);
    """,
    # 3 → 4: phase diagrams (M5 WP6a): the spec only; results are recomputed from the runs.
    """
    CREATE TABLE diagrams (
        id TEXT PRIMARY KEY,
        name TEXT,
        spec_json TEXT,
        created_at TEXT
    )
    """,
    # 4 → 5: batches (M7 WP1): calculations and workflows set up together
    """
    CREATE TABLE batches (id TEXT PRIMARY KEY, name TEXT, created_at TEXT);
    ALTER TABLE calculations ADD COLUMN batch_id TEXT REFERENCES batches(id);
    ALTER TABLE workflows ADD COLUMN batch_id TEXT REFERENCES batches(id);
    """,
]
SCHEMA_VERSION = len(MIGRATIONS)


def connect(path: Path) -> sqlite3.Connection:
    """Open (creating if needed) and migrate the database. Raises ProjectError if the file was
    written by a newer PWGui or is not a database."""
    try:
        conn = sqlite3.connect(path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        migrate(conn, path)
    except sqlite3.DatabaseError as exc:
        raise ProjectError(f"{path}: not a PWGui project database ({exc}).") from None
    return conn


def schema_version(conn: sqlite3.Connection) -> int:
    """Schema version stored in ``meta`` (0 for an empty database)."""
    has_meta = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'meta'"
    ).fetchone()
    if not has_meta:
        return 0
    row = conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
    return int(row[0]) if row else 0


def migrate(conn: sqlite3.Connection, path: Path) -> int:
    """Apply the missing migrations, one transaction each; return the new version.

    Raises ProjectError if the database is newer than this code."""
    version = schema_version(conn)
    if version > SCHEMA_VERSION:
        raise ProjectError(
            f"{path} was written by a newer PWGui (project schema {version}; this version "
            f"supports up to {SCHEMA_VERSION}). Update PWGui to open it."
        )
    for target in range(version, SCHEMA_VERSION):
        with conn:  # one transaction per step
            for statement in _statements(MIGRATIONS[target]):
                conn.execute(statement)
            conn.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES ('schema_version', ?)",
                (str(target + 1),),
            )
    return SCHEMA_VERSION


def _statements(script: str) -> list[str]:
    return [s.strip() for s in script.split(";") if s.strip()]


__all__ = ["MIGRATIONS", "SCHEMA_VERSION", "ProjectError", "connect", "migrate", "schema_version"]
