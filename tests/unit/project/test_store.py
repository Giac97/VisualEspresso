# SPDX-License-Identifier: GPL-3.0-or-later
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.project.db import SCHEMA_VERSION, ProjectError, connect, schema_version
from pwgui.core.project.store import Project
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.qe.results import read_pw_xml
from pwgui.core.run.local import RunResult, run_pw
from pwgui.core.structure.model import Structure

DATA = Path(__file__).parents[2] / "data"


@pytest.fixture(scope="module")
def lib() -> PseudoLibrary:
    library = PseudoLibrary([DATA / "pseudos"])
    library.refresh()
    return library


def si() -> Structure:
    return Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")


@pytest.fixture
def calc(lib) -> PwCalculation:
    return PwCalculation.default_scf(si(), {"Si": lib.get("Si.pbe-n-kjpaw_psl.1.0.0.UPF")})


def test_create_reopen_and_layout(tmp_path) -> None:
    with Project.create(tmp_path / "Demo") as p:
        assert p.root == tmp_path / "Demo.pwgui"
        assert p.name == "Demo"
    p = Project.open(tmp_path / "Demo.pwgui")
    assert (p.root / "project.sqlite").is_file()
    assert (p.root / "structures").is_dir()
    assert (p.root / "calcs").is_dir()
    p.close()
    with pytest.raises(ProjectError, match="already exists"):
        Project.create(tmp_path / "Demo.pwgui")
    with pytest.raises(ProjectError, match="not a PWGui project"):
        Project.open(tmp_path)
    with Project.open_or_create(tmp_path / "Demo") as again:  # finds Demo.pwgui
        assert again.root == tmp_path / "Demo.pwgui"


def test_structures_are_idempotent_and_exact(tmp_path) -> None:
    with Project.create(tmp_path / "p") as p:
        s = si()
        assert p.add_structure(s) == s.id
        assert p.add_structure(si()) == s.id
        assert len(p.list_structures()) == 1
        child = s.replace(op="strain", cell=s.cell * 1.02)
        p.add_structure(child)
        records = {r.id: r for r in p.list_structures()}
        assert records[child.id].parent_id == s.id
        assert records[s.id].formula == "Si2"
        back = p.get_structure(child.id)
        assert np.array_equal(back.positions, child.positions)
        assert back.provenance["op"] == "strain"
        with pytest.raises(ProjectError, match="No structure"):
            p.get_structure("0" * 64)


def test_calculation_round_trip_is_byte_identical(tmp_path, calc, lib) -> None:
    with Project.create(tmp_path / "p") as p:
        cid = p.add_calculation(calc, label="Si SCF", md5=lib.md5)
        record = p.get_calculation(cid)
        assert record.status == "draft"
        assert record.workdir == p.calc_dir(cid)
        assert record.workdir.is_dir()
        assert record.label == "Si SCF"
        assert p.load_calculation(cid, lib).to_text() == calc.to_text()
        assert [r.id for r in p.list_calculations(calc.structure.id)] == [cid]
        assert p.list_calculations("other") == []
        p.set_status(cid, "running")
        assert p.get_calculation(cid).status == "running"
        with pytest.raises(ProjectError, match="No calculation"):
            p.set_status("nope", "running")


def _run_result(workdir: Path, status="done") -> RunResult:
    return RunResult(
        status=status,
        returncode=0 if status == "done" else 1,
        workdir=workdir,
        command=("pw.x", "-in", "pw.in"),
        elapsed_s=1.5,
        stdout_path=workdir / "pw.out",
        stderr_path=workdir / "pw.err",
        xml_path=None,
    )


def test_record_result_scf_keeps_structure(tmp_path, calc) -> None:
    with Project.create(tmp_path / "p") as p:
        cid = p.add_calculation(calc)
        results = read_pw_xml(DATA / "qe" / "xml" / "si-fixed.xml")
        p.record_result(cid, _run_result(p.calc_dir(cid)), results)
        record = p.get_calculation(cid)
        assert record.status == "finished"
        assert record.finished_at
        assert record.energy_ev == pytest.approx(results.energy_ev)
        assert record.results["gap_ev"] == pytest.approx(0.7087, abs=1e-4)
        assert record.results["final_structure_id"] == calc.structure.id  # SCF: same geometry
        assert len(p.list_structures()) == 1


def test_record_result_moved_atoms_adds_child(tmp_path, lib) -> None:
    atoms = bulk("Si", "diamond", a=5.431)
    s = Structure.from_ase(atoms, label="Si")
    c = PwCalculation.default_scf(s, {"Si": lib.get("Si.pbe-n-kjpaw_psl.1.0.0.UPF")})
    with Project.create(tmp_path / "p") as p:
        cid = p.add_calculation(c)
        results = read_pw_xml(DATA / "qe" / "xml" / "si-scf.xml")  # displaced atom
        p.record_result(cid, _run_result(p.calc_dir(cid)), results)
        final_id = p.get_calculation(cid).results["final_structure_id"]
        assert final_id != s.id
        (child,) = [r for r in p.list_structures() if r.id == final_id]
        assert child.parent_id == s.id
        assert child.label == "Si (final)"


def test_failed_and_cancelled(tmp_path, calc) -> None:
    with Project.create(tmp_path / "p") as p:
        a, b = p.add_calculation(calc), p.add_calculation(calc)
        p.record_result(a, _run_result(p.calc_dir(a), "failed"), None)
        p.record_result(b, _run_result(p.calc_dir(b), "cancelled"), None)
        assert p.get_calculation(a).status == "failed"
        assert p.get_calculation(a).results["summary"].startswith("failed")
        assert p.get_calculation(b).status == "cancelled"
        assert p.get_calculation(b).energy_ev is None


def test_migration_from_empty_and_newer_schema(tmp_path) -> None:
    db = tmp_path / "x.sqlite"
    conn = connect(db)
    assert schema_version(conn) == SCHEMA_VERSION
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"meta", "structures", "calculations"} <= tables
    conn.execute(
        "UPDATE meta SET value = ? WHERE key = 'schema_version'", (str(SCHEMA_VERSION + 1),)
    )
    conn.commit()
    conn.close()
    with pytest.raises(ProjectError, match="newer PWGui"):
        connect(db)
    junk = tmp_path / "junk.sqlite"
    junk.write_text("not a database at all" * 100)
    with pytest.raises(ProjectError, match="not a PWGui project database"):
        connect(junk)


def test_foreign_keys_enforced(tmp_path) -> None:
    conn = connect(tmp_path / "x.sqlite")
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO calculations (id, structure_id, status) VALUES ('c', 'missing', 'draft')"
        )
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO calculations (id, structure_id, status) VALUES ('c', 'x', 'odd')")


@pytest.mark.skipif(sys.platform == "win32", reason="fake pw.x is a POSIX script")
def test_run_in_project_workdir(tmp_path, calc, fake_qe) -> None:
    with Project.create(tmp_path / "p") as p:
        cid = p.add_calculation(calc)
        run = run_pw(calc, p.calc_dir(cid), Config(qe_bin_dir=fake_qe))
        p.record_result(cid, run, read_pw_xml(run.xml_path))
        record = p.get_calculation(cid)
        assert record.status == "finished"
        assert (record.workdir / "pw.out").exists()
        assert json.loads(json.dumps(record.results))["run_status"] == "done"


def test_record_result_from_other_structure_keeps_outcome(tmp_path, lib) -> None:
    """Results whose atoms don't match the input (a reused work directory, a hand-edited deck):
    the outcome is stored, the final structure is not."""
    big = Structure.from_ase(bulk("Si", "diamond", a=5.431, cubic=True), label="Si8")
    calc = PwCalculation.default_scf(big, {"Si": lib.get("Si.pbe-n-kjpaw_psl.1.0.0.UPF")})
    with Project.create(tmp_path / "p") as p:
        cid = p.add_calculation(calc)
        results = read_pw_xml(DATA / "qe" / "xml" / "si-fixed.xml")  # 2 atoms
        p.record_result(cid, _run_result(p.calc_dir(cid)), results)
        record = p.get_calculation(cid)
        assert record.status == "finished"
        assert record.energy_ev == pytest.approx(results.energy_ev)
        assert "final_structure_id" not in record.results
        assert "8 atoms" in record.results["note"]
        assert len(p.list_structures()) == 1


def test_record_result_keeps_diagnoses_and_steps(tmp_path, calc) -> None:
    import shutil

    with Project.create(tmp_path / "p") as p:
        cid = p.add_calculation(calc)
        work = p.calc_dir(cid)
        work.mkdir(parents=True, exist_ok=True)
        shutil.copy(DATA / "qe" / "out" / "si-relax-nstep.out", work / "pw.out")
        results = read_pw_xml(DATA / "qe" / "xml" / "si-scf.xml", pw_out=work / "pw.out")
        p.record_result(cid, _run_result(work), results)  # diagnoses read from pw.out
        data = p.get_calculation(cid).results
        assert [d["code"] for d in data["diagnoses"]] == ["relax.max_steps"]
        assert len(data["steps"]) == 2
        assert data["steps"][0]["max_force_ev_ang"] > data["steps"][1]["max_force_ev_ang"]
        other = p.add_calculation(calc)
        p.record_result(other, _run_result(p.calc_dir(other)), None, diagnoses=[])
        assert p.get_calculation(other).results["diagnoses"] == []


# ------------------------------------------------------------------ detached jobs (M1 WP3)
def test_migration_1_to_2_keeps_data(tmp_path) -> None:
    from pwgui.core.project.db import MIGRATIONS

    db = tmp_path / "v1.sqlite"
    conn = sqlite3.connect(db)
    conn.executescript(MIGRATIONS[0])
    conn.execute("INSERT INTO meta VALUES ('schema_version', '1')")
    conn.execute("INSERT INTO structures (id, label) VALUES ('s', 'Si')")
    for i, status in enumerate(["finished", "failed", "draft"]):
        conn.execute(
            "INSERT INTO calculations (id, structure_id, status, results_json, created_at) "
            "VALUES (?, 's', ?, '{\"energy_ev\": -1.0}', '2026-01-01')",
            (f"c{i}", status),
        )
    conn.commit()
    conn.close()
    conn = connect(db)
    assert schema_version(conn) == SCHEMA_VERSION == 2
    rows = conn.execute("SELECT id, status, results_json, job_json FROM calculations").fetchall()
    assert [(r["id"], r["status"]) for r in rows] == [
        ("c0", "finished"),
        ("c1", "failed"),
        ("c2", "draft"),
    ]
    assert rows[0]["results_json"] == '{"energy_ev": -1.0}'
    assert rows[0]["job_json"] is None
    conn.execute("UPDATE calculations SET status = 'queued' WHERE id = 'c2'")  # now allowed
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("UPDATE calculations SET status = 'bogus' WHERE id = 'c2'")
    indexes = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}
    assert "calculations_structure" in indexes


def test_mark_submitted_and_active(tmp_path, calc) -> None:
    from pwgui.core.run.local import RunSpec, spec_from_dict

    with Project.create(tmp_path / "p") as p:
        a, b, c = (p.add_calculation(calc) for _ in range(3))
        p.mark_submitted(a, RunSpec(nprocs=2, npool=2), "queued")
        p.mark_submitted(b, RunSpec(), "running")
        active = p.active_calculations()
        assert [(r.id, r.status) for r in active] == [(a, "queued"), (b, "running")]
        assert spec_from_dict(active[0].job["spec"]) == RunSpec(nprocs=2, npool=2)
        assert active[0].submitted_at
        assert p.get_calculation(c).job is None
        with pytest.raises(ProjectError, match="No calculation"):
            p.mark_submitted("nope", RunSpec(), "queued")


@pytest.mark.skipif(sys.platform == "win32", reason="fake pw.x is a POSIX script")
def test_sync_jobs_records_finished_runs(tmp_path, calc, fake_qe, monkeypatch) -> None:
    """A detached run that finished while nobody watched is recorded when the project syncs."""
    from pwgui.core.run.local import RunSpec, submit

    cfg = Config(qe_bin_dir=fake_qe)
    with Project.create(tmp_path / "p") as p:
        done, running, queued, lost = (p.add_calculation(calc) for _ in range(4))
        submit(calc, p.calc_dir(done), cfg).wait(timeout_s=10)
        p.mark_submitted(done, RunSpec(), "running")
        monkeypatch.setenv("PWGUI_FAKE", "sleep")
        job = submit(calc, p.calc_dir(running), cfg)
        p.mark_submitted(running, RunSpec(), "running")
        p.mark_submitted(queued, RunSpec(), "queued")
        p.mark_submitted(lost, RunSpec(), "running")  # no job in its directory
        sync = p.sync_jobs()
        assert sync.recorded == [done]
        assert [(r.id, j.workdir) for r, j in sync.running] == [(running, p.calc_dir(running))]
        assert [r.id for r in sync.queued] == [queued]
        assert sync.lost == [lost]
        record = p.get_calculation(done)
        assert record.status == "finished"
        assert record.energy_ev is not None
        assert p.get_calculation(lost).status == "failed"
        assert "lost" in p.get_calculation(lost).results["summary"]
        job.cancel()
        job.wait(timeout_s=10)
        assert p.sync_jobs().recorded == [running]
        assert p.get_calculation(running).status == "cancelled"


# ---------------------------------------------------------------- rename and delete (M1 WP9)
@pytest.fixture
def chain(tmp_path, lib):
    """Si → relax A (final F, a new structure) → B on F; plus C, an SCF of Si."""
    s = si()
    pseudo = {"Si": lib.get("Si.pbe-n-kjpaw_psl.1.0.0.UPF")}
    p = Project.create(tmp_path / "p")
    a = p.add_calculation(PwCalculation.default_scf(s, pseudo), label="A")
    p.record_result(a, _run_result(p.calc_dir(a)), read_pw_xml(DATA / "qe" / "xml" / "si-scf.xml"))
    final = p.get_calculation(a).results["final_structure_id"]
    b = p.add_calculation(PwCalculation.default_scf(p.get_structure(final), pseudo), label="B")
    c = p.add_calculation(PwCalculation.default_scf(s, pseudo), label="C")
    for cid in (a, b, c):
        (p.calc_dir(cid) / "pw.out").write_text("output")
    yield p, s.id, final, a, b, c
    p.close()


def test_rename(chain) -> None:
    p, sid, _final, a, _b, _c = chain
    p.rename_calculation(a, "  relax   PBE ")
    assert p.get_calculation(a).label == "relax PBE"
    p.rename_structure(sid, "silicon")
    assert p.get_structure(sid).label == "silicon"
    assert p.get_structure(sid).id == sid
    assert [r.label for r in p.list_structures() if r.id == sid] == ["silicon"]
    with pytest.raises(ProjectError, match="cannot be empty"):
        p.rename_calculation(a, "   ")
    with pytest.raises(ProjectError, match="No calculation"):
        p.rename_calculation("nope", "x")


def test_delete_calculation_keeps_a_final_structure_in_use(chain) -> None:
    p, _sid, final, a, b, c = chain
    plan = p.plan_deletion([a])
    assert [x.id for x in plan.calculations] == [a]
    assert plan.structures == ()
    ((kept, why),) = plan.kept
    assert kept.id == final
    assert why == "used by B"
    assert plan.summary() == "1 calculation (with its work directory)"
    p.delete([a])
    assert not p.calc_dir(a).exists()
    assert {x.id for x in p.list_calculations()} == {b, c}
    assert p.has_structure(final)
    assert (p.calc_dir(b) / "pw.out").is_file()


def test_delete_calculation_takes_its_unused_final_structure(chain) -> None:
    p, sid, final, a, b, _c = chain
    plan = p.plan_deletion([a, b])
    assert {x.id for x in plan.structures} == {final}
    assert plan.kept == ()
    assert plan.summary() == "2 calculations (with their work directories) and 1 structure"
    p.delete([a, b])
    assert not p.has_structure(final)
    assert not (p.root / "structures" / f"{final}.json").exists()
    assert p.has_structure(sid)


def test_delete_structure_takes_everything_derived(chain) -> None:
    p, sid, final, a, b, c = chain
    plan = p.plan_deletion(structure_ids=[sid])
    assert [x.id for x in plan.structures] == [final, sid]  # children first
    assert {x.id for x in plan.calculations} == {a, b, c}
    p.delete(structure_ids=[sid])
    assert p.list_structures() == []
    assert p.list_calculations() == []
    assert list((p.root / "calcs").iterdir()) == []
    assert list((p.root / "structures").iterdir()) == []


def test_delete_refuses_active_runs(chain) -> None:
    from pwgui.core.run.local import RunSpec

    p, sid, _final, a, _b, c = chain
    p.mark_submitted(c, RunSpec(), "running")
    with pytest.raises(ProjectError, match="C: its run is queued or running"):
        p.delete(structure_ids=[sid])
    assert len(p.list_calculations()) == 3
    assert p.calc_dir(c).is_dir()
    p.delete([a])  # others are fine
    with pytest.raises(ProjectError, match="No structure"):
        p.plan_deletion(structure_ids=["0" * 64])


def test_delete_never_touches_files_outside_calcs(chain, tmp_path) -> None:
    p, _sid, _final, _a, _b, c = chain
    outside = tmp_path / "precious"
    outside.mkdir()
    (outside / "data.txt").write_text("keep")
    with p._conn:  # a tampered or foreign database row
        p._conn.execute("UPDATE calculations SET workdir = ? WHERE id = ?", ("../precious", c))
    p.delete([c])
    assert (outside / "data.txt").read_text() == "keep"
    assert c not in {x.id for x in p.list_calculations()}
