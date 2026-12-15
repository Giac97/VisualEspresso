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
