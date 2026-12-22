# SPDX-License-Identifier: GPL-3.0-or-later
import json
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk

from pwgui.core.project.db import ProjectError
from pwgui.core.project.store import Project
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.structure.model import Structure
from pwgui.core.thermo.compat import check
from pwgui.core.thermo.diagram import evaluate
from pwgui.core.thermo.phases import (
    AxisSpec,
    PhaseDiagramSpec,
    PhaseSpec,
    ReservoirSpec,
    ThermoError,
    build_system,
    load_phase,
    slab_is_symmetric,
)

DATA = Path(__file__).parents[2] / "data"


@pytest.fixture(scope="module")
def lib() -> PseudoLibrary:
    library = PseudoLibrary([DATA / "pseudos"])
    library.refresh()
    return library


def add_run(project: Project, lib, atoms, energy: float, **results) -> str:
    s = Structure.from_ase(atoms, label=atoms.get_chemical_formula())
    calc = PwCalculation.default_scf(s, {"Si": lib.get("Si.pbe-n-kjpaw_psl.1.0.0.UPF")})
    cid = project.add_calculation(calc)
    data = {"energy_ev": energy, "nat": s.nat, "converged": True, "functional": "PBE", **results}
    with project._conn:
        project._conn.execute(
            "UPDATE calculations SET status = 'finished', results_json = ? WHERE id = ?",
            (json.dumps(data), cid),
        )
    return cid


def test_load_phase_reads_energy_composition_and_settings(tmp_path, lib) -> None:
    with Project.create(tmp_path / "p") as p:
        cid = add_run(p, lib, bulk("Si", "diamond", a=5.431), -310.0)
        ph = load_phase(p, PhaseSpec(cid, surfaces=2, correction_ev=0.1))
        assert ph.energy_ev == -310.0
        assert ph.composition == {"Si": 2}
        assert ph.free_energy(300.0) == pytest.approx(-309.9)
        assert ph.settings["functional"] == "PBE"
        assert set(ph.settings["pseudos"]) == {"Si"}
        assert ph.area_ang2 > 0
        assert ph.converged


def test_missing_and_unfinished_runs_raise_with_codes(tmp_path, lib) -> None:
    with Project.create(tmp_path / "p") as p:
        s = Structure.from_ase(bulk("Si", "diamond", a=5.431))
        cid = p.add_calculation(
            PwCalculation.default_scf(s, {"Si": lib.get("Si.pbe-n-kjpaw_psl.1.0.0.UPF")})
        )
        with pytest.raises(ThermoError) as e1:
            load_phase(p, PhaseSpec(cid))  # draft: no energy
        assert e1.value.code == "thermo.unconverged"
        with pytest.raises(ThermoError) as e2:
            load_phase(p, PhaseSpec("nope"))
        assert e2.value.code == "thermo.run_missing"


def test_build_system_collects_deleted_runs_and_evaluates(tmp_path, lib) -> None:
    with Project.create(tmp_path / "p") as p:
        a = add_run(p, lib, bulk("Si", "diamond", a=5.431), -310.0)
        b = add_run(p, lib, bulk("Si", "diamond", a=5.431, cubic=True), -620.5)
        ref = add_run(p, lib, bulk("Si", "diamond", a=5.431), -310.0)
        spec = PhaseDiagramSpec(
            "Si",
            (PhaseSpec(a, "two"), PhaseSpec(b, "eight")),
            (ReservoirSpec("Si", "free", ref),),
            (AxisSpec("dmu.Si", -1.0, 1.0, 5),),
            norm="N:Si",
        )
        system = build_system(p, spec)
        assert [i for i in check(system) if i.level == "error"] == []
        d = evaluate(system)
        assert d.stable.shape == (5,)
        # per-atom: (-310 - 2*(-155))/2 = 0 vs (-620.5 + 8*155)/8 = 0.0625-ish: "two" wins at 0
        assert system.phases[int(d.stable[2])].label == "two"
        p.delete(calc_ids=[a])
        again = build_system(p, spec)
        (issue,) = [i for i in check(again) if i.code == "thermo.run_missing"]
        assert issue.where == a


def test_diagram_storage_round_trip_and_migration(tmp_path) -> None:
    spec = PhaseDiagramSpec(
        "d",
        (PhaseSpec("a"),),
        (ReservoirSpec("O", "gas", "o", "O2"),),
        (AxisSpec("T", 300, 600, 7),),
    )
    with Project.create(tmp_path / "p") as p:
        did = p.add_diagram(spec.to_dict())
        (rec,) = p.list_diagrams()
        assert rec.id == did
        assert rec.name == "d"
        assert PhaseDiagramSpec.from_dict(rec.spec) == spec
        p.update_diagram(did, {**spec.to_dict(), "name": "renamed"})
        assert p.get_diagram(did).name == "renamed"
        p.delete_diagram(did)
        assert p.list_diagrams() == []
        with pytest.raises(ProjectError):
            p.get_diagram(did)


def test_slab_symmetry_detection() -> None:
    cell = np.diag([3.0, 3.0, 20.0])
    nums = np.array([78, 78, 78])
    sym = np.array([[0, 0, 5.0], [0, 0, 7.0], [0, 0, 9.0]])
    assert slab_is_symmetric(sym, nums, cell)
    asym = np.array([[0, 0, 5.0], [0, 0, 7.0], [0, 0, 9.6]])
    assert not slab_is_symmetric(asym, nums, cell)
    with_o = np.array([78, 78, 78, 8])
    pos = np.vstack([sym, [0, 0, 10.2]])
    assert not slab_is_symmetric(pos, with_o, cell)


def test_cli_thermo_one_axis_csv_and_save(tmp_path, lib, capsys) -> None:
    from pwgui.cli.main import main

    with Project.create(tmp_path / "p") as p:
        a = add_run(p, lib, bulk("Si", "diamond", a=5.431), -310.0)
        b = add_run(p, lib, bulk("Si", "diamond", a=5.431, cubic=True), -1241.0)
        ref = add_run(p, lib, bulk("Si", "diamond", a=5.431), -310.0)
        root = str(p.root)
    out = tmp_path / "d.csv"
    argv = [
        "thermo", root, "--phase", a[:8], "--phase", b[:8], "--reservoir", f"Si=free@{ref[:8]}",
        "--dmu", "Si=-1:1:0.5", "--norm", "N:Si", "--csv", str(out), "--save", "Si diagram",
    ]  # fmt: skip
    assert main(argv) == 0
    text = capsys.readouterr().out
    assert "Δμ(Si) (eV)" in text
    rows = out.read_text(encoding="utf-8").splitlines()
    assert rows[0].startswith("dmu.Si,stable,in_window,omega[")
    assert len(rows) == 1 + 5
    with Project.open(root) as p:
        assert [d.name for d in p.list_diagrams()] == ["Si diagram"]


def test_cli_thermo_refuses_mismatched_reference(tmp_path, lib, capsys) -> None:
    from pwgui.cli.main import main

    with Project.create(tmp_path / "p") as p:
        a = add_run(p, lib, bulk("Si", "diamond", a=5.431), -310.0)
        b = add_run(p, lib, bulk("Si", "diamond", a=5.431, cubic=True), -1241.0)
        root = str(p.root)
    argv = [
        "thermo",
        root,
        "--phase",
        a,
        "--phase",
        b,
        "--reservoir",
        f"Si=O2@{a}",
        "--temperature",
        "500",
    ]
    assert main(argv) == 1
    assert "not O2" in capsys.readouterr().err


def test_cli_thermo_argument_errors(tmp_path, capsys) -> None:
    from pwgui.cli.thermo import _range
    from pwgui.errors import PwguiError

    assert _range("300", 25.0, "T") == (300.0, None, 25.0)
    assert _range("300:900:50", 25.0, "T") == (300.0, 900.0, 50.0)
    for bad in ("a", "5:1", "1:2:0", "1:2:3:4"):
        with pytest.raises(PwguiError):
            _range(bad, 1.0, "x")
