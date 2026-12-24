# SPDX-License-Identifier: GPL-3.0-or-later
"""The Wannier document (M5 WP7): centres, spreads, convergence and the bands over the DFT
bands, from a replayed real Si run."""

import dataclasses
import sys
from pathlib import Path

import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.qe.options import CalcOptions, PostOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.run.local import RunSpec
from pwgui.core.run.workflow import check_workflow, submit_workflow
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.recipes import plan_workflow
from pwgui.core.workflow.wannier_data import load_wannier
from pwgui.gui.documents.wannier import WannierDocument, deviation_text
from pwgui.gui.main_window import MainWindow

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(sys.platform == "win32", reason="the fake programs are POSIX scripts"),
]
DATA = Path(__file__).parents[1] / "data"


@pytest.fixture
def finished(fake_qe, post_run, tmp_path, monkeypatch):
    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("si-wannier")))
    lib = PseudoLibrary([DATA / "pseudos"])
    lib.refresh()
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    calc = build_pw(
        s, {"Si": lib.get("Si.pbe-n-kjpaw_psl.1.0.0.UPF")}, CalcOptions(occupations="fixed")
    )
    wf = plan_workflow(calc, ["wannier"], PostOptions(wannier_kspacing=0.6))
    cfg = Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"))
    job = submit_workflow(wf, tmp_path / "wf", cfg, RunSpec())
    assert job.wait(timeout_s=60) == "done"
    check_workflow(tmp_path / "wf")  # writes the analysis
    return tmp_path / "wf"


def test_document(qtbot, finished) -> None:
    data = load_wannier(finished)
    doc = WannierDocument(data, finished)
    qtbot.addWidget(doc)
    assert "4 Wannier functions" in doc.summary.text()
    assert "total spread 6.440 Å²" in doc.summary.text()
    assert doc.table.rowCount() == 4
    assert doc.table.item(0, 4).text() == "1.6100"
    xs, ys = doc.spread_plot.series()
    assert len(xs) == 61
    assert ys[0] > ys[-1]
    curves = doc.band_plot.curves()
    assert set(curves) == {"Wannier", "DFT"}
    assert len(curves["Wannier"][0]) == 45
    assert [t for _, t in doc.band_plot.x_ticks()][:3] == ["G", "X", "W"]
    assert "largest deviation 337.0 meV" in doc.deviation.text()
    assert "all bands" in deviation_text(data)
    assert doc.view.centres is not None
    assert len(doc.view.centres) == 4
    doc.dispose()


def test_main_window_opens_it(qtbot, finished) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    window.open_wannier(finished, "Si")
    qtbot.waitUntil(lambda: bool(window.wannier_documents()), timeout=10000)
    (doc,) = window.wannier_documents()
    assert window.tab_title(doc) == "Wannier: Si"
    window.close_tab(window.documents.indexOf(doc))
    assert not window.wannier_documents()


def test_optics_document(qtbot, fake_qe, post_run, tmp_path, monkeypatch) -> None:
    from pwgui.core.workflow.optics_data import load_optics
    from pwgui.gui.documents.optics import OpticsDocument

    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("si-optics")))
    lib = PseudoLibrary([DATA / "pseudos"])
    lib.refresh()
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    calc = build_pw(s, {"Si": lib.get("Si_ONCV_PBE-1.2.upf")}, CalcOptions(occupations="fixed"))
    cfg = Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"))
    job = submit_workflow(plan_workflow(calc, ["optics"]), tmp_path / "wf", cfg, RunSpec())
    assert job.wait(timeout_s=60) == "done"
    check_workflow(tmp_path / "wf")
    data = load_optics(tmp_path / "wf")
    assert data.energies_ev is not None
    assert not data.metal
    doc = OpticsDocument(data, tmp_path / "wf")
    qtbot.addWidget(doc)
    assert "insulator" in doc.summary.text()
    assert set(doc.plot.curves()) == {"x", "y", "z"}
    assert len(doc.plot.curves()["x"][0]) == 151
    doc.quantity.setCurrentIndex(doc.quantity.findData("loss"))
    assert doc.current_key() == "loss"
    assert doc.table.item(0, 0).text() == "ε₁(0)"
    assert doc.note.isHidden()  # QE 7.5 needs no correction
    told = OpticsDocument(dataclasses.replace(data, note="corrected"), tmp_path / "wf")
    qtbot.addWidget(told)
    assert not told.note.isHidden()
    window = MainWindow()
    qtbot.addWidget(window)
    window.open_optics(tmp_path / "wf", "Si")
    qtbot.waitUntil(lambda: bool(window.optics_documents()), timeout=10000)


@pytest.mark.parametrize(
    ("prop", "case", "keys"),
    [
        ("tddfpt", "ch4-tddfpt", ["strength", "alpha", "alpha_re"]),
        ("eels", "si-eels", ["loss", "eps1", "eps2"]),
    ],
)
def test_tddfpt_document(prop, case, keys, qtbot, fake_qe, post_run, tmp_path, monkeypatch) -> None:
    from pwgui.core.qe.kpoints import KGamma
    from pwgui.core.workflow.tddfpt_data import load_tddfpt
    from pwgui.gui.documents.tddfpt import TddfptDocument

    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run(case)))
    lib = PseudoLibrary([DATA / "pseudos"])
    lib.refresh()
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    options = CalcOptions(occupations="fixed", kpoints=KGamma() if prop == "tddfpt" else None)
    calc = build_pw(s, {"Si": lib.get("Si_ONCV_PBE-1.2.upf")}, options)
    cfg = Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"))
    job = submit_workflow(plan_workflow(calc, [prop]), tmp_path / "wf", cfg, RunSpec())
    assert job.wait(timeout_s=60) == "done"
    check_workflow(tmp_path / "wf")
    data = load_tddfpt(tmp_path / "wf")
    assert data.energies_ev is not None
    doc = TddfptDocument(data, tmp_path / "wf")
    qtbot.addWidget(doc)
    assert [doc.quantity.itemData(i) for i in range(doc.quantity.count())] == keys
    for i in range(doc.quantity.count()):
        doc.quantity.setCurrentIndex(i)
        curves = doc.plot.curves()
        assert curves
        assert all(len(v[0]) == len(data.energies_ev) for v in curves.values())
    assert (
        ("EELS" in doc.summary.text())
        or ("Lanczos" in doc.summary.text())
        or "q =" in doc.summary.text()
    )
    window = MainWindow()
    qtbot.addWidget(window)
    window.open_tddfpt(tmp_path / "wf", "w")
    qtbot.waitUntil(lambda: bool(window.tddfpt_documents()), timeout=10000)


def test_bader_document(qtbot, fake_qe, post_run, tmp_path, monkeypatch) -> None:
    from ase.spacegroup import crystal

    from pwgui.core.workflow.bader_data import load_bader
    from pwgui.gui.documents.bader import BaderDocument

    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("na2o-bader")))
    lib = PseudoLibrary([DATA / "pseudos"])
    lib.refresh()
    atoms = crystal(
        ["Na", "O"],
        [(0.25, 0.25, 0.25), (0, 0, 0)],
        spacegroup=225,
        cellpar=[5.55] * 3 + [90] * 3,
        primitive_cell=True,
    )
    calc = build_pw(
        Structure.from_ase(atoms, label="Na2O"),
        {"Na": lib.get("Na.pbe-spn-kjpaw_psl.1.0.0.UPF"), "O": lib.get("O.pz-us-v1.UPF")},
        CalcOptions(occupations="fixed"),
    )
    cfg = Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"), bader_bin_dir=fake_qe)
    job = submit_workflow(plan_workflow(calc, ["bader"]), tmp_path / "wf", cfg, RunSpec())
    assert job.wait(timeout_s=60) == "done"
    check_workflow(tmp_path / "wf")
    doc = BaderDocument(load_bader(tmp_path / "wf"), tmp_path / "wf")
    qtbot.addWidget(doc)
    rows = doc.rows()
    assert [r[1] for r in rows] == ["Na", "Na", "O"]
    assert rows[0][4].startswith("+0.8")  # Na is a cation
    assert rows[2][4].startswith("-1.7")  # O is an anion
    assert "all-electron" in doc.summary.text()
    window = MainWindow()
    qtbot.addWidget(window)
    window.open_bader(tmp_path / "wf", "w")
    qtbot.waitUntil(lambda: bool(window.bader_documents()), timeout=10000)


def test_transport_document(qtbot, fake_qe, post_run, tmp_path, monkeypatch) -> None:
    from pwgui.core.workflow.transport_data import load_transport
    from pwgui.gui.documents.transport import TransportDocument

    monkeypatch.setenv("PWGUI_FAKE_STEPS", str(post_run("si-transport")))
    lib = PseudoLibrary([DATA / "pseudos"])
    lib.refresh()
    s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
    calc = build_pw(s, {"Si": lib.get("Si_ONCV_PBE-1.2.upf")}, CalcOptions(occupations="fixed"))
    cfg = Config(qe_bin_dir=fake_qe, mpirun=str(fake_qe / "mpirun"), boltztrap2_bin_dir=fake_qe)
    job = submit_workflow(plan_workflow(calc, ["transport"]), tmp_path / "wf", cfg, RunSpec())
    assert job.wait(timeout_s=60) == "done"
    check_workflow(tmp_path / "wf")
    doc = TransportDocument(load_transport(tmp_path / "wf"), tmp_path / "wf")
    qtbot.addWidget(doc)
    assert "relaxation-time" in doc.summary.text()
    assert set(doc.plot.curves()) == {"300 K", "600 K"}
    for i in range(doc.quantity.count()):
        doc.quantity.setCurrentIndex(i)
        assert len(doc.plot.curves()) == 2
    doc.direction.setCurrentIndex(doc.direction.findData("2"))
    assert doc.table.rowCount() == 2
    assert doc.table.item(0, 0).text() == "300"
    window = MainWindow()
    qtbot.addWidget(window)
    window.open_transport(tmp_path / "wf", "w")
    qtbot.waitUntil(lambda: bool(window.transport_documents()), timeout=10000)
