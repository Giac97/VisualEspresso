# SPDX-License-Identifier: GPL-3.0-or-later
"""A phase diagram end to end with a deterministic pw.x stand-in (synthetic Fe-O EAM, see
``tests/fakes/eam``): the slabs run through the job manager, "Run Missing References" queues the
O₂ molecule and the Fe bulk with the slabs' method, and the diagram's crossing equals the value
computed by hand from the three energies (decision: the plan's Pt(111)/O test, minus QE)."""

import sys
from pathlib import Path

import pytest
from ase.build import add_adsorbate, bcc100
from ase.data import reference_states  # noqa: F401  (ASE knows Fe is bcc)
from PySide6.QtWidgets import QDialog

from pwgui.core.project.store import Project
from pwgui.core.qe.options import CalcOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.run.local import RunSpec
from pwgui.core.structure.model import Structure
from pwgui.core.thermo.gases import delta_mu_ev
from pwgui.gui.dialogs.builders import MoleculeDialog
from pwgui.gui.main_window import MainWindow
from pwgui.units import K_BOLTZMANN_EV

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(sys.platform == "win32", reason="the stand-in pw.x is a POSIX script"),
]

DATA = Path(__file__).parents[1] / "data"
A_FE = 2.87


@pytest.fixture
def window(qtbot, eam_qe, monkeypatch):
    monkeypatch.setenv("PWGUI_QE_BIN_DIR", str(eam_qe))
    w = MainWindow()
    w.config = w.config.with_value("qe.bin_dir", str(eam_qe))
    qtbot.addWidget(w)
    yield w
    w.job_manager.stop_all()
    w.close_project()


def slab(oxygen: bool) -> Structure:
    s = bcc100("Fe", size=(2, 2, 5), a=A_FE, vacuum=8.0, orthogonal=True)
    if oxygen:
        top = s.copy()
        add_adsorbate(top, "O", 1.1, "hollow")
        x, y = top.positions[-1, :2]
        s = top
        s.append("O")
        s.positions[-1] = (x, y, s.positions[:-1, 2].min() - 1.1)  # the mirror site below
    return Structure.from_ase(s, label="Fe(100) + O" if oxygen else "Fe(100)")


def wait_finished(qtbot, project, ids) -> None:
    qtbot.waitUntil(
        lambda: all(project.get_calculation(i).status == "finished" for i in ids), timeout=90000
    )


def test_run_missing_references_and_the_diagram_matches_the_hand_calculation(
    qtbot, window, tmp_path, monkeypatch
) -> None:
    library = PseudoLibrary([DATA / "pseudos"])
    library.refresh()
    pseudos = {
        "Fe": library.get("Fe.pbe-spn-rrkjus_psl.1.0.0.UPF"),
        "O": library.get("O.pz-us-v1.UPF"),
    }
    project = Project.create(tmp_path / "feo")
    window.set_project(project)
    window._pseudo_library = library
    options = CalcOptions(spin="off", kspacing=1.5)
    ids = {}
    for oxygen in (False, True):
        structure = slab(oxygen)
        calc = build_pw(structure, {e: pseudos[e] for e in structure.elements}, options)
        job = window.submit_job(calc, RunSpec(), structure.label)
        ids[oxygen] = job.project_calc[1]
    wait_finished(qtbot, project, ids.values())

    doc = window.open_phase_diagram()
    assert doc is not None
    for oxygen in (False, True):
        doc.set_phase(ids[oxygen], surfaces=2)
    assert list(doc._rows) == ["Fe", "O"]
    doc.set_reservoir("Fe", "solid")
    doc.set_reservoir("O", "O2")  # a gas with no run yet
    doc.set_axis("x", "p.O", -25.0, 5.0, 61)
    doc.temperature.setValue(600.0)

    # nothing to compute without references; the button queues them
    doc.compute()
    assert "thermo.missing_reference" in [i.code for i in doc.issues()]
    asked = []
    monkeypatch.setattr(window, "ask_run_references", lambda labels: asked.append(labels) or True)
    doc.references_button.click()
    assert sorted(asked[0]) == ["Fe bulk", "O2 in a box (reference)"]
    assert set(doc.pending_references) == {"Fe", "O"}
    wait_finished(qtbot, project, doc.pending_references.values())

    doc.compute()
    errors = [i for i in doc.issues() if i.level == "error"]
    assert errors == [], [str(i) for i in errors]
    assert not doc.pending_references  # picked up
    # the O₂ run is spin-polarized, the slabs are not: said, not blocked
    assert "thermo.spin_differs" in [i.code for i in doc.issues()]

    energy = {k: project.get_calculation(v).energy_ev for k, v in ids.items()}
    e_o2 = project.get_calculation(doc.spec().reservoirs[1].reference).energy_ev
    kt = K_BOLTZMANN_EV * 600.0
    # Ω_clean = Ω_O when E_c = E_o - 2 μ_O, μ_O = (E_O2 + Δμ_O2(T) + kT ln p) / 2
    log10_p = ((energy[True] - energy[False] - e_o2) - float(delta_mu_ev("O2", 600.0))) / (
        kt * 2.302585092994046
    )
    ((below, above, value, _),) = doc.crossings()
    assert value == pytest.approx(log10_p, abs=1e-6)
    assert -25.0 < log10_p < 5.0  # inside the scanned range, so the crossing exists
    assert (below, above) == ("Fe(100)", "Fe(100) + O")  # clean at low p, oxygen at high p

    # two axes: a map of T against p, the boundary follows the same formula
    doc.set_axis("x", "p.O", -25.0, 5.0, 31)
    doc.set_axis("y", "T", 400.0, 1000.0, 7)
    doc.compute()
    assert doc.map.boundaries()
    for logp, temperature in doc.map.boundaries():
        want = ((energy[True] - energy[False] - e_o2) - float(delta_mu_ev("O2", temperature))) / (
            K_BOLTZMANN_EV * temperature * 2.302585092994046
        )
        assert logp == pytest.approx(want, abs=1e-6)


def test_molecule_dialog_builds_and_opens_in_a_project(
    qtbot, window, tmp_path, monkeypatch
) -> None:
    def fake_exec(dialog: MoleculeDialog) -> int:
        dialog.set_molecule("CO", 13.0)
        assert dialog.issues() == []
        dialog._accept()
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(MoleculeDialog, "exec", fake_exec)
    built = window.open_builder("molecule")
    assert built is not None
    assert built.formula in ("CO", "OC")
    assert built.cell[0, 0] == pytest.approx(1.13 + 26.0, abs=0.05)
    assert window.build_actions["molecule"].isEnabled()  # needs no structure
    dialog = MoleculeDialog(window)
    qtbot.addWidget(dialog)
    dialog.set_molecule("Xx9")
    assert [i.code for i in dialog.issues()] == ["build.molecule"]
    assert dialog.structure() is None
    dialog.set_molecule("O2", 8.0)
    assert [i.code for i in dialog.issues()] == ["build.vacuum"]
    assert dialog.structure() is not None
