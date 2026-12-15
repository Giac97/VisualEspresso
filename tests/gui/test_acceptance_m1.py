# SPDX-License-Identifier: GPL-3.0-or-later
"""M1 acceptance (WP10): from a CIF to a relaxed structure through the GUI only.

1. import a CIF (the only file dialog); 2. create a project; 3. set vc-relax at Normal
precision; 4. Run; 5. the monitor shows the ionic steps; 6. the results document shows the final
energy and lattice; 7. the final structure is in the project, under its calculation.

The fake pw.x replays a real pw.x 7.5 vc-relax of Si strained by 2 % (``si-vcrelax.out``) and
its ``data-file-schema.xml``. No text is typed anywhere.
"""

import math
import sys
from pathlib import Path

import ase.io
import pytest
from ase.build import bulk

from pwgui.core.qe.pw_out import read_pw_out
from pwgui.core.qe.results import read_pw_xml
from pwgui.gui import main_window as main_window_module
from pwgui.gui.dialogs.calc_setup import CalculationSetupDialog
from pwgui.gui.main_window import MainWindow

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(sys.platform == "win32", reason="fake pw.x is a POSIX script"),
]
DATA = Path(__file__).parents[1] / "data"
OUT = DATA / "qe" / "out" / "si-vcrelax.out"
XML = DATA / "qe" / "xml" / "si-vcrelax.xml"


def rows(table) -> dict[str, list[str]]:
    return {
        table.item(r, 0).text(): [table.item(r, c).text() for c in range(1, table.columnCount())]
        for r in range(table.rowCount())
    }


def test_from_cif_to_relaxed_structure(qtbot, fake_qe, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_QE_BIN_DIR", str(fake_qe))
    monkeypatch.setenv("PWGUI_PSEUDO_DIRS", str(DATA / "pseudos"))
    monkeypatch.setenv("PWGUI_FAKE", f"replay:{OUT}")
    monkeypatch.setenv("PWGUI_FAKE_XML", str(XML))
    expected = read_pw_out(OUT)
    final = read_pw_xml(XML)
    cif = tmp_path / "si-strained.cif"
    ase.io.write(cif, bulk("Si", "diamond", a=5.431 * 1.02), format="cif")

    window = MainWindow()
    qtbot.addWidget(window)

    # 1. import the CIF through File → Import Structure
    monkeypatch.setattr(
        main_window_module.QFileDialog, "getOpenFileName", lambda *a, **k: (str(cif), "")
    )
    window.act_import.trigger()
    doc = window.current_structure()
    assert doc is not None
    assert doc.structure.formula == "Si2"

    # 2. a project: the open structure joins it
    project = window.new_project(tmp_path / "Silicon")
    assert project is not None
    (imported,) = project.list_structures()
    assert imported.id == doc.structure.id

    # 3.-4. vc-relax at Normal precision, then Run (the dialog is modal: drive it from exec)
    def setup(dialog: CalculationSetupDialog) -> int:
        dialog.calc_type.setCurrentIndex(dialog.calc_type.findData("vc-relax"))
        dialog.precision.setCurrentIndex(dialog.precision.findData("normal"))
        issues = [dialog.issues.item(i).text() for i in range(dialog.issues.count())]
        assert dialog.run_button.isEnabled(), issues
        dialog.run_button.click()
        return dialog.result()

    monkeypatch.setattr(CalculationSetupDialog, "exec", setup)
    window.act_new_calc.trigger()
    (job,) = window.job_manager.jobs
    assert job.calc.get("control", "calculation") == "vc-relax"

    # 5. the monitor, from the Jobs panel, shows the ionic steps
    window.jobs.table.selectRow(0)
    window.jobs.monitor_button.click()
    (monitor,) = window.monitor_documents()
    qtbot.waitUntil(lambda: job.finished, timeout=20000)
    assert job.status == "done", job.message
    n = len(expected.steps)
    assert monitor.steps_table.rowCount() == n
    _, pressures = monitor.plots["pressure"].series()
    assert pressures == pytest.approx([s.pressure_gpa for s in expected.steps])

    # 6. the results document, opened from the project tree
    (record,) = window.project.list_calculations()
    qtbot.waitUntil(lambda: window.project.get_calculation(record.id).status == "finished")
    window.refresh_project()
    window.explorer.calculation_menu(record.id).actions()[0].trigger()  # Open
    (results,) = window.results_documents()
    qtbot.waitUntil(lambda: results.files_loaded, timeout=10000)
    summary = rows(results.summary_table)
    assert summary["Total energy"] == [f"{final.energy_ev:.6f}", "eV"]
    geometry = rows(results.geometry_table)
    a_before, a_after = (float(v) for v in geometry["a (Å)"][:2])
    assert a_before == pytest.approx(5.431 * 1.02 / math.sqrt(2), abs=1e-4)
    assert a_after == pytest.approx(final.structure.cellpar()[0], abs=1e-4)
    assert 5.44 < a_after * math.sqrt(2) < 5.50  # conventional lattice constant, PBE PAW

    # 7. the final structure is in the project, under its calculation
    record = window.project.get_calculation(record.id)
    final_id = record.results["final_structure_id"]
    relaxed = window.project.get_structure(final_id)
    assert relaxed.provenance["parent"] == imported.id
    assert relaxed.provenance["calculation"] == record.id
    assert relaxed.cellpar() == pytest.approx(final.structure.cellpar(), abs=1e-8)
    tree = window.explorer.item_texts(window.explorer.structures)
    assert tree[0] == "si-strained  ·  Si2"  # named after the file
    assert tree[1].startswith("  si-strained  ·  done  ·  E = ")
    assert tree[2] == "    si-strained (final)  ·  Si2"
    window.close_project()
