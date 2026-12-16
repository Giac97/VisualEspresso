# SPDX-License-Identifier: GPL-3.0-or-later
"""Hubbard U in the GUI (M5 WP5): the Workflows menu, a run with the fake hp.x, its results
document and "Use Computed U"."""

import sys
from pathlib import Path

import pytest
from PySide6.QtWidgets import QDialog

from pwgui.core.qe.options import CalcOptions, build_pw
from pwgui.core.qe.pw_input import HubbardSpec
from pwgui.core.run.local import RunSpec
from pwgui.core.workflow.recipes import plan_from_options
from pwgui.gui.dialogs.calc_setup import CalculationSetupDialog
from pwgui.gui.documents.hubbard import HubbardDocument
from tests.gui.test_convergence import window  # noqa: F401  (fixture)

pytestmark = [
    pytest.mark.gui,
    pytest.mark.skipif(sys.platform == "win32", reason="fake programs are POSIX scripts"),
]

FE_TABLE = Path(__file__).parents[1] / "data" / "qe" / "hp" / "fe-bcc.Hubbard_parameters.dat"


def test_hubbard_u_from_the_menu_to_a_new_calculation(qtbot, window, monkeypatch, tmp_path):  # noqa: F811
    seen = []

    def fake_exec(dialog) -> int:
        check = dialog.property_checks["hubbard_u"]
        seen.append((check.isChecked(), check.isEnabled(), dialog.options()))
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(CalculationSetupDialog, "exec", fake_exec)
    doc = window.open_example("Si (diamond)")
    window.workflow_actions["Hubbard U (hp.x)"].trigger()
    (ticked, enabled, _options) = seen.pop()
    assert ticked  # and available once the DFT+U section lists a manifold:
    assert not enabled

    table = tmp_path / "si.dat"
    table.write_text(FE_TABLE.read_text().replace("  Fe  ", "  Si  ").replace("3d", "3p"))
    monkeypatch.setenv("PWGUI_FAKE_HP_DAT", str(table))
    library = window.pseudo_library()
    options = CalcOptions(properties=("hubbard_u",), hubbard=HubbardSpec(u={("Si", "3p"): 0.0}))
    calc = build_pw(doc.structure, {"Si": library.choose("Si")}, options)
    job = window.submit_workflow(plan_from_options(calc, options, "Si U"), RunSpec(), "Si U")
    qtbot.waitUntil(lambda: job.finished, timeout=60000)
    assert job.status == "done", job.message
    window.open_workflow_step(job, "hp")
    qtbot.waitUntil(lambda: bool(window.hubbard_documents()), timeout=10000)
    (hubbard,) = window.hubbard_documents()
    assert isinstance(hubbard, HubbardDocument)
    assert window.tab_title(hubbard) == "Hubbard U: Si U"
    assert "3×3×3 q-points  ·  ortho-atomic projectors" in hubbard.summary.text()
    assert [hubbard.kinds.item(0, c).text() for c in range(4)] == ["Si", "3p", "5.358", "1"]
    assert hubbard.sites.rowCount() == 1
    assert hubbard.warnings.isHidden()

    window.act_hubbard_results.trigger()  # the current document's workflow, read again
    qtbot.waitUntil(
        lambda: bool(window.hubbard_documents()) and window.hubbard_documents()[0] is not hubbard,
        timeout=10000,
    )
    (hubbard,) = window.hubbard_documents()
    assert hubbard.use_button.isEnabled()
    hubbard.use_button.click()
    (_ticked, _enabled, revised) = seen.pop()
    assert revised.hubbard == HubbardSpec(u={("Si", "3p"): 5.358})
    assert revised.properties == ()
    assert revised.scf.conv_thr_ev is None  # not hp.x's tight threshold
