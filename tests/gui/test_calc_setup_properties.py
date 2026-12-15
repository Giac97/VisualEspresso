# SPDX-License-Identifier: GPL-3.0-or-later
"""The setup dialog's Properties section (M2 WP6): a view of CalcOptions.properties and
PostOptions, one preview tab per workflow step, step issues keyed by property, and Run/Export of
the workflow."""

import sys

import pytest
from ase.build import bulk, fcc111
from PySide6.QtGui import QGuiApplication

from pwgui.config import Config
from pwgui.core.qe.options import CalcOptions
from pwgui.core.structure.model import Structure
from pwgui.gui.dialogs.calc_setup import CalculationSetupDialog

pytestmark = pytest.mark.gui


def si() -> Structure:
    return Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")


@pytest.fixture
def dialog(qtbot):
    d = CalculationSetupDialog(si(), Config.load())
    qtbot.addWidget(d)
    return d


def tabs(d: CalculationSetupDialog) -> list[str]:
    return [d.preview_tabs.tabText(i) for i in range(d.preview_tabs.count())]


def tick(d: CalculationSetupDialog, *props: str) -> None:
    for prop in props:
        d.property_checks[prop].setChecked(True)
    d.refresh()


def issue_label(d: CalculationSetupDialog, key: str) -> str:
    label = d._issue_labels[key]
    return "" if label.isHidden() else label.text()


def test_no_properties_is_the_calculation_alone(dialog) -> None:
    dialog.refresh()
    assert dialog.options().properties == ()
    assert dialog.workflow() is None
    assert tabs(dialog) == ["pw.x"]
    assert not dialog.path_edit.isEnabled()  # settings of unticked properties are unused
    assert not dialog.nscf_kspacing.isEnabled()


def test_band_structure_adds_a_step_with_its_path(dialog) -> None:
    tick(dialog, "bands")
    assert dialog.options().properties == ("bands",)
    assert tabs(dialog) == ["scf", "bands"]
    assert dialog.path_edit.isEnabled()
    assert dialog.path_label.text().startswith("Γ–X–W–K–Γ–L–U–W–L–K | U–X (")
    bands = dialog._step_previews["bands"].toPlainText()
    assert "calculation = 'bands'" in bands
    assert "K_POINTS crystal_b" in bands
    assert dialog.preview.toPlainText() == dialog.calculation().to_text(force=True)
    workflow = dialog.workflow()
    assert [s.name for s in workflow.steps] == ["scf", "bands"]
    # a custom path, and its error inline under the path field
    dialog.path_edit.setText("GX,LG")
    dialog.refresh()
    assert dialog.path_label.text().startswith("Γ–X | L–Γ (")
    assert dialog.options().post.path == "GX,LG"
    dialog.path_edit.setText("GQ")
    dialog.refresh()
    assert issue_label(dialog, "post.path").startswith("Error: bands step (pw.x):")
    assert "Q" in dialog.path_label.text()
    assert not dialog.export_button.isEnabled()


def test_dos_settings_are_post_options(dialog) -> None:
    tick(dialog, "dos", "pdos")
    dialog.nscf_kspacing.setValue(0.3)
    dialog.dos_broadening.setValue(0.1)
    dialog.dos_step.setValue(0.05)
    dialog._select(dialog.nscf_occupations, "smearing")
    dialog.refresh()
    post = dialog.options().post
    assert (post.nscf_kspacing, post.dos_broadening_ev, post.dos_step_ev) == (0.3, 0.1, 0.05)
    assert post.nscf_occupations == "smearing"
    assert tabs(dialog) == ["scf", "nscf", "dos", "pdos"]
    assert "deltae = 0.05" in dialog._step_previews["dos"].toPlainText().lower()
    assert "&PROJWFC" in dialog._step_previews["pdos"].toPlainText()


def test_set_options_is_the_inverse(qtbot, dialog) -> None:
    tick(dialog, "bands", "pdos", "charge_density", "work_function")
    dialog.path_density.setValue(30)
    dialog.dos_step.setValue(0.02)
    dialog._select(dialog.wf_axis, "2")
    options = dialog.options()
    assert options.post.work_function_axis == 2
    other = CalculationSetupDialog(si(), Config.load())
    qtbot.addWidget(other)
    other.set_options(options)
    assert other.options() == options
    other.set_options(CalcOptions())  # back to the defaults
    assert other.options().properties == ()
    assert tabs(other) == ["pw.x"]


def test_calculation_types_are_shortcuts(dialog) -> None:
    dialog.calc_type.setCurrentIndex(dialog.calc_type.findData("bands"))
    assert dialog.calc_type.currentData() == "scf"  # one model: an SCF with properties
    assert dialog.property_checks["bands"].isChecked()
    assert not dialog.calc_type_note.isHidden()
    dialog.calc_type.setCurrentIndex(dialog.calc_type.findData("dos"))
    assert dialog.calc_type.currentData() == "scf"
    assert dialog.options().properties == ("bands", "dos", "pdos")
    for prop in ("bands", "dos", "pdos"):
        dialog.property_checks[prop].setChecked(False)
    assert dialog.calc_type_note.isHidden()


def test_unavailable_properties_say_why(dialog) -> None:
    tick(dialog, "spin_density")
    check = dialog.property_checks["spin_density"]
    assert not check.isEnabled()
    assert dialog.options().properties == ()  # ticked, but not for this calculation
    assert "spin-polarized" in dialog._unavailable_labels["spin_density"].text()
    dialog._select(dialog.spin, "collinear")
    dialog.refresh()
    assert check.isEnabled()
    assert dialog._unavailable_labels["spin_density"].isHidden()
    assert dialog.options().properties == ("spin_density",)
    assert tabs(dialog) == ["scf", "spin"]
    dialog._select(dialog.calc_type, "md")
    dialog.refresh()
    assert not any(c.isEnabled() for c in dialog.property_checks.values())
    assert tabs(dialog) == ["pw.x"]


def test_step_issues_show_under_their_property(dialog) -> None:
    tick(dialog, "work_function")  # bulk silicon has no vacuum
    text = issue_label(dialog, "property.work_function")
    assert text.startswith("Error: potential step (pp.x):")
    assert any(i.code == "workfunction.no_vacuum" for i in dialog.current_issues)
    assert not dialog.run_button.isEnabled()
    dialog.property_checks["work_function"].setChecked(False)
    dialog.refresh()
    assert issue_label(dialog, "property.work_function") == ""


def test_work_function_of_a_slab(qtbot) -> None:
    slab = Structure.from_ase(fcc111("Al", size=(1, 1, 3), vacuum=6.0), label="Al(111)")
    d = CalculationSetupDialog(slab, Config.load())
    qtbot.addWidget(d)
    tick(d, "work_function")
    assert issue_label(d, "property.work_function") == ""
    assert tabs(d) == ["scf", "potential"]
    assert "plot_num = 11" in d._step_previews["potential"].toPlainText()


def test_steps_after_a_relaxation_are_provisional(dialog) -> None:
    dialog._select(dialog.calc_type, "relax")
    tick(dialog, "bands")
    assert tabs(dialog) == ["relax", "scf", "bands"]
    for name in ("scf", "bands"):
        text = dialog._step_previews[name].toPlainText()
        assert text.startswith("# Written when the relaxation finishes")
    assert not dialog.export_button.isEnabled()
    assert "final structure" in dialog.export_button.toolTip()


def test_copy_input_copies_the_current_tab(dialog) -> None:
    tick(dialog, "bands")
    dialog.preview_tabs.setCurrentIndex(1)
    dialog.copy_button.click()
    assert QGuiApplication.clipboard().text() == dialog._step_previews["bands"].toPlainText()


posix = pytest.mark.skipif(sys.platform == "win32", reason="fake programs are POSIX scripts")


@posix
def test_run_requests_the_workflow(qtbot, fake_qe, monkeypatch) -> None:
    monkeypatch.setenv("PWGUI_QE_BIN_DIR", str(fake_qe))
    d = CalculationSetupDialog(si(), Config.load())
    qtbot.addWidget(d)
    tick(d, "bands", "dos")
    assert d.run_button.isEnabled(), d.run_button.toolTip()
    assert "the 4 steps" in d.run_button.toolTip()
    d.run_button.click()
    calc, _spec = d.run_request
    assert [s.name for s in d.workflow_request.steps] == ["scf", "bands", "nscf", "dos"]
    assert d.workflow_request.root.to_text() == calc.to_text()


@posix
def test_run_needs_every_program(qtbot, fake_qe, monkeypatch, tmp_path) -> None:
    only_pw = tmp_path / "bin"
    only_pw.mkdir()
    (only_pw / "pw.x").symlink_to(fake_qe / "pw.x")
    monkeypatch.setenv("PWGUI_QE_BIN_DIR", str(only_pw))
    d = CalculationSetupDialog(si(), Config.load())
    qtbot.addWidget(d)
    d.refresh()
    assert d.run_button.isEnabled(), d.run_button.toolTip()
    tick(d, "pdos")
    assert not d.run_button.isEnabled()
    assert d.run_button.toolTip().startswith("projwfc.x was not found")


def test_export_writes_the_workflow_deck(qtbot, dialog, tmp_path) -> None:
    tick(dialog, "bands", "charge_density")
    written = []
    dialog.export_to(tmp_path / "deck", on_done=written.append)
    qtbot.waitUntil(lambda: bool(written), timeout=10000)
    deck = written[0]
    assert (deck / "steps" / "bands" / "pw.in").exists()
    assert (deck / "steps" / "bands" / "kpath.json").exists()
    assert (deck / "steps" / "density" / "pp.in").exists()
    assert "bands" in (deck / "run.sh").read_text()
