# SPDX-License-Identifier: GPL-3.0-or-later
"""The setup dialog's Properties section (M2 WP6): a view of CalcOptions.properties and
PostOptions, one preview tab per workflow step, step issues keyed by property, and Run/Export of
the workflow."""

import dataclasses
import sys

import pytest
from ase import Atoms
from ase.build import bulk, fcc111
from PySide6.QtGui import QGuiApplication

from pwgui.config import Config
from pwgui.core.qe.options import CalcOptions, PostOptions
from pwgui.core.qe.pw_input import HubbardSpec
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
    assert "spin-polarized" not in dialog._unavailable_labels["spin_density"].text()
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
    assert d._unavailable_labels["bands"].isHidden()  # pw.x is here
    # projwfc.x is not: PDOS stays available for a deck (decision D8, as built) and says so
    note = d._unavailable_labels["pdos"]
    assert not note.isHidden()
    assert note.text().startswith("Export only: projwfc.x not found in")
    assert "Preferences → Quantum ESPRESSO" in note.text()
    tick(d, "pdos")
    assert d.options().properties == ("pdos",)
    assert not d.run_button.isEnabled()
    assert d.run_button.toolTip().startswith("projwfc.x not found")
    assert d._export_blocker() is None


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


# ---------------------------------------------------------------------- Hubbard U (M5 WP5)
def oxide() -> Structure:
    """Rock-salt FeO (primitive), O listed first: hp.x needs Fe first."""
    a = 4.33
    cell = [[0, a / 2, a / 2], [a / 2, 0, a / 2], [a / 2, a / 2, 0]]
    atoms = Atoms("OFe", positions=[[0, 0, 0], [a / 2, a / 2, a / 2]], cell=cell, pbc=True)
    atoms.set_initial_magnetic_moments([0, 4])
    return Structure.from_ase(atoms, label="FeO")


def test_hubbard_u_property(qtbot) -> None:
    from pwgui.gui.dialogs.calc_setup import CHI_THRESHOLDS

    d = CalculationSetupDialog(oxide(), Config.load())
    qtbot.addWidget(d)
    d.refresh()
    check = d.property_checks["hubbard_u"]
    assert check.isEnabled()  # Fe has a d shell
    assert not d.hubbard_box.isChecked()
    assert not d.hp_q_spacing.isEnabled()  # settings of an unticked property
    tick(d, "hubbard_u")
    # no manifold was listed: DFT+U lists Fe 3d at U = 0, where it can be edited
    assert d.hubbard_spec() == HubbardSpec("ortho-atomic", {("Fe", "3d"): 0.0})
    assert d.hp_q_spacing.isEnabled()
    assert tabs(d) == ["scf", "hp"]
    root = d.preview.toPlainText()  # what runs: Fe first, U seeded, tight SCF
    positions = root.split("ATOMIC_POSITIONS crystal\n")[1].splitlines()
    assert positions[0].split()[0] == "Fe"
    assert "  U Fe-3d 0.0001\n" in root
    assert "conv_thr = 1.0d-10" in root
    assert d.hp_q_mesh.text() == "3×3×3"
    hp = d.rendered["hp"].text
    assert "nq1 = 3" in hp
    assert "conv_thr_chi = 1.0d-6" in hp
    d.hp_q_spacing.setValue(2.0)
    d.hp_conv_thr_chi.setCurrentIndex(d.hp_conv_thr_chi.findData(CHI_THRESHOLDS[-1][0]))
    d.refresh()
    assert d.hp_q_mesh.text() == "2×2×2"
    post = d.options().post
    assert (post.hp_q_spacing, post.hp_conv_thr_chi) == (2.0, 1e-8)
    assert "conv_thr_chi = 1.0d-8" in d.rendered["hp"].text
    assert [i.code for i in d.current_issues if i.level == "error"] == []
    other = CalculationSetupDialog(oxide(), Config.load())
    qtbot.addWidget(other)
    options = d.options()
    other.set_options(
        dataclasses.replace(options, post=dataclasses.replace(options.post, hp_conv_thr_chi=3e-7))
    )
    assert other.options().properties == ("hubbard_u",)
    assert other.options().post.hp_conv_thr_chi == 3e-7  # not a choice: added
    assert other.options().post.hp_q_spacing == 2.0


def test_hubbard_u_keeps_listed_manifolds(qtbot) -> None:
    d = CalculationSetupDialog(oxide(), Config.load())
    qtbot.addWidget(d)
    d.hubbard_box.setChecked(True)
    d.add_hubbard_row("Fe", "3d", 4.3)
    d.add_hubbard_row("O", "2p", 0.0)
    tick(d, "hubbard_u")
    assert d.hubbard_spec() == HubbardSpec("ortho-atomic", {("Fe", "3d"): 4.3, ("O", "2p"): 0.0})
    silicon = CalculationSetupDialog(si(), Config.load())
    qtbot.addWidget(silicon)
    silicon.refresh()
    assert not silicon.property_checks["hubbard_u"].isEnabled()  # no d or f shell
    assert "DFT+U" in silicon._unavailable_labels["hubbard_u"].text()


def test_sections_scroll_instead_of_growing_the_dialog(dialog) -> None:
    """The tallest section (Properties) once made the dialog taller than a laptop screen."""
    from PySide6.QtWidgets import QScrollArea

    titles = [dialog.nav.item(i).text() for i in range(dialog.nav.count())]
    assert isinstance(dialog.pages.widget(titles.index("Properties")), QScrollArea)
    assert dialog.minimumSizeHint().height() < 600
    dialog.show_properties(["bands"])  # a field still leads to its section
    assert dialog.nav.currentItem().text() == "Properties"


def test_wannier_property(dialog) -> None:
    check = dialog.property_checks["wannier"]
    assert check.isEnabled()
    assert not dialog.w90_mode.isEnabled()  # settings of an unticked property
    dialog._select(dialog.occupations, "fixed")  # an insulator: isolated SCDM on 4 bands
    tick(dialog, "wannier")
    assert dialog.w90_mode.isEnabled()
    assert tabs(dialog) == ["scf", "wnscf", "w90pp", "pw2wan", "w90", "wbands"]
    assert "num_wann = 4" in dialog.rendered["w90pp"].text
    assert "scdm_entanglement = 'isolated'" in dialog.rendered["pw2wan"].text
    assert "nosym = .true." in dialog.rendered["wnscf"].text
    dialog.w90_kspacing.setValue(0.8)
    dialog.w90_projections.setText("Si:sp3; Si:s")
    dialog._select(dialog.w90_mode, "projections")
    dialog.w90_num_wann.setValue(4)
    dialog.refresh()
    post = dialog.options().post
    assert (post.wannier_mode, post.wannier_kspacing, post.wannier_num_wann) == (
        "projections",
        0.8,
        4,
    )
    assert post.wannier_projections == ("Si:sp3", "Si:s")
    assert "begin projections\nSi:sp3\nSi:s\nend projections" in dialog.rendered["w90pp"].text
    # set_options is the inverse
    dialog.set_options(dataclasses.replace(dialog.options(), properties=("wannier",), post=post))
    assert dialog.w90_projections.text() == "Si:sp3; Si:s"
    assert dialog.w90_num_wann.value() == 4


def test_wannier_entangled_fit_is_a_step_and_a_checkbox(dialog) -> None:
    dialog._select(dialog.occupations, "smearing")
    tick(dialog, "wannier")
    dialog.w90_num_wann.setValue(8)
    dialog.refresh()
    assert tabs(dialog) == ["scf", "wnscf", "wproj", "w90pp", "pw2wan", "w90", "wbands"]
    dialog.w90_fit.setChecked(False)
    dialog.refresh()
    assert "wproj" not in tabs(dialog)
    assert not dialog.options().post.wannier_fit
    dialog.set_options(dataclasses.replace(dialog.options(), post=PostOptions()))
    assert dialog.w90_fit.isChecked()


def test_wannier_needs_an_unpolarized_calculation(dialog) -> None:
    dialog._select(dialog.spin, "collinear")
    dialog.refresh()
    check = dialog.property_checks["wannier"]
    assert not check.isEnabled()
    assert "Spin treatment" in dialog._unavailable_labels["wannier"].text()


def test_options_without_a_field_survive_the_dialog(dialog) -> None:
    """An option no field shows must not fall back to its default when a run is revised."""
    post = PostOptions(bader_method="weight", wannier_win={"num_iter": 500}, optics_shift_ev=0.6)
    dialog.set_options(CalcOptions(post=post))
    assert dialog.options().post == post


def test_a_temperature_that_is_no_number_is_an_error_not_dropped(dialog) -> None:
    dialog.tr_temperatures.setText("300, 600,")
    assert dialog.post_options().transport_temperatures == (300.0, 600.0)
    dialog.tr_temperatures.setText("300 K, 600")
    assert dialog.post_options().transport_temperatures == ()
