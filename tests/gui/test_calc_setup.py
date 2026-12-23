# SPDX-License-Identifier: GPL-3.0-or-later
import itertools

import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.core.structure.model import Structure
from pwgui.gui.dialogs.calc_setup import CALCULATION_TYPES, CalculationSetupDialog

pytestmark = pytest.mark.gui


@pytest.fixture
def dialog(qtbot):
    d = CalculationSetupDialog(
        Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si"), Config.load()
    )
    qtbot.addWidget(d)
    return d


def section_names(d: CalculationSetupDialog) -> list[str]:
    return [d.nav.item(i).text() for i in range(d.nav.count())]


def test_sections(dialog) -> None:
    assert dialog.pages.count() == dialog.nav.count()
    assert section_names(dialog) == [
        "Calculation",
        "Hamiltonian",
        "Precision",
        "SCF",
        "Relaxation & MD",
        "Properties",
        "Pseudopotentials",
        "Resources",
        "Expert",
    ]


def test_default_parameters_and_preview(dialog) -> None:
    p = dialog.parameters()
    assert p["control"]["calculation"] == "scf"
    assert p["system"]["ecutrho"] >= 4 * p["system"]["ecutwfc"]
    assert "ions" not in p
    assert "cell" not in p
    text = dialog.preview.toPlainText()
    assert "&SYSTEM" in text
    assert "ecutwfc" in text
    assert "K_POINTS automatic" in text
    assert "Si.pbe-n-kjpaw_psl.1.0.0.UPF" in text  # pseudo found by element prefix


def test_vc_relax_enables_cell(dialog) -> None:
    dialog.calc_type.setCurrentIndex(dialog.calc_type.findData("vc-relax"))
    assert dialog.relax_box.isEnabled()
    assert dialog.cell_dofree.isEnabled()
    assert not dialog.md_box.isEnabled()
    p = dialog.parameters()
    assert p["ions"]["ion_dynamics"] == "bfgs"
    assert p["cell"]["cell_dofree"] == "all"


def test_planned_types_are_disabled(dialog) -> None:
    model = dialog.calc_type.model()
    for i, (kind, _text, milestone) in enumerate(CALCULATION_TYPES):
        assert dialog.calc_type.itemData(i) == kind
        assert model.item(i).isEnabled() == (milestone is None), kind


def test_inline_error_for_small_ecutrho(dialog) -> None:
    dialog.ecutwfc.setValue(60)
    dialog.ecutrho.setValue(120)
    dialog.refresh()
    label = dialog._issue_labels["system.ecutrho"]
    assert not label.isHidden()
    assert label.text().startswith("Error:")
    assert any("ecutrho" in dialog.issues.item(i).text() for i in range(dialog.issues.count()))


def test_precision_level_changes_kspacing(dialog) -> None:
    dialog.precision.setCurrentIndex(3)  # Accurate
    assert dialog.kspacing.value() == pytest.approx(0.10)
    assert dialog.kmesh()[0] > 10


def test_npool_cannot_exceed_nprocs(dialog) -> None:
    dialog.nprocs.setValue(1)
    dialog.npool.setValue(2)
    dialog.refresh()
    assert not dialog._issue_labels["resources.npool"].isHidden()


def test_activating_issue_jumps_to_its_section(dialog) -> None:
    dialog.ecutrho.setValue(100)
    dialog.refresh()
    assert dialog.nav.currentRow() == 0
    item = next(
        dialog.issues.item(i)
        for i in range(dialog.issues.count())
        if "ecutrho" in dialog.issues.item(i).text()
    )
    dialog._jump_to_issue(item)
    assert section_names(dialog)[dialog.nav.currentRow()] == "Precision"


def test_command_uses_configured_launcher(qtbot, tmp_path) -> None:
    cfg = Config(mpirun="/opt/mpi/bin/mpirun", mpirun_args=("--bind-to", "core"), default_nprocs=4)
    d = CalculationSetupDialog(Structure.from_ase(bulk("Al", "fcc", a=4.05), label="Al"), cfg)
    qtbot.addWidget(d)
    d.npool.setValue(2)
    assert d.command().startswith("/opt/mpi/bin/mpirun --bind-to core -np 4 ")
    assert d.command().endswith("-nk 2 -in pw.in > pw.out")


def test_warns_without_launcher(qtbot) -> None:
    d = CalculationSetupDialog(
        Structure.from_ase(bulk("Al", "fcc", a=4.05), label="Al"), Config(default_nprocs=2)
    )
    qtbot.addWidget(d)
    d.refresh()
    if d.nprocs.value() > 1:  # single-core CI machines clamp nprocs to 1
        assert not d._issue_labels["resources.nprocs"].isHidden()


# ------------------------------------------------------------------ Expert section
def issue_codes(d: CalculationSetupDialog) -> set[str]:
    d.refresh()
    return {i.code for i in d.current_issues}


def test_expert_override_wins_and_shows_in_preview(dialog) -> None:
    assert "mixing_beta" not in dialog.parameters()["electrons"]  # pw.x default, not written
    assert dialog.set_override("MIXING_BETA", "0.3d0")
    assert dialog.parameters()["electrons"]["mixing_beta"] == 0.3
    assert dialog.set_override("nosym", ".true.")
    assert dialog.set_override("smearing", "cold")
    dialog.refresh()
    preview = dialog.preview.toPlainText()
    assert "nosym = .true." in preview
    assert dialog.parameters()["system"]["smearing"] == "marzari-vanderbilt"
    assert dialog.overrides_table.rowCount() == 3


def test_expert_override_rejects_invalid_values(dialog) -> None:
    assert not dialog.set_override("nspin", "two")
    assert dialog.expert_feedback.text().startswith("Error:")
    assert "integer" in dialog.expert_feedback.text()
    assert not dialog.set_override("smearing", "hot")
    assert not dialog.set_override("not_a_variable", "1")
    assert dialog.overrides == {}


@pytest.mark.parametrize("name", ["ibrav", "nat", "celldm", "pseudo_dir", "starting_magnetization"])
def test_expert_refuses_managed_and_arrays(dialog, name) -> None:
    assert not dialog.set_override(name, "1")
    dialog.expert_browser.select(name)
    assert not dialog.expert_set.isEnabled()
    assert dialog.expert_feedback.text().startswith("Note:")


def test_expert_warns_when_namelist_not_read(dialog) -> None:
    assert dialog.set_override("bfgs_ndim", "3")  # &IONS, not read for scf
    assert "schema.namelist_not_read" in issue_codes(dialog)
    dialog.calc_type.setCurrentIndex(dialog.calc_type.findData("relax"))
    assert "schema.namelist_not_read" not in issue_codes(dialog)


def test_expert_remove_override(dialog) -> None:
    dialog.set_override("nosym", ".true.")
    dialog.overrides_table.setCurrentCell(0, 0)
    dialog._remove_override()
    assert dialog.overrides == {}
    assert "nosym" not in dialog.parameters()["system"]


def test_expert_search_does_not_trigger_refresh(dialog, qtbot) -> None:
    dialog._timer.stop()
    dialog.expert_browser.search.setText("ecut")
    assert not dialog._timer.isActive()
    assert set(dialog.expert_browser.visible_names()) >= {"ecutwfc", "ecutrho"}


def test_section_rows_do_not_overlap(qtbot, qapp) -> None:
    # Regression: rows were laid out before the nav stylesheet padding applied, and overlapped.
    from pwgui.gui.theme import ThemeMode, apply_theme

    apply_theme(qapp, ThemeMode.LIGHT)
    d = CalculationSetupDialog(
        Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si"), Config.load()
    )
    qtbot.addWidget(d)
    rects = [d.nav.visualItemRect(d.nav.item(i)) for i in range(d.nav.count())]
    assert all(b.top() > a.top() + a.height() - 2 for a, b in itertools.pairwise(rects))


# ------------------------------------------------------------------ pseudopotentials (WP5)
def test_default_pseudo_and_cutoffs_from_suggestions(dialog) -> None:
    assert dialog.pseudos() == {"Si": "Si.pbe-n-kjpaw_psl.1.0.0.UPF"}
    assert dialog.precision.currentText() == "Normal"
    assert dialog.ecutwfc.value() == 44  # 43.7 suggested, rounded up
    assert dialog.ecutrho.value() == 176  # 175 suggested, but QE needs ≥ 4 × ecutwfc
    assert "Suggested by the pseudopotentials: 44 / 175 Ry" in dialog.cutoff_source.text()
    assert "pseudo_dir" not in dialog.parameters()["control"]  # managed by the writer
    dialog.refresh()
    assert f"pseudo_dir = '{dialog.library.dirs[0]}'" in dialog.preview.toPlainText()
    dialog.precision.setCurrentIndex(3)  # Accurate ×1.4
    assert dialog.ecutwfc.value() == 62


def test_pseudo_without_suggestion_uses_fallback_and_warns(dialog) -> None:
    combo = dialog.pseudo_combos["Si"]
    combo.setCurrentIndex(combo.findText("Si_ONCV_PBE-1.2.upf"))
    assert (dialog.ecutwfc.value(), dialog.ecutrho.value()) == (60, 240)  # NC fallback
    assert "no suggestion in Si_ONCV_PBE-1.2.upf" in dialog.cutoff_source.text()
    dialog.refresh()
    assert {i.code: i.level for i in dialog.current_issues}["pseudo.cutoff_unknown"] == "warning"
    details = dialog.pseudo_table.item(0, 2).text()
    assert details == "NC · PBE · 4 e⁻"


def test_element_without_pseudo(qtbot) -> None:
    from ase import Atoms

    au = Structure.from_ase(Atoms("Au", cell=[4, 4, 4], pbc=True), label="Au")
    d = CalculationSetupDialog(au, Config.load())
    qtbot.addWidget(d)
    assert d.pseudos() == {"Au": ""}
    assert d.selected_pseudos() == {"Au": None}


def test_inline_label_shows_most_severe_issue(dialog) -> None:
    dialog.ecutwfc.setValue(30)  # below the suggestion: warning on system.ecutwfc
    dialog.ecutrho.setValue(100)  # < 4 × ecutwfc: error on system.ecutrho, plus a warning
    dialog.refresh()
    codes = {i.code for i in dialog.current_issues}
    assert {"cutoff.ecutrho_too_small", "cutoff.below_suggestion"} <= codes
    assert dialog._issue_labels["system.ecutrho"].text().startswith("Error:")


def test_preview_is_the_core_writer_output(dialog) -> None:
    dialog.refresh()
    assert dialog.preview.toPlainText() == dialog.calculation().to_text(force=True)
    assert not [i for i in dialog.current_issues if i.level == "error"]
    assert dialog.calculation().to_text() == dialog.preview.toPlainText()


def test_spin_polarized_sets_starting_magnetization_by_kind(qtbot) -> None:
    from ase.build import bulk

    atoms = bulk("Fe", "bcc", a=2.87, cubic=True)
    atoms.set_initial_magnetic_moments([2.0, -2.0])
    s = Structure.from_ase(atoms, label="Fe").with_kinds_from_magmoms()
    d = CalculationSetupDialog(s, Config.load())
    qtbot.addWidget(d)
    d.spin.setCurrentIndex(d.spin.findData("collinear"))
    d.refresh()
    text = d.preview.toPlainText()
    assert "nspin = 2" in text
    assert "starting_magnetization(1) = 0.125" in text  # 2 μB / 16 valence electrons
    assert "starting_magnetization(2) = -0.125" in text
    assert "magnetism.no_starting_moment" not in {i.code for i in d.current_issues}


# ------------------------------------------------------------------ core options (M1 WP1)
def test_default_input_matches_core_and_cli(dialog) -> None:
    """The dialog is a view of CalcOptions: its defaults give exactly build_pw's input."""
    from pwgui.core.qe.options import CalcOptions, build_pw

    expected = build_pw(
        dialog.structure,
        {"Si": dialog.selected_pseudos()["Si"]},
        CalcOptions(title="Si"),
        qe_version=dialog.schema.qe_version,
    )
    assert dialog.calculation().to_text(force=True) == expected.to_text(force=True)
    dialog.calc_type.setCurrentIndex(dialog.calc_type.findData("vc-relax"))
    dialog.precision.setCurrentIndex(dialog.precision.findData("high"))
    expected = build_pw(
        dialog.structure,
        {"Si": dialog.selected_pseudos()["Si"]},
        CalcOptions(title="Si", calculation="vc-relax", precision="high"),
        qe_version=dialog.schema.qe_version,
    )
    assert dialog.calculation().to_text(force=True) == expected.to_text(force=True)


def test_thresholds_in_ev_preview_in_ry(dialog) -> None:
    dialog.calc_type.setCurrentIndex(dialog.calc_type.findData("vc-relax"))
    assert dialog.fmax.value() == pytest.approx(0.02)  # Normal
    dialog.fmax.setValue(0.026)
    dialog.press.setValue(1.5)  # GPa
    dialog.energy_thr.setText("1.36e-3")
    dialog.degauss.setValue(0.272)
    control = dialog.parameters()["control"]
    assert control["forc_conv_thr"] == pytest.approx(1e-3, rel=0.02)
    assert control["etot_conv_thr"] == pytest.approx(1e-4)
    assert dialog.parameters()["cell"]["press"] == 15.0  # kbar
    assert dialog.parameters()["system"]["degauss"] == 0.02  # Ry
    dialog.conv_thr.setText("1.36e-7")
    assert dialog.parameters()["electrons"]["conv_thr"] == pytest.approx(1e-8)


def test_precision_level_resets_threshold_fields(dialog) -> None:
    dialog.conv_thr.setText("1e-3")
    dialog.precision.setCurrentIndex(dialog.precision.findData("accurate"))
    assert dialog.parameters()["electrons"]["conv_thr"] == 2e-11  # 1e-11 Ry per atom × 2
    assert float(dialog.energy_thr.text()) == pytest.approx(2e-6)  # eV, 1e-6 per atom


def test_bad_threshold_is_an_error(dialog) -> None:
    dialog.refresh()
    assert "input.not_a_number" not in {i.code for i in dialog.current_issues}
    dialog.conv_thr.setText("")
    dialog.refresh()
    found = {i.code: i for i in dialog.current_issues}
    assert found["input.not_a_number"].where == "electrons.conv_thr"
    assert dialog._issue_labels["electrons.conv_thr"].text().startswith("Error:")


def test_hybrid_prefers_norm_conserving_unless_chosen(dialog, qtbot) -> None:
    assert dialog.pseudos() == {"Si": "Si.pbe-n-kjpaw_psl.1.0.0.UPF"}
    dialog.functional.setCurrentIndex(dialog.functional.findData("pbe0"))
    assert dialog.pseudos() == {"Si": "Si_ONCV_PBE-1.2.upf"}
    dialog.refresh()
    codes = {i.code for i in dialog.current_issues}
    assert "pseudo.hybrid_on_parent" in codes
    assert "pseudo.hybrid_uspp" not in codes
    # a file picked by hand stays when the functional changes
    combo = dialog.pseudo_combos["Si"]
    combo.setCurrentIndex(combo.findText("Si.pbe-n-kjpaw_psl.1.0.0.UPF"))
    dialog.functional.setCurrentIndex(dialog.functional.findData("hse"))
    assert dialog.pseudos() == {"Si": "Si.pbe-n-kjpaw_psl.1.0.0.UPF"}
    dialog.refresh()
    assert "pseudo.hybrid_uspp" in {i.code for i in dialog.current_issues}


def test_spin_auto_follows_moments(qtbot) -> None:
    atoms = bulk("Fe", "bcc", a=2.87)
    atoms.set_initial_magnetic_moments([2.0])
    d = CalculationSetupDialog(Structure.from_ase(atoms, label="Fe"), Config.load())
    qtbot.addWidget(d)
    assert d.spin.currentData() == "auto"
    assert d.parameters()["system"]["nspin"] == 2


# ----------------------------------------------------------------------------- dipole correction
def na_slab(adsorbate: bool) -> Structure:
    from ase import Atoms
    from ase.build import fcc111

    atoms = fcc111("Na", (1, 1, 3), a=5.3, vacuum=7.0)
    if adsorbate:  # O on one side: the two surfaces differ
        atoms += Atoms("O", positions=[[0.0, 0.0, atoms.positions[:, 2].max() + 1.2]])
    return Structure.from_ase(atoms, label="Na(111)")


def slab_dialog(qtbot, adsorbate: bool) -> CalculationSetupDialog:
    d = CalculationSetupDialog(na_slab(adsorbate), Config.load())
    qtbot.addWidget(d)
    return d


def test_dipole_correction_auto(qtbot) -> None:
    d = slab_dialog(qtbot, adsorbate=False)
    assert d.dipole.currentData() == "auto"
    assert "tefield" not in d.parameters()["control"]
    assert d.dipole_note.text() == "Off: both surfaces are the same, so the slab has no dipole."
    d.property_checks["work_function"].setChecked(True)
    d.refresh()
    assert d.parameters()["control"]["dipfield"] is True
    assert d.dipole_note.text().startswith("On: a work function is computed. Sawtooth drop at")
    asym = slab_dialog(qtbot, adsorbate=True)
    assert asym.parameters()["system"]["eamp"] == 0.0
    assert asym.dipole_note.text().startswith("On: the two surfaces differ.")
    assert asym.options().dipole_correction == "auto"


def test_dipole_correction_off_and_on(qtbot, dialog) -> None:
    d = slab_dialog(qtbot, adsorbate=True)
    d.dipole.setCurrentIndex(d.dipole.findData("off"))
    d.refresh()
    assert "tefield" not in d.parameters()["control"]
    assert d.dipole_note.text() == ""
    options = d.options()
    assert options.dipole_correction == "off"
    other = slab_dialog(qtbot, adsorbate=True)
    other.set_options(options)
    assert other.dipole.currentData() == "off"
    # bulk silicon: Auto says why it is off; On is an error under the field
    assert dialog.dipole_note.text() == "Off: not a slab (vacuum along one cell vector only)."
    dialog.dipole.setCurrentIndex(dialog.dipole.findData("on"))
    dialog.refresh()
    assert "dipole.not_slab" in [i.code for i in dialog.current_issues]
    label = dialog._issue_labels["control.dipfield"]
    assert not label.isHidden()
    assert label.text().startswith("Error: A dipole correction needs a slab")
