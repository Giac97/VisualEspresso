# SPDX-License-Identifier: GPL-3.0-or-later
import pytest
from ase.build import bulk

from pwgui.config import Config
from pwgui.gui import _interim
from pwgui.gui.dialogs.calc_setup import CalculationSetupDialog

pytestmark = pytest.mark.gui


@pytest.fixture
def dialog(qtbot):
    d = CalculationSetupDialog(bulk("Si", "diamond", a=5.431), "Si", Config.load())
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
    index = dialog.calc_type.findData("phonons")
    assert not model.item(index).isEnabled()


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


@pytest.mark.parametrize(
    ("spacing", "expected"),
    [(0.2, (8, 8, 8)), (0.3, (6, 6, 6)), (0.5, (4, 4, 4)), (2.0, (1, 1, 1))],
)
def test_kmesh_vasp_convention_simple_cubic(spacing, expected) -> None:
    # simple cubic a = 4 Å: 2π|b| = 2π/4 = 1.5708 1/Å, so n = ceil(1.5708 / spacing)
    from ase import Atoms

    atoms = Atoms("Po", cell=[4, 4, 4], pbc=True)
    assert _interim.kmesh_from_spacing(atoms, spacing) == expected


def test_kmesh_non_periodic_direction_is_one() -> None:
    from ase.build import fcc111

    slab = fcc111("Al", size=(1, 1, 4), vacuum=8.0)
    slab.pbc = (True, True, False)
    assert _interim.kmesh_from_spacing(slab, 0.2)[2] == 1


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
    d = CalculationSetupDialog(bulk("Al", "fcc", a=4.05), "Al", cfg)
    qtbot.addWidget(d)
    d.npool.setValue(2)
    assert d.command().startswith("/opt/mpi/bin/mpirun --bind-to core -np 4 ")
    assert d.command().endswith("-nk 2 -in pw.in > pw.out")


def test_warns_without_launcher(qtbot) -> None:
    d = CalculationSetupDialog(bulk("Al", "fcc", a=4.05), "Al", Config(default_nprocs=2))
    qtbot.addWidget(d)
    d.refresh()
    if d.nprocs.value() > 1:  # single-core CI machines clamp nprocs to 1
        assert not d._issue_labels["resources.nprocs"].isHidden()
