# SPDX-License-Identifier: GPL-3.0-or-later
"""The band structure and DOS/PDOS document (M2 WP8), on real QE 7.5 outputs: what each plot
shows (asserted on the plotted values, never on pixels), the controls, the data tables and CSV
export, and how the main window opens it."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk
from PySide6.QtCore import Qt

from pwgui.core.project.store import Project
from pwgui.core.qe.options import CalcOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.run.jobfile import FORMAT, write_job
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.electronic_data import load_electronic
from pwgui.core.workflow.recipes import plan_workflow
from pwgui.gui.documents.electronic import ElectronicDocument
from pwgui.gui.main_window import MainWindow
from pwgui.gui.settings import GuiSettings
from tests.unit.workflow.test_electronic_data import finished_workflow

pytestmark = pytest.mark.gui

DATA_PSEUDOS = Path(__file__).parents[1] / "data" / "pseudos"


def si() -> Structure:
    return Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")


@pytest.fixture
def si_doc(qtbot, post_run):
    workdir = finished_workflow(post_run, "si", si())
    doc = ElectronicDocument(load_electronic(workdir), workdir)
    qtbot.addWidget(doc)
    doc.resize(1200, 700)
    return doc


@pytest.fixture
def fe_doc(qtbot, post_run):
    workdir = finished_workflow(post_run, "fe", Structure.from_ase(bulk("Fe", "bcc", a=2.83)))
    doc = ElectronicDocument(load_electronic(workdir), workdir)
    qtbot.addWidget(doc)
    return doc


def test_silicon_bands_beside_the_dos(si_doc) -> None:
    doc, data = si_doc, si_doc.data
    assert "Band gap 0.574 eV (indirect" in doc.summary.text()
    assert not doc.notes.isVisibleTo(doc)
    assert doc.reference_mode() == "vbm"  # a gapped system: the VBM is the zero
    bands = doc.bands_plot
    assert bands.curve_names() == ["Bands"] * data.bands.nbands
    assert bands.lines()["zero"] == (0.0, "VBM")
    labels = [label for _, label in bands.x_ticks()]
    assert labels[0] == "Γ"
    assert any("|" in label for label in labels)  # the path break
    assert bands.title == "Band structure: indirect gap 0.574 eV"
    assert bands.point_labels() == {"edges": ["VBM", "CBM"]}
    vbm, cbm = bands.points()["edges"]
    assert vbm[1] == pytest.approx(0.0)
    assert cbm[1] == pytest.approx(data.edges.gap_ev)
    assert bands.legend_names() == []  # one color for all bands, the edges labelled in place
    assert doc.dos_plot.legend_names() == []  # the curve list is the DOS legend
    assert [doc.curve_list.item(i).text() for i in range(doc.curve_list.count())] == [
        "Total",
        "Si",
    ]
    assert not doc.curve_list.item(1).icon().isNull()  # its color swatch
    xs, ys = bands.curves()["Bands"]
    assert any(np.isnan(y) for y in ys)
    assert any(np.isnan(x) for x in xs)  # the path break is left open
    # the DOS shares the energy axis: values on x, energies on y
    assert doc.side_by_side()
    dos = doc.dos_plot.curves()
    assert list(dos) == ["Total", "Si"]
    d_x, d_y = dos["Total"]
    assert d_y[0] == pytest.approx(data.dos.energies_ev[0] - data.edges.vbm_ev)
    assert max(d_x) > 0
    assert doc.bands_plot.ranges()[1] == pytest.approx((-12.0, 6.0))


def test_controls(si_doc) -> None:
    doc, data = si_doc, si_doc.data
    doc.reference.setCurrentIndex(0)  # Fermi energy
    assert doc.bands_plot.lines()["zero"] == (0.0, "E_F")
    vbm = data.edges.vbm_ev - data.bands.fermi_ev
    assert np.nanmax(doc.bands_plot.curves()["Bands"][1]) == pytest.approx(
        np.max(data.bands.energies_ev[0, :, 0]) - data.bands.fermi_ev
    )
    assert doc.bands_plot.points()[next(iter(doc.bands_plot.points()))][0][1] == pytest.approx(vbm)
    doc.grouping.setCurrentIndex(3)  # by orbital
    assert [doc.curve_list.item(i).text() for i in range(doc.curve_list.count())] == [
        "Total",
        "s",
        "p",
    ]
    doc.curve_list.item(1).setCheckState(Qt.CheckState.Unchecked)
    assert list(doc.dos_plot.curves()) == ["Total", "p"]
    doc.e_min.setValue(-5.0)
    doc.e_max.setValue(3.0)
    assert doc.bands_plot.ranges()[1] == pytest.approx((-5.0, 3.0))
    assert list(doc.dos_plot.curves()) == ["Total", "p"]  # a hidden curve stays hidden
    doc.beside.setChecked(False)  # the DOS on its own: energies on x
    total_x, _ = doc.dos_plot.curves()["Total"]
    assert total_x[0] == pytest.approx(data.dos.energies_ev[0] - data.bands.fermi_ev)
    assert doc.dos_plot.ranges()[0] == pytest.approx((-5.0, 3.0))
    assert doc.dos_plot.lines()["zero"] == (0.0, "E_F")


def test_data_tables_and_csv(qtbot, si_doc, tmp_path, monkeypatch) -> None:
    doc, data = si_doc, si_doc.data
    assert doc.bands_table.rowCount() == 0  # filled when shown
    doc.tabs.setCurrentIndex(1)
    assert doc.bands_table.rowCount() == data.bands.nk
    assert doc.bands_table.horizontalHeaderItem(2).text() == "band 1 (eV)"
    assert doc.bands_table.item(0, 1).text() == "Γ"
    doc.tables.setCurrentIndex(1)
    assert doc.dos_table.rowCount() == len(data.dos.energies_ev)
    assert doc.dos_table.horizontalHeaderItem(2).text() == "Si (states/eV)"
    target = tmp_path / "si-bands.csv"
    monkeypatch.setattr(doc, "ask_csv_path", lambda what: str(target))
    messages = []
    doc.status_message.connect(messages.append)
    doc.export_bands.click()
    qtbot.waitUntil(lambda: bool(messages), timeout=5000)
    assert messages == [f"Wrote {target}"]
    lines = target.read_text().splitlines()
    assert lines[0].startswith("k (1/Å),label,band 1 (eV)")
    assert len(lines) == data.bands.nk + 1
    monkeypatch.setattr(doc, "ask_csv_path", lambda what: "")  # cancelled: nothing written
    doc.export_dos.click()
    assert len(messages) == 1


def test_iron_spin_channels(fe_doc) -> None:
    doc = fe_doc
    assert doc.summary.text().startswith("Metal")
    assert doc.reference_mode() == "fermi"
    vbm = doc.reference.model().item(1)
    assert not vbm.isEnabled()
    assert doc.bands_plot.legend_names() == ["Spin up", "Spin down"]
    assert doc.bands_plot.points() == {}
    names = list(doc.dos_plot.curves())
    assert names == ["Total", "Total (down)", "Fe", "Fe (down)"]
    down_x, _ = doc.dos_plot.curves()["Total (down)"]
    assert max(down_x) <= 0  # spin down mirrored
    assert doc.dos_plot.ranges()[0][0] < 0


def test_dos_without_bands(qtbot, post_run) -> None:
    workdir = finished_workflow(post_run, "si", si(), {"bands": "failed"})
    doc = ElectronicDocument(load_electronic(workdir), workdir)
    qtbot.addWidget(doc)
    assert not doc.bands_plot.isVisibleTo(doc)
    assert not doc.beside.isVisibleTo(doc)
    assert not doc.side_by_side()
    assert doc.notes.text() == "Note: Step bands (pw.x): failed."
    assert not doc.export_bands.isEnabled()
    total_x, _ = doc.dos_plot.curves()["Total"]
    assert total_x[0] == pytest.approx(doc.data.dos.energies_ev[0] - doc.data.fermi_ev)
    assert doc.reference_mode() == "fermi"  # no bands: no band edges


def test_series_colors_contrast() -> None:
    """Plot lines need 3:1 against the plot background (WCAG 1.4.11), in both themes."""
    from pwgui.gui import theme

    def luminance(color: str) -> float:
        rgb = [int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
        lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

    for colors, tokens in ((theme.SERIES_LIGHT, theme.LIGHT), (theme.SERIES_DARK, theme.DARK)):
        bg = luminance(tokens.base)
        for color in colors:
            hi, lo = sorted((luminance(color), bg), reverse=True)
            assert (hi + 0.05) / (lo + 0.05) >= 3.0, color


# ---------------------------------------------------------------------- main window
@pytest.fixture
def project_with_bands(tmp_path, post_run):
    """A project whose workflow finished with the real Si fixture's outputs."""
    library = PseudoLibrary([DATA_PSEUDOS])
    library.refresh()
    calc = build_pw(si(), {"Si": library.get("Si.pbe-n-kjpaw_psl.1.0.0.UPF")}, CalcOptions())
    workflow = plan_workflow(calc, ["bands", "dos", "pdos"])
    steps = post_run("si")
    with Project.create(tmp_path / "Bands") as p:
        wf_id = p.add_workflow(workflow, label="Si electrons")
        wf = p.get_workflow(wf_id)
        wf.workdir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(steps, wf.workdir / "steps", dirs_exist_ok=True)
        (wf.workdir / "workflow.json").write_text(json.dumps(workflow.to_dict()))
        write_job(
            wf.workdir,
            {
                "format": FORMAT,
                "kind": "workflow",
                "state": "done",
                "order": [s.name for s in workflow.steps],
                "steps": {
                    s.name: {"state": "done", "kind": s.kind, "program": s.program}
                    for s in workflow.steps
                },
            },
        )
        for record in p.workflow_steps(wf_id):
            p.set_status(record.id, "finished")
        p.set_workflow_status(wf_id, "finished")
        steps_by_name = {r.step: r.id for r in p.workflow_steps(wf_id)}
        root = p.root
    return {"root": root, "wf": wf_id, "steps": steps_by_name}


@pytest.fixture
def window(qtbot, project_with_bands, monkeypatch):
    monkeypatch.setattr(MainWindow, "_resume_project_workflows", lambda self, *a: None)
    w = MainWindow(GuiSettings())
    qtbot.addWidget(w)
    w.open_project(str(project_with_bands["root"]))
    yield w
    w.close_project()


def test_finished_bands_step_opens_the_plots(qtbot, window, project_with_bands) -> None:
    window.open_project_calculation(project_with_bands["steps"]["bands"])
    qtbot.waitUntil(lambda: bool(window.electronic_documents()), timeout=10000)
    (doc,) = window.electronic_documents()
    assert window.documents.currentWidget() is doc
    assert window.tab_title(doc) == "Bands & DOS: Si electrons"
    assert doc.data.gapped
    # the Analysis menu acts on the tree's selection; the open document is shown again
    window.documents.setCurrentIndex(0)
    assert window.explorer.select("workflow", project_with_bands["wf"])
    window.act_dos.trigger()
    assert window.documents.currentWidget() is doc
    assert len(window.electronic_documents()) == 1
    window.set_theme(window.settings.theme)  # restyles without error


def test_analysis_without_a_workflow_says_what_to_select(window) -> None:
    window.documents.setCurrentIndex(0)
    window.explorer.tree.setCurrentIndex(window.explorer.structures.index())
    window.act_band_structure.trigger()
    assert "Select a workflow" in window.statusBar().currentMessage()
    assert window.act_band_structure.isEnabled()


def test_nothing_to_plot_is_a_message(qtbot, window, project_with_bands) -> None:
    wf = window.project.get_workflow(project_with_bands["wf"])
    for name in ("bands", "dos", "pdos"):
        shutil.rmtree(wf.workdir / "steps" / name)
        (wf.workdir / "steps" / name).mkdir()
    window.open_electronic(wf.workdir, wf.label)
    qtbot.waitUntil(lambda: "nothing to plot" in window.statusBar().currentMessage(), timeout=5000)
    assert window.electronic_documents() == []


def test_point_labels_at_the_ends_stay_inside(qtbot) -> None:
    """A band edge at the path's first or last point: its label sits inward instead of
    centered on the plot's edge (a VBM at the first Γ was cut to "BM")."""
    from pwgui.gui.plots import Curve, CurvesPlot

    plot = CurvesPlot("Bands", "k", "E")
    qtbot.addWidget(plot)
    plot.set_curves([Curve("Bands", [0.0, 5.0, 10.0], [0.0, 1.0, 0.0])])
    plot.set_points("edges", [(0.0, 0.0), (5.0, 1.0), (10.0, 0.0)], ["VBM", "CBM", "X"])
    assert plot.point_anchors()["edges"] == [(0.0, 1.3), (0.5, 1.3), (1.0, 1.3)]
