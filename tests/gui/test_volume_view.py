# SPDX-License-Identifier: GPL-3.0-or-later
"""The volumetric document (M2 WP9) on real QE 7.5 cubes: isosurface parameters, the slice,
the work-function plot (asserted on the drawn values, never on pixels; the 3D view is the
``PWGUI_NO_3D`` placeholder) and how the main window opens it."""

import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk, diamond111

from pwgui.core.project.store import Project
from pwgui.core.qe.options import CalcOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.run.jobfile import FORMAT, write_job
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.recipes import plan_workflow
from pwgui.core.workflow.volumetric import iso_settings, volume_steps
from pwgui.gui.documents.volume import VolumeDocument
from pwgui.gui.main_window import MainWindow
from pwgui.gui.settings import GuiSettings
from tests.unit.workflow.test_volumetric import (
    FE_STEPS,
    pt_o_dir,
    si_dir,
    slab_dir,
    workflow_dir,
)

pytestmark = pytest.mark.gui

DATA_PSEUDOS = Path(__file__).parents[1] / "data" / "pseudos"


def open_doc(qtbot, workdir, name="test") -> VolumeDocument:
    doc = VolumeDocument(name, workdir, volume_steps(workdir))
    qtbot.addWidget(doc)
    doc.resize(1200, 700)
    qtbot.waitUntil(lambda: doc.volume is not None, timeout=10000)
    return doc


def test_density_isosurface_and_slice(qtbot, post_run) -> None:
    doc = open_doc(qtbot, si_dir(post_run))
    volume = doc.volume
    assert "grid 24×24×24" in doc.info.text()
    assert "8.000 electrons in the cell" in doc.info.text()
    assert doc.view.atoms.get_chemical_formula() == "Si2"
    # one surface at the default level, named with its unit
    default = iso_settings(volume).default
    assert doc.level_value() == pytest.approx(default, rel=1e-4)
    (surface,) = doc.view.isosurfaces
    assert surface.level == pytest.approx(default, rel=1e-4)
    assert surface.label.endswith("e/Å³")
    assert doc.legend.text() == ""  # the level box names the one surface
    assert not doc.tabs.isTabEnabled(doc.wf_index)
    # the slider sets the level; the surface follows once it rests
    doc.level_slider.setValue(500)
    s = doc.settings
    assert doc.level_value() == pytest.approx(s.low + 0.5 * (s.high - s.low), rel=1e-3)
    qtbot.waitUntil(
        lambda: doc.view.isosurfaces[0].level == pytest.approx(doc.level_value()), timeout=3000
    )
    doc.level.setValue(s.low + 0.25 * (s.high - s.low))
    assert doc.level_slider.value() == 250
    doc.show_surface.setChecked(False)
    assert doc.view.isosurfaces == ()
    assert doc.legend.text() == ""
    # the slice: a plane ⟂ c by default, moved along c, outlined in 3D
    assert doc.slice_axis() == 2
    assert np.array_equal(doc.slice_plot.values(), volume.values[:, :, 0])
    doc.position.setValue(6)
    assert np.array_equal(doc.slice_plot.values(), volume.values[:, :, 6])
    assert doc.position_text.text() == "c = 0.250 (7 of 24)"
    assert doc.view.plane == (2, 0.25)
    assert doc.slice_plot.levels() == pytest.approx(
        (volume.values[:, :, 6].min(), volume.values[:, :, 6].max())
    )
    assert not doc.slice_plot.signed()
    doc.axis.setCurrentIndex(0)
    assert np.array_equal(doc.slice_plot.values(), volume.values[6])
    doc.show_plane.setChecked(False)
    assert doc.view.plane is None
    doc.restyle()
    doc.dispose()


def test_spin_density_has_two_signed_surfaces(qtbot, post_run) -> None:
    workdir = workflow_dir(post_run, "fe", Structure.from_ase(bulk("Fe", "bcc", a=2.83)), FE_STEPS)
    doc = open_doc(qtbot, workdir)
    assert doc.show_surface.text() == "Isosurfaces ±"
    plus, minus = doc.view.isosurfaces
    assert minus.level == pytest.approx(-plus.level)
    assert plus.label.startswith("+")
    assert minus.label.startswith("−")
    assert plus.label.endswith("μB/Å³")
    assert plus.color != minus.color
    assert "+" in doc.legend.text()
    assert "(red)" in doc.legend.text()  # as in the slice's color map; not color alone
    assert "(blue)" in doc.legend.text()
    assert "μB in the cell" in doc.info.text()
    assert doc.slice_plot.signed()
    lo, hi = doc.slice_plot.levels()
    assert lo == pytest.approx(-hi)  # a diverging map centered on 0
    doc.dispose()


def test_large_grids_are_thinned_for_3d_only(qtbot, post_run) -> None:
    doc = open_doc(qtbot, si_dir(post_run))
    big = replace(doc.volume, values=np.random.default_rng(0).random((100, 100, 100)))
    doc.set_volume(big)
    assert doc.preview.shape == (50, 50, 50)
    assert "3D preview 50×50×50" in doc.info.text()
    doc.position.setValue(99)  # the slice keeps every point
    assert np.array_equal(doc.slice_plot.values(), big.values[:, :, 99])
    doc.dispose()


def test_work_function_plot(qtbot, post_run, tmp_path, monkeypatch) -> None:
    doc = open_doc(qtbot, slab_dir(post_run))
    profile = doc.profile
    assert profile is not None
    assert doc.tabs.isTabEnabled(doc.wf_index)
    assert doc.tabs.currentIndex() == doc.wf_index  # a work-function step opens on its plot
    plot = doc.wf_plot
    assert plot.curve_names() == ["Planar average", "Macroscopic average"]
    xs, ys = plot.curves()["Macroscopic average"]
    assert np.allclose(xs, profile.z)
    assert np.allclose(ys, profile.macroscopic)
    lines = plot.lines()
    assert lines["fermi"][0] == pytest.approx(profile.fermi_ev)
    assert lines["vacuum"][0] == pytest.approx(profile.vacuum_level_ev)
    assert lines["vacuum"][1].startswith("vacuum level")
    assert plot.title == f"Work function Φ = {profile.work_function_ev:.3f} eV"
    assert f"Φ = {profile.work_function_ev:.3f} eV" in doc.wf_summary.text()
    assert doc.wf_table.rowCount() == len(profile.z)
    csv_text = doc.profile_csv()
    assert csv_text.splitlines()[0] == "z (Å),planar average (eV),macroscopic average (eV)"
    target = tmp_path / "wf.csv"
    monkeypatch.setattr(doc, "ask_csv_path", lambda: str(target))
    doc.export_profile()
    qtbot.waitUntil(target.is_file, timeout=5000)
    assert target.read_text() == csv_text
    doc.dispose()


def test_two_sided_work_function_plot(qtbot, post_run) -> None:
    doc = open_doc(qtbot, pt_o_dir(post_run))
    qtbot.waitUntil(lambda: doc.profile is not None, timeout=10000)
    profile = doc.profile
    top, bottom = profile.sides
    plot = doc.wf_plot
    lines = plot.lines()
    assert lines["vacuum"][0] == pytest.approx(top.vacuum_level_ev)
    assert lines["vacuum"][1] == f"top {top.vacuum_level_ev:.3f} eV"
    assert lines["vacuum bottom"][0] == pytest.approx(bottom.vacuum_level_ev)
    assert lines["vacuum bottom"][1].startswith("bottom ")
    # the drop passes the cell boundary: shaded in two pieces
    spans, label = plot.regions()["dipole"]
    length = 18.5841611374
    lo, hi = profile.drop_region
    assert spans == [
        (pytest.approx(lo), pytest.approx(length, abs=1e-3)),  # the cube's grid: 6 decimals
        (0.0, pytest.approx(hi - length, abs=1e-3)),
    ]
    assert "sawtooth" in label
    assert plot.title == (
        f"Work function Φ = {top.work_function_ev:.3f} eV (top), "
        f"{bottom.work_function_ev:.3f} eV (bottom)"
    )
    assert f"{bottom.work_function_ev:.3f} eV (bottom)" in doc.wf_summary.text()
    plot.restyle()  # restyling keeps the region
    assert "dipole" in plot.regions()
    doc.dispose()


@pytest.fixture
def project_with_slab(tmp_path, post_run):
    """A project whose work-function workflow finished with the real slab fixture's outputs."""
    library = PseudoLibrary([DATA_PSEUDOS])
    library.refresh()
    slab = Structure.from_ase(diamond111("Si", size=(1, 1, 4), a=5.431, vacuum=7.0), label="Slab")
    calc = build_pw(slab, {"Si": library.get("Si.pbe-n-kjpaw_psl.1.0.0.UPF")}, CalcOptions())
    workflow = plan_workflow(calc, ["work_function"])
    steps = post_run("si-slab")
    with Project.create(tmp_path / "Slab") as p:
        wf_id = p.add_workflow(workflow, label="Si(111)")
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
def window(qtbot, project_with_slab, monkeypatch):
    monkeypatch.setattr(MainWindow, "_resume_project_workflows", lambda self, *a: None)
    w = MainWindow(GuiSettings())
    qtbot.addWidget(w)
    w.open_project(str(project_with_slab["root"]))
    yield w
    w.close_project()


def test_finished_potential_step_opens_the_work_function(
    qtbot, window, project_with_slab, monkeypatch
) -> None:
    assert "potential" in project_with_slab["steps"]
    window.open_project_calculation(project_with_slab["steps"]["potential"])
    qtbot.waitUntil(lambda: bool(window.volume_documents()), timeout=10000)
    (doc,) = window.volume_documents()
    assert window.documents.currentWidget() is doc
    assert window.documents.tabText(window.documents.indexOf(doc)) == "Volumetric: Si(111)"
    qtbot.waitUntil(lambda: doc.profile is not None, timeout=10000)
    assert doc.tabs.currentIndex() == doc.wf_index
    # the Analysis menu acts on the tree's selection; the open document is shown again
    window.documents.setCurrentIndex(0)
    assert window.explorer.select("workflow", project_with_slab["wf"])
    window.act_volumetric.trigger()
    assert window.documents.currentWidget() is doc
    assert len(window.volume_documents()) == 1
    window.set_theme(window.settings.theme)  # restyles without error
    # deleting the workflow closes its documents
    monkeypatch.setattr(window, "ask_delete", lambda plan: True)
    window.delete_project_item("workflow", project_with_slab["wf"])
    assert window.volume_documents() == []


def test_volumetric_without_a_workflow_says_what_to_select(window) -> None:
    window.documents.setCurrentIndex(0)
    window.explorer.tree.setCurrentIndex(window.explorer.structures.index())
    window.act_volumetric.trigger()
    assert "Select a workflow" in window.statusBar().currentMessage()


def test_no_finished_pp_step_is_a_message(qtbot, window, project_with_slab) -> None:
    wf = window.project.get_workflow(project_with_slab["wf"])
    for cube in (wf.workdir / "steps" / "potential").glob("*.cube"):
        cube.unlink()
    window.open_volumetric(wf.workdir, wf.label)
    qtbot.waitUntil(
        lambda: "no finished density" in window.statusBar().currentMessage(), timeout=5000
    )
    assert window.volume_documents() == []
