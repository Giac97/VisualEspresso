# SPDX-License-Identifier: GPL-3.0-or-later
"""Project usability (M1 WP9): the nested project tree with status icons, its context menus
(open, new calculation, clone, open work directory, rename, delete), the Properties panel for
calculations, and recent projects."""

from pathlib import Path

import pytest

from pwgui.core.project.store import Project
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.qe.results import read_pw_xml
from pwgui.core.run.local import RunSpec
from pwgui.gui.main_window import MainWindow
from pwgui.gui.settings import GuiSettings
from pwgui.gui.widgets.project_explorer import STATUS_ROLE
from tests.unit.project.test_store import DATA, _run_result, si

pytestmark = pytest.mark.gui


@pytest.fixture
def study(tmp_path) -> dict[str, str]:
    """Study.pwgui: Si → relax A (final F) → B on F; and C, a draft SCF of Si."""
    library = PseudoLibrary([DATA / "pseudos"])
    library.refresh()
    pseudo = {"Si": library.get("Si.pbe-n-kjpaw_psl.1.0.0.UPF")}
    s = si()
    with Project.create(tmp_path / "Study") as p:
        a = p.add_calculation(PwCalculation.default_scf(s, pseudo), label="A")
        results = read_pw_xml(DATA / "qe" / "xml" / "si-scf.xml")
        p.record_result(a, _run_result(p.calc_dir(a)), results)
        final = p.get_calculation(a).results["final_structure_id"]
        b = p.add_calculation(PwCalculation.default_scf(p.get_structure(final), pseudo), label="B")
        c = p.add_calculation(PwCalculation.default_scf(s, pseudo), label="C")
        for cid in (a, b, c):
            (p.calc_dir(cid) / "pw.out").write_text("output")
        root = p.root
    return {"root": str(root), "si": s.id, "final": final, "a": a, "b": b, "c": c}


@pytest.fixture
def window(qtbot, study):
    w = MainWindow(GuiSettings())
    qtbot.addWidget(w)
    w.open_project(study["root"])
    w.asked = []
    yield w
    w.close_project()


def tree(window) -> list[str]:
    return window.explorer.item_texts(window.explorer.structures)


def test_tree_nests_calculations_and_final_structures(window, study) -> None:
    texts = tree(window)
    assert texts[0] == "Si  ·  Si2"
    assert texts[1].startswith("  A  ·  done  ·  E = ")
    assert texts[2] == "    Si (final)  ·  Si2"  # the relaxation's result, under it
    assert texts[3] == "      B  ·  not run"
    assert texts[4] == "  C  ·  not run"
    assert len(texts) == 5
    explorer = window.explorer
    done = explorer.find_item("calculation", study["a"])
    draft = explorer.find_item("calculation", study["c"])
    assert done.data(STATUS_ROLE) == "finished"
    assert not done.icon().isNull()
    assert done.icon().cacheKey() != draft.icon().cacheKey()  # a different shape
    assert explorer.calculation_texts()[0].startswith("A  ·  done")


def test_selection_shows_calculation_results(window, study) -> None:
    window.explorer.select("calculation", study["a"])
    rows = dict(window.properties.calculation_rows())
    assert window.properties.calc_title.text() == "A"
    assert rows["Status"].startswith("done")
    assert rows["Calculation"] == "scf"
    labels = [label for label, _ in window.properties.calculation_rows()]
    assert labels.count("QE version") == 1
    assert len(rows["Finished"]) == 16  # YYYY-MM-DD HH:MM
    assert rows["Total energy"].endswith(" eV")
    assert rows["Work directory"].endswith(study["a"])
    window.explorer.select("structure", study["si"])
    assert window.properties.calculation_rows() == []
    assert window.properties.values["formula"].text() == "Si2"


def test_rename_from_the_menu(window, study, monkeypatch) -> None:
    monkeypatch.setattr(window, "ask_text", lambda title, label, text: f"{text} renamed")
    window.explorer.calculation_menu(study["a"]).actions()[4].trigger()  # Rename…
    assert tree(window)[1].startswith("  A renamed  ·  done")
    window.explorer.structure_menu(study["si"]).actions()[3].trigger()
    assert tree(window)[0] == "Si renamed  ·  Si2"
    assert window.project.get_structure(study["si"]).label == "Si renamed"
    monkeypatch.setattr(window, "ask_text", lambda title, label, text: None)  # cancelled
    window.rename_project_item("calculation", study["a"])
    assert tree(window)[1].startswith("  A renamed")


def test_delete_calculation(window, study, monkeypatch, tmp_path) -> None:
    precious = tmp_path / "precious.txt"
    precious.write_text("keep")
    plans = []
    monkeypatch.setattr(window, "ask_delete", lambda plan: plans.append(plan) or False)
    menu = window.explorer.calculation_menu(study["c"])
    delete = next(a for a in menu.actions() if a.text() == "Delete…")
    assert delete.isEnabled()
    delete.trigger()  # declined
    assert len(window.project.list_calculations()) == 3
    monkeypatch.setattr(window, "ask_delete", lambda plan: plans.append(plan) or True)
    window.delete_project_item("calculation", study["a"])
    assert [r.label for r, _why in plans[-1].kept] == ["Si (final)"]  # B still uses it
    assert not window.project.calc_dir(study["a"]).exists()
    assert window.project.calc_dir(study["b"]).is_dir()
    assert precious.read_text() == "keep"
    texts = tree(window)
    assert not any("A  ·" in t for t in texts)
    assert any(t.strip().startswith("Si (final)") for t in texts)


def test_delete_structure_closes_its_documents(window, study, monkeypatch) -> None:
    doc = window.open_project_structure(study["si"])
    assert doc is not None
    monkeypatch.setattr(window, "ask_delete", lambda plan: True)
    window.explorer.structure_menu(study["si"]).actions()[4].trigger()  # Delete…
    assert tree(window) == []
    assert window.project.list_calculations() == []
    assert doc not in window.structure_documents()


def test_running_calculation_cannot_be_deleted(window, study) -> None:
    window.project.mark_submitted(study["c"], RunSpec(), "running")
    window.refresh_project()
    menu = window.explorer.calculation_menu(study["c"])
    delete = next(a for a in menu.actions() if a.text() == "Delete…")
    assert not delete.isEnabled()
    assert "cancel it" in delete.toolTip()
    window.project.set_status(study["c"], "cancelled")  # leave nothing running behind


def test_open_work_directory_and_new_calculation(window, study, monkeypatch) -> None:
    from PySide6.QtGui import QDesktopServices

    from pwgui.gui.dialogs import calc_setup

    urls = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: urls.append(url) or True)
    window.explorer.calculation_menu(study["a"]).actions()[2].trigger()
    assert Path(urls[0].toLocalFile()) == window.project.calc_dir(study["a"])
    seen = {}
    monkeypatch.setattr(
        calc_setup.CalculationSetupDialog, "exec", lambda self: seen.setdefault("d", self)
    )
    window.explorer.structure_menu(study["final"]).actions()[1].trigger()  # New Calculation…
    assert seen["d"].structure.id == study["final"]


# ---------------------------------------------------------------- recent projects
def test_recent_projects(qtbot, window, study, tmp_path) -> None:
    root = Path(study["root"])
    settings = window.settings
    assert settings.recent_projects[0] == root
    window._fill_recent_menu()
    actions = [a for a in window.recent_menu.actions() if not a.isSeparator()]
    assert [a.text() for a in actions] == ["Study", "Clear Recent"]
    assert actions[0].isEnabled()
    window.close_project()

    second = MainWindow(GuiSettings())  # a new start
    qtbot.addWidget(second)
    assert second.reopen_last_project() is not None
    assert second.project.root == root
    second.close_project()

    settings.reopen_last_project = False
    third = MainWindow(GuiSettings())
    qtbot.addWidget(third)
    assert third.reopen_last_project() is None
    assert third.project is None

    gone = tmp_path / "Gone.pwgui"
    settings.add_recent_project(gone)
    third._fill_recent_menu()
    missing = [a for a in third.recent_menu.actions() if a.text().startswith("Gone")]
    assert not missing[0].isEnabled()
    assert third.open_recent_project(gone) is None
    assert gone not in settings.recent_projects
    third._fill_recent_menu()
    clear = next(a for a in third.recent_menu.actions() if a.text() == "Clear Recent")
    clear.trigger()
    assert settings.recent_projects == []


def test_preferences_reopen_checkbox(qtbot) -> None:
    from pwgui.config import Config
    from pwgui.gui.dialogs.preferences import PreferencesDialog

    settings = GuiSettings()
    assert settings.reopen_last_project  # default on
    dialog = PreferencesDialog(settings, Config.load_file())
    qtbot.addWidget(dialog)
    assert dialog.reopen_last.isChecked()
    dialog.reopen_last.setChecked(False)
    dialog.accept()
    assert not GuiSettings().reopen_last_project


@pytest.fixture
def flows(tmp_path) -> dict[str, str]:
    """Flows.pwgui: a running relax → scf → nscf → dos workflow whose relaxation finished (with
    a final structure) and whose nscf step was skipped."""
    from pwgui.core.qe.options import CalcOptions, build_pw
    from pwgui.core.workflow.recipes import plan_workflow

    library = PseudoLibrary([DATA / "pseudos"])
    library.refresh()
    pseudo = {"Si": library.get("Si.pbe-n-kjpaw_psl.1.0.0.UPF")}
    calc = build_pw(si(), pseudo, CalcOptions(calculation="relax"))
    with Project.create(tmp_path / "Flows") as p:
        wf_id = p.add_workflow(plan_workflow(calc, ["dos"]), label="Si DOS")
        relax, _scf, nscf, _dos = p.workflow_steps(wf_id)
        p.mark_workflow_submitted(wf_id, RunSpec(), "running")
        p.record_result(
            relax.id, _run_result(relax.workdir), read_pw_xml(DATA / "qe" / "xml" / "si-scf.xml")
        )
        p.set_status(nscf.id, "skipped")
        final = p.get_calculation(relax.id).results["final_structure_id"]
        root = p.root
    return {"root": str(root), "wf": wf_id, "relax": relax.id, "nscf": nscf.id, "final": final}


@pytest.fixture
def flow_window(qtbot, flows, monkeypatch):
    # the workflow is "running" without a job: opening the project must not settle it
    monkeypatch.setattr(MainWindow, "_resume_project_workflows", lambda self, *a: None)
    w = MainWindow(GuiSettings())
    qtbot.addWidget(w)
    w.open_project(flows["root"])
    yield w
    w.close_project()


def test_workflows_nest_their_steps_in_run_order(flow_window, flows) -> None:
    """M2 WP7: a workflow sits under its structure with its steps, in run order, under it; a
    relaxation step's final structure nests under that step. Skipped steps have their own
    icon."""
    from pwgui.gui.widgets.project_explorer import status_icon

    assert tree(flow_window) == [
        "Si  ·  Si2",
        "  Si DOS  ·  workflow, 4 steps  ·  running",
        "    relax  ·  done  ·  E = -1271.4462 eV",
        "      Si (final)  ·  Si2",
        "    scf  ·  queued",
        "    nscf  ·  skipped",
        "    dos  ·  queued",
    ]
    skipped = status_icon("skipped").pixmap(16).toImage()
    assert skipped != status_icon("draft").pixmap(16).toImage()
    explorer = flow_window.explorer
    assert explorer.select("workflow", flows["wf"])
    assert explorer.current() == ("workflow", flows["wf"])
    assert explorer.select("calculation", flows["nscf"])
    assert explorer.current() == ("calculation", flows["nscf"])


def test_workflow_menus(flow_window, flows, monkeypatch) -> None:
    """A workflow is opened, renamed and deleted as a whole; its steps offer only Open, their
    work directory and deleting the workflow, which waits until it stops running."""
    explorer = flow_window.explorer
    menu = explorer.workflow_menu(flows["wf"])
    texts = [a.text() for a in menu.actions() if not a.isSeparator()]
    assert texts == ["Open", "Open Work Directory", "Rename…", "Delete…"]
    delete = menu.actions()[-1]
    assert not delete.isEnabled()
    assert "running" in delete.toolTip()
    step_menu = explorer.calculation_menu(flows["nscf"])
    texts = [a.text() for a in step_menu.actions() if not a.isSeparator()]
    assert texts == ["Open", "Open Work Directory", "Delete Workflow…"]
    assert not step_menu.actions()[-1].isEnabled()

    monkeypatch.setattr(flow_window, "ask_text", lambda title, label, text: "Si electrons")
    menu.actions()[3].trigger()  # Rename…
    assert flow_window.project.get_workflow(flows["wf"]).label == "Si electrons"
    assert tree(flow_window)[1].startswith("  Si electrons  ·  workflow")

    flow_window.project.set_workflow_status(flows["wf"], "failed")
    flow_window.refresh_project()
    workdir = flow_window.project.get_workflow(flows["wf"]).workdir
    plans = []
    monkeypatch.setattr(flow_window, "ask_delete", lambda plan: plans.append(plan) or True)
    step_menu = explorer.calculation_menu(flows["nscf"])
    assert step_menu.actions()[-1].isEnabled()
    step_menu.actions()[-1].trigger()  # Delete Workflow…
    assert len(plans[0].calculations) == 4
    assert flow_window.project.list_workflows() == []
    assert not workdir.exists()
    assert tree(flow_window) == ["Si  ·  Si2"]  # the final structure went with its step
