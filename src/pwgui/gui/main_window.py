# SPDX-License-Identifier: GPL-3.0-or-later
"""Main window: menus, toolbar, dockable panes and the document area.

    ┌──────────────────────────── menu bar / toolbar ─────────────────────────────┐
    │ Project      │                 document tabs                │ Properties    │
    │ explorer     │   (welcome page, 3D structure views, later   │               │
    │ (left dock)  │    analysis plots)                            │ (right dock)  │
    ├──────────────┴──────────────────────────────────────────────┴───────────────┤
    │ Log · Jobs (bottom dock, tabbed)                                            │
    └──────────────────────────── status bar: QE · project ───────────────────────┘

Features that do not exist yet are present as *disabled* actions whose tooltip names the
milestone that delivers them, so the final information architecture is visible from day one.
"""

from __future__ import annotations

import functools
import itertools
import logging
import sqlite3
from collections.abc import Callable, Collection, Sequence
from functools import partial
from pathlib import Path
from typing import Literal, TypeVar

from PySide6.QtCore import QByteArray, QSize, Qt, QThreadPool, QUrl
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QCloseEvent,
    QDesktopServices,
    QDragEnterEvent,
    QDropEvent,
    QIcon,
    QKeySequence,
    QUndoGroup,
)
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QDockWidget,
    QFileDialog,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QStyle,
    QTabWidget,
    QToolBar,
    QWidget,
)

from pwgui.config import Config, default_config_path
from pwgui.core.batch import BatchPlan
from pwgui.core.compare import Run, load_runs
from pwgui.core.md import Trajectory, load_trajectory
from pwgui.core.project.store import (
    ACTIVE,
    BatchRecord,
    CalculationRecord,
    DeletionPlan,
    Project,
    WorkflowRecord,
    results_to_dict,
)
from pwgui.core.qe.family_files import FetchReport
from pwgui.core.qe.options import CalcOptions
from pwgui.core.qe.pseudos import PseudoLibrary, default_cache_path
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.qe.pw_out import Diagnosis
from pwgui.core.qe.pw_read import read_pw_input
from pwgui.core.qe.pw_setup import continue_relaxation
from pwgui.core.qe.version import QEVersion, detect_qe_version
from pwgui.core.remote.profiles import ClusterProfile
from pwgui.core.report import default_log_dir, problem_report
from pwgui.core.run.export import load_deck
from pwgui.core.run.local import (
    KILL_GRACE_S,
    LocalJob,
    RunOutcome,
    RunSpec,
    check_job,
    spec_from_dict,
)
from pwgui.core.run.retry import failures
from pwgui.core.run.workflow import WorkflowCheck, WorkflowJob, attach_workflow, check_workflow
from pwgui.core.structure.examples import EXAMPLES, example
from pwgui.core.structure.interface import is_slab
from pwgui.core.structure.io import DEFAULT_VACUUM, MissingCellError, read_structure
from pwgui.core.structure.model import Structure
from pwgui.core.structure.path import match_final
from pwgui.core.structure.surface import builders_available
from pwgui.core.thermo.phases import PhaseDiagramSpec, ThermoError, build_system, candidates
from pwgui.core.thermo.references import missing_references, reference_calculation
from pwgui.core.workflow.analysis import analysis_summary
from pwgui.core.workflow.bader_data import BaderData, load_bader
from pwgui.core.workflow.bse_data import BseData, load_bse
from pwgui.core.workflow.conductivity import ConductivityData
from pwgui.core.workflow.electronic_data import ElectronicData, load_electronic
from pwgui.core.workflow.exciton import ExcitonRun, load_exciton_run
from pwgui.core.workflow.fermi_data import FermiData, load_fermi
from pwgui.core.workflow.flow import EXAMPLES as FLOW_EXAMPLES
from pwgui.core.workflow.flow import (
    Flow,
    flows_dir,
    read_flow,
    require,
    save_flow,
    saved_flows,
    write_flow,
)
from pwgui.core.workflow.gw_data import GwData, load_gw
from pwgui.core.workflow.hubbard import HubbardData, computed_u_options, load_hubbard
from pwgui.core.workflow.mobility_data import MobilityData, load_mobility
from pwgui.core.workflow.model import Workflow
from pwgui.core.workflow.neb_data import NebData
from pwgui.core.workflow.optics_data import OpticsData, load_optics
from pwgui.core.workflow.phonon_data import PhononData, load_phonons
from pwgui.core.workflow.quasiharmonic import QhaData
from pwgui.core.workflow.revise import RetryPlan
from pwgui.core.workflow.solvation_data import SolvationData, load_solvation
from pwgui.core.workflow.studies import (
    ConvergenceData,
    ElasticData,
    EosData,
    load_study,
    study_kind,
    suggested_options,
)
from pwgui.core.workflow.supercond_data import SupercondData, load_supercond
from pwgui.core.workflow.tddfpt_data import TddfptData, load_tddfpt
from pwgui.core.workflow.transport_data import TransportData, load_transport
from pwgui.core.workflow.vibration_data import VibrationData, load_vibrations
from pwgui.core.workflow.volumetric import VolumeStep, volume_steps
from pwgui.core.workflow.wannier_data import WannierData, load_wannier
from pwgui.errors import ConfigError, PwguiError, StructureError
from pwgui.gui.crash import ReportDialog, gui_info
from pwgui.gui.dialogs.about import show_about
from pwgui.gui.dialogs.batch import BatchDialog
from pwgui.gui.dialogs.builders import (
    AdsorbateDialog,
    BuilderDialog,
    CrystalDialog,
    DefectDialog,
    InterfaceDialog,
    MoleculeDialog,
    PackDialog,
    SlabDialog,
    SupercellDialog,
    XtbDialog,
)
from pwgui.gui.dialogs.calc_setup import CalculationSetupDialog
from pwgui.gui.dialogs.database_search import DatabaseSearchDialog
from pwgui.gui.dialogs.preferences import PreferencesDialog
from pwgui.gui.dialogs.pseudo_library import PseudoLibraryDialog
from pwgui.gui.dialogs.variable_reference import VariableReferenceDialog
from pwgui.gui.documents.bader import BaderDocument
from pwgui.gui.documents.bse import BseDocument
from pwgui.gui.documents.compare import CompareDocument
from pwgui.gui.documents.conductivity import ConductivityDocument
from pwgui.gui.documents.electronic import ElectronicDocument
from pwgui.gui.documents.exciton import ExcitonDocument
from pwgui.gui.documents.fermi import FermiDocument
from pwgui.gui.documents.flow import FlowDocument
from pwgui.gui.documents.gw import GwDocument
from pwgui.gui.documents.hubbard import HubbardDocument
from pwgui.gui.documents.mobility import MobilityDocument
from pwgui.gui.documents.monitor import MonitorDocument
from pwgui.gui.documents.neb import NebDocument
from pwgui.gui.documents.optics import OpticsDocument
from pwgui.gui.documents.phase_diagram import PhaseDiagramDocument
from pwgui.gui.documents.phonons import PhononDocument
from pwgui.gui.documents.quasiharmonic import QuasiHarmonicDocument
from pwgui.gui.documents.results import ResultsDocument, ResultsSource
from pwgui.gui.documents.solvation import SolvationDocument
from pwgui.gui.documents.structure import StructureDocument
from pwgui.gui.documents.study import (
    STUDY_DOCUMENTS,
    ElasticDocument,
    EosDocument,
    StudyDocument,
)
from pwgui.gui.documents.superconductivity import SupercondDocument
from pwgui.gui.documents.tddfpt import TddfptDocument
from pwgui.gui.documents.trajectory import TrajectoryDocument
from pwgui.gui.documents.transport import TransportDocument
from pwgui.gui.documents.vibrations import VibrationDocument
from pwgui.gui.documents.volume import VolumeDocument
from pwgui.gui.documents.wannier import WannierDocument
from pwgui.gui.export import ask_export_directory, export_in_background
from pwgui.gui.help_viewer import CONTENTS, SETUP, TUTORIAL, HelpWindow
from pwgui.gui.jobs import Job, JobManager, resume_job, retry_job, workflow_view
from pwgui.gui.settings import GuiSettings
from pwgui.gui.theme import ThemeMode, apply_theme
from pwgui.gui.widgets.jobs_panel import STATUS_TEXT as JOB_STATUS_TEXT
from pwgui.gui.widgets.jobs_panel import JobsPanel
from pwgui.gui.widgets.log_panel import LogPanel
from pwgui.gui.widgets.project_explorer import STATUS_TEXT, ProjectExplorer
from pwgui.gui.widgets.properties import PropertiesPanel
from pwgui.gui.widgets.welcome import WelcomePage
from pwgui.gui.workers import run_in_background

log = logging.getLogger("pwgui.gui")


def _step_record_message(record: CalculationRecord) -> str:
    """A recorded workflow step in one line, as the live monitor says it (``step_message``)."""
    results = record.results or {}
    if record.energy_ev is not None:
        return f"E = {record.energy_ev:.6f} eV"
    if results.get("analysis_error"):
        return f"analysis failed: {results['analysis_error']}"
    return analysis_summary(results.get("electronic")) or str(results.get("summary", ""))


#: workflow step kinds whose results the band and DOS document shows
ELECTRONIC_KINDS = frozenset({"bands", "dos", "projwfc"})


def tab_label(text: str) -> str:
    """``text`` for a tab: a lone & would mark a shortcut (and vanish), so it is doubled."""
    return text.replace("&", "&&")


VOLUME_KINDS = frozenset({"pp"})
#: Build menu entries that make a structure from nothing
NO_PARENT_BUILDERS = frozenset({"crystal", "molecule", "pack"})
STATE_VERSION = 1
_T = TypeVar("_T")
PROJECT_FILTER = "PWGui projects (*.pwgui)"
#: a project's latest structures offered as the other end of a path
MAX_FINALS = 50
STRUCTURE_FILTERS = ";;".join(
    [
        "Structure files (*.cif *.vasp POSCAR* CONTCAR* *.xyz *.extxyz *.pwi *.in *.xsf *.pdb)",
        "CIF (*.cif)",
        "VASP POSCAR/CONTCAR (*.vasp POSCAR* CONTCAR*)",
        "XYZ / extended XYZ (*.xyz *.extxyz)",
        "Quantum ESPRESSO input (*.pwi *.in)",
        "All files (*)",
    ]
)


class MainWindow(QMainWindow):
    def __init__(self, settings: GuiSettings | None = None) -> None:
        super().__init__()
        self.settings = settings or GuiSettings()
        self._pseudo_library: PseudoLibrary | None = None
        self._ids = itertools.count(1)
        self.setWindowTitle("PWGui")
        self.setObjectName("MainWindow")
        self.setAcceptDrops(True)
        self.resize(1440, 900)

        self.documents = QTabWidget(self)
        self.documents.setObjectName("Documents")
        self.documents.setTabsClosable(True)
        self.documents.setMovable(True)
        self.documents.setDocumentMode(True)
        self.documents.tabCloseRequested.connect(self.close_tab)
        self.documents.currentChanged.connect(self._on_current_document_changed)
        self.setCentralWidget(self.documents)

        self.explorer = ProjectExplorer(self)
        self.explorer.structure_activated.connect(self.focus_document)
        self.explorer.project_structure_activated.connect(self.open_project_structure)
        self.explorer.calculation_activated.connect(self.open_project_calculation)
        self.explorer.clone_requested.connect(self.clone_calculation)
        self.explorer.new_calculation_requested.connect(self.new_calculation_for_structure)
        self.explorer.open_workdir_requested.connect(self.open_work_directory)
        self.explorer.workflow_activated.connect(self.open_project_workflow)
        self.explorer.workflow_workdir_requested.connect(self.open_workflow_directory)
        self.explorer.workflow_resume_requested.connect(self.resume_project_workflow)
        self.explorer.workflow_retry_requested.connect(self.retry_project_workflow)
        self.explorer.rename_requested.connect(self.rename_project_item)
        self.explorer.delete_requested.connect(self.delete_project_item)
        self.explorer.selection_changed.connect(self._on_project_selection)
        self.project: Project | None = None
        self.properties = PropertiesPanel(self)
        self.log_panel = LogPanel(self)
        self.log_panel.install()
        for note in self.settings.notes:
            log.warning("%s", note)
        self.config = self._load_config()  # its warnings show in the log panel
        self.job_manager = JobManager(self.config, self)
        self._resuming: set[Path] = set()  # workflows being started again
        self.job_manager.job_changed.connect(self._record_job)
        self.jobs = JobsPanel(self, self.job_manager)
        self.jobs.monitor_requested.connect(self.open_monitor)
        self.jobs.resume_requested.connect(self.resume_job)
        self.jobs.retry_requested.connect(self.retry_job)
        self.explorer_dock = self._dock(
            "Project", "ProjectDock", self.explorer, Qt.DockWidgetArea.LeftDockWidgetArea
        )
        self.properties_dock = self._dock(
            "Properties", "PropertiesDock", self.properties, Qt.DockWidgetArea.RightDockWidgetArea
        )
        self.log_dock = self._dock(
            "Log", "LogDock", self.log_panel, Qt.DockWidgetArea.BottomDockWidgetArea
        )
        self.jobs_dock = self._dock(
            "Jobs", "JobsDock", self.jobs, Qt.DockWidgetArea.BottomDockWidgetArea
        )
        self.tabifyDockWidget(self.log_dock, self.jobs_dock)
        self.log_dock.raise_()
        self.resizeDocks(
            [self.explorer_dock, self.properties_dock], [260, 300], Qt.Orientation.Horizontal
        )
        self.resizeDocks([self.log_dock], [180], Qt.Orientation.Vertical)

        self._create_actions()
        self._create_menus()
        self._create_toolbar()
        self._create_status_bar()
        self._default_state = self.saveState(STATE_VERSION)
        self.show_welcome()
        self._restore_layout()
        log.info("PWGui started.")

    # ================================================================== construction
    def _dock(self, title: str, name: str, widget: QWidget, area: Qt.DockWidgetArea) -> QDockWidget:
        dock = QDockWidget(title, self)
        dock.setObjectName(name)
        dock.setWidget(widget)
        dock.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetClosable
            | QDockWidget.DockWidgetFeature.DockWidgetMovable
            | QDockWidget.DockWidgetFeature.DockWidgetFloatable
        )
        self.addDockWidget(area, dock)
        return dock

    def _icon(self, theme_name: str, fallback: QStyle.StandardPixmap) -> QIcon:
        return QIcon.fromTheme(theme_name, self.style().standardIcon(fallback))

    def _action(
        self,
        text: str,
        slot: Callable[[], object] | None = None,
        shortcut: QKeySequence | QKeySequence.StandardKey | str | None = None,
        tip: str = "",
        icon: QIcon | None = None,
    ) -> QAction:
        action = QAction(text, self)
        if shortcut is not None:
            action.setShortcut(QKeySequence(shortcut))
        if tip:
            action.setStatusTip(tip)
            action.setToolTip(
                f"{tip} ({action.shortcut().toString(QKeySequence.SequenceFormat.NativeText)})"
                if shortcut
                else tip
            )
        if icon is not None:
            action.setIcon(icon)
        if slot is not None:
            action.triggered.connect(lambda _checked=False: slot())
        return action

    def _planned(self, text: str, milestone: str, what: str = "") -> QAction:
        action = QAction(text, self)
        action.setEnabled(False)
        tip = f"Planned for {milestone}" + (f": {what}" if what else "")
        action.setToolTip(tip)
        action.setStatusTip(tip)
        return action

    def _create_actions(self) -> None:
        SP = QStyle.StandardPixmap
        self.act_new_project = self._action(
            "&New Project…",
            self.new_project,
            QKeySequence.StandardKey.New,
            "Create a project: structures, calculations and results kept together on disk",
        )
        self.act_open_project = self._action(
            "&Open Project…",
            self.open_project,
            QKeySequence.StandardKey.Open,
            "Open a .pwgui project directory",
        )
        self.act_close_project = self._action(
            "Close Pro&ject", self.close_project, tip="Close the project (back to a session)"
        )
        self.act_close_project.setEnabled(False)
        self.act_import = self._action(
            "&Import Structure…",
            self.import_structure,
            "Ctrl+I",
            "Import a structure from CIF, POSCAR, XYZ, QE input, …",
            self._icon("document-open", SP.SP_DialogOpenButton),
        )
        self.act_import_pw = self._action(
            "Import pw.x &Input…",
            self.import_pw_input,
            tip="Read a pw.x input file: its structure, and its settings in the setup dialog",
        )
        self.act_import_deck = self._action(
            "Import Input &Deck…",
            self.import_deck,
            tip="Open a deck written by Export Input Deck: structure, settings and run setup",
        )
        self.example_actions = [
            self._action(name, partial(self.open_example, name), tip=f"Open the {name} example")
            for name in EXAMPLES
        ]
        self.act_export = self._action(
            "&Export Input Deck…",
            partial(self.new_calculation, export=True),
            tip="Set up a pw.x calculation and write it as a portable deck (pw.in, pseudos, …)",
        )
        self.act_export.setShortcut("Ctrl+E")
        #: Build menu: kind → action (BUILDERS in gui/dialogs/builders.py)
        self.build_actions = {
            kind: self._action(text, functools.partial(self.open_builder, kind), tip=tip)
            for kind, text, tip in [
                ("crystal", "Crystal from &Space Group…", "A crystal from its asymmetric unit"),
                (
                    "molecule",
                    "&Molecule in a Box…",
                    "A gas molecule in a cubic box (references of phase diagrams)",
                ),
                (
                    "supercell",
                    "&Supercell / Transform…",
                    "Supercells, primitive and conventional cells",
                ),
                ("slab", "Surface S&lab…", "A slab cut along Miller indices, with vacuum"),
                ("adsorbate", "&Adsorbate…", "An atom or molecule on a slab's surface"),
                (
                    "interface",
                    "&Interface…",
                    "Another slab or layer on top of this one, in a cell that fits both",
                ),
                ("defect", "&Defect…", "A vacancy or substitution, in a supercell"),
                (
                    "pack",
                    "&Fill with Molecules…",
                    "A liquid or gas in a box, or molecules around this structure (Packmol)",
                ),
                (
                    "xtb",
                    "&Quick Relaxation (xTB)…",
                    "A better start for DFT in seconds to minutes, with a semi-empirical method",
                ),
            ]
        }
        self._update_build_actions(False)
        self.act_search_databases = self._action(
            "Search Structure &Databases (OPTIMADE)…",
            self.open_database_search,
            tip="Find structures in Materials Project, Alexandria, COD or OQMD and import them",
        )
        self.search_dialog: DatabaseSearchDialog | None = None
        self.act_save_structure = self._action(
            "&Save Structure to Project",
            self.save_current_structure,
            QKeySequence.StandardKey.Save,
            "Keep the edited structure in the project, as a child of the one it came from",
        )
        self.act_save_structure.setEnabled(False)
        self.undo_group = QUndoGroup(self)
        self.act_undo = self.undo_group.createUndoAction(self, "&Undo")
        self.act_undo.setShortcut(QKeySequence(QKeySequence.StandardKey.Undo))
        self.act_redo = self.undo_group.createRedoAction(self, "&Redo")
        self.act_redo.setShortcut(QKeySequence(QKeySequence.StandardKey.Redo))
        self.act_close_tab = self._action(
            "&Close Tab", self.close_current_tab, QKeySequence.StandardKey.Close
        )
        self.act_quit = self._action("&Quit", self.close, QKeySequence.StandardKey.Quit)
        self.act_preferences = self._action(
            "&Preferences…",
            self.open_preferences,
            "Ctrl+,",
            "Application preferences",
            self._icon("preferences-system", SP.SP_FileDialogDetailedView),
        )
        self.act_new_calc = self._action(
            "&New pw.x Calculation…",
            self.new_calculation,
            "Ctrl+Shift+N",
            "Set up a pw.x calculation for the active structure",
            self._icon("document-new", SP.SP_FileIcon),
        )
        self.act_run = self._action(
            "&Run pw.x…",
            partial(self.new_calculation, run_page=True),
            tip="Set up and run a pw.x calculation for the active structure (results in Jobs)",
        )
        self.act_batch = self._action(
            "Run for &Several Structures…",
            self.new_batch,
            tip="Set up one calculation and queue it for many structures",
        )
        self.act_run.setShortcut("F5")
        self.act_run.setIcon(self._icon("media-playback-start", SP.SP_MediaPlay))
        self.act_reset_layout = self._action(
            "&Reset Layout", self.reset_layout, tip="Restore the default pane layout"
        )
        self.act_welcome = self._action("&Welcome Page", self.show_welcome)
        self.act_report = self._action(
            "Problem &Report…",
            self.open_problem_report,
            tip="Versions of PWGui and its parts, and the last crash: to copy or save, never sent",
        )
        self.act_about = self._action("&About PWGui", lambda: show_about(self))
        self.act_about_qt = self._action("About &Qt", QApplication.aboutQt)
        self.act_pseudo_library = self._action(
            "&Pseudopotential Library…",
            self.open_pseudo_library,
            tip="Browse the indexed pseudopotentials: type, functional, suggested cutoffs",
        )
        self.act_variable_reference = self._action(
            "Input &Variable Reference…",
            self.open_variable_reference,
            tip="Browse the documentation of every pw.x, ph.x and pp.x input variable",
        )
        self.act_band_structure = self._action(
            "&Band Structure",
            self.show_electronic,
            tip="Bands and DOS of the workflow selected in the project tree or monitored",
        )
        self.act_dos = self._action(
            "&Density of States",
            self.show_electronic,
            tip="DOS and PDOS of the workflow selected in the project tree or monitored",
        )
        self.act_volumetric = self._action(
            "&Volumetric Data",
            self.show_volumetric,
            tip="Densities, ELF and the work function of the workflow selected in the "
            "project tree or monitored",
        )
        self.act_convergence_results = self._action(
            "&Convergence Test",
            self.show_study,
            tip="Convergence of the test selected in the project tree or monitored, and the "
            "suggested cutoff and k-points",
        )
        self.act_eos_results = self._action(
            "&Equation of State",
            self.show_study,
            tip="Birch–Murnaghan fit of the equation of state selected in the project tree or "
            "monitored",
        )
        self.act_elastic_results = self._action(
            "E&lastic Constants",
            self.show_study,
            tip="C_ij and moduli of the elastic-constant study selected in the project tree or "
            "monitored",
        )
        self.act_qha_results = self._action(
            "Thermal E&xpansion",
            self.show_study,
            tip="Thermal expansion of the study selected in the project tree or monitored",
        )
        self.act_conductivity_results = self._action(
            "Lattice Thermal &Conductivity",
            self.show_study,
            tip="Thermal conductivity (phono3py) of the study selected in the project tree or "
            "monitored",
        )
        self.act_neb_results = self._action(
            "&Transition State",
            self.show_study,
            tip="Path and barrier of the transition-state search selected in the project tree or "
            "monitored",
        )
        self.act_hubbard_results = self._action(
            "&Hubbard U",
            self.show_hubbard,
            tip="U computed by hp.x in the workflow selected in the project tree or monitored",
        )
        self.act_wannier_results = self._action(
            "&Wannier Functions",
            self.show_wannier,
            tip="Wannier functions, spreads and interpolated bands of the workflow selected in "
            "the project tree or monitored",
        )
        self.act_optics_results = self._action(
            "&Optical Spectra",
            self.show_optics,
            tip="ε(ω) and the loss function of the workflow selected in the project tree or "
            "monitored",
        )
        self.act_tddfpt_results = self._action(
            "&TDDFPT Spectra",
            self.show_tddfpt,
            tip="Molecular absorption or electron energy loss (turbo_*.x) of the workflow "
            "selected in the project tree or monitored",
        )
        self.act_bader_results = self._action(
            "&Bader Charges",
            self.show_bader,
            tip="Bader charge of every atom of the workflow selected in the project tree or "
            "monitored",
        )
        self.act_transport_results = self._action(
            "Tr&ansport Coefficients",
            self.show_transport,
            tip="Seebeck coefficient, σ/τ and κe/τ (BoltzTraP2) of the workflow selected in the "
            "project tree or monitored",
        )
        self.act_fermi_results = self._action(
            "&Fermi Surface",
            self.show_fermi,
            tip="Fermi surface (IFermi) of the workflow selected in the project tree or monitored",
        )
        self.act_phonon_results = self._action(
            "&Phonons",
            self.show_phonons,
            tip="Phonon dispersion, DOS and harmonic free energy of the workflow selected in the "
            "project tree or monitored",
        )
        self.act_gw_results = self._action(
            "&Quasiparticle Bands (GW)",
            self.show_gw,
            tip="G₀W₀ gap, corrected bands and convergence (Yambo) of the workflow selected in "
            "the project tree or monitored",
        )
        self.act_mobility_results = self._action(
            "Carrier &Mobility (EPW)",
            self.show_mobility,
            tip="Electron and hole mobilities against temperature (EPW) of the workflow "
            "selected in the project tree or monitored",
        )
        self.act_supercond_results = self._action(
            "&Superconductivity (EPW)",
            self.show_supercond,
            tip="Eliashberg function, coupling, Tc and gap (EPW) of the workflow selected in the "
            "project tree or monitored",
        )
        self.act_bse_results = self._action(
            "Absorption with E&xcitons (BSE)",
            self.show_bse,
            tip="Absorption spectrum, excitons and binding energy (Yambo) of the workflow "
            "selected in the project tree or monitored",
        )
        self.act_solvation_results = self._action(
            "Implicit S&olvation (Environ)",
            self.show_solvation,
            tip="Solvation energy and work function in the solvent of the workflow selected in "
            "the project tree or monitored",
        )
        self.act_vibration_results = self._action(
            "Molecular &Vibrations",
            self.show_vibrations,
            tip="Vibrations and infrared spectrum of the molecule of the workflow selected in the "
            "project tree or monitored",
        )
        self.act_phase_diagram = self._action(
            "Phase &Diagram…",
            self.open_phase_diagram,
            tip="Which phase of several finished runs is stable at given T, p or Δμ "
            "(ab initio atomistic thermodynamics)",
        )
        self.act_trajectory = self._action(
            "&Trajectory (MD)",
            self.show_trajectory,
            tip="Temperature, g(r), diffusion and a player for the molecular-dynamics run "
            "selected in the project tree or monitored",
        )
        self.act_compare = self._action(
            "&Compare Calculations",
            self.open_comparison,
            tip="The runs of the project in one table: energies, gaps, volumes, properties",
        )
        self.act_help = self._action(
            "PWGui &Help",
            self.open_help,
            "F1",
            "How to do the main tasks, also without a network connection",
        )
        self.act_tutorial = self._action(
            "&Tutorial: Silicon Band Structure",
            partial(self.open_help, TUTORIAL),
            tip="A first calculation, from the structure to the plot",
        )
        self.help_window: HelpWindow | None = None
        self.act_qe_docs = self._action(
            "Quantum ESPRESSO &Documentation",
            lambda: QDesktopServices.openUrl(
                QUrl("https://www.quantum-espresso.org/documentation/")
            ),
        )
        self.theme_group = QActionGroup(self)
        self.theme_actions: dict[ThemeMode, QAction] = {}
        for mode, label in [
            (ThemeMode.SYSTEM, "Follow &System"),
            (ThemeMode.LIGHT, "&Light"),
            (ThemeMode.DARK, "&Dark"),
        ]:
            action = self._action(label, partial(self.set_theme, mode))
            action.setCheckable(True)
            action.setChecked(mode is self.settings.theme)
            self.theme_group.addAction(action)
            self.theme_actions[mode] = action

    def _create_menus(self) -> None:
        bar = self.menuBar()

        def menu(title: str) -> QMenu:
            m = bar.addMenu(title)
            m.setToolTipsVisible(True)
            return m

        file = menu("&File")
        file.addActions([self.act_new_project, self.act_open_project])
        self.recent_menu = file.addMenu("Open &Recent")
        self.recent_menu.aboutToShow.connect(self._fill_recent_menu)
        self._fill_recent_menu()
        file.addAction(self.act_close_project)
        file.addSeparator()
        file.addAction(self.act_import)
        file.addActions([self.act_import_pw, self.act_import_deck])
        examples = file.addMenu("Open &Example")
        examples.addActions(self.example_actions)
        file.addSeparator()
        file.addAction(self.act_save_structure)
        file.addAction(self.act_export)
        file.addSeparator()
        file.addActions([self.act_close_tab, self.act_quit])

        edit = menu("&Edit")
        edit.addActions([self.act_undo, self.act_redo])
        edit.addSeparator()
        edit.addAction(self.act_preferences)

        view = menu("&View")
        for dock in (self.explorer_dock, self.properties_dock, self.log_dock, self.jobs_dock):
            view.addAction(dock.toggleViewAction())
        view.addSeparator()
        view.addAction(self.act_welcome)
        view.addAction(self.act_reset_layout)
        theme = view.addMenu("&Theme")
        theme.addActions(list(self.theme_actions.values()))

        build = menu("&Build")
        build.addActions(list(self.build_actions.values()))
        build.addSeparator()
        build.addAction(self.act_search_databases)

        calc = menu("&Calculation")
        calc.addAction(self.act_new_calc)
        calc.addAction(self.act_run)
        calc.addAction(self.act_batch)
        self.flow_menu = calc.addMenu("C&ustom Workflows")
        self.flow_menu.setToolTipsVisible(True)
        self.flow_menu.aboutToShow.connect(self._fill_flow_menu)
        workflows = calc.addMenu("&Workflows")
        workflows.setToolTipsVisible(True)
        self.workflow_actions: dict[str, QAction] = {}
        for text, props in [
            ("&Band Structure…", ("bands",)),
            ("&DOS / PDOS…", ("dos", "pdos")),
            ("&Charge Density / ELF…", ("charge_density",)),
            ("&Work Function…", ("work_function",)),
            ("&Hubbard U (hp.x)…", ("hubbard_u",)),
            ("&Wannier Functions…", ("wannier",)),
            ("&Optical Spectra (epsilon.x)…", ("optics",)),
            ("Molecular &Absorption (TDDFPT)…", ("tddfpt",)),
            ("Electron &Energy Loss (TDDFPT)…", ("eels",)),
            ("&Bader Charges…", ("bader",)),
            ("&Transport (BoltzTraP2)…", ("transport",)),
            ("&Fermi Surface…", ("fermi_surface",)),
            ("&Phonons (DFPT)…", ("phonons",)),
            ("&Molecular Vibrations (DFPT)…", ("vibrations",)),
            ("&Quasiparticle Bands (GW)…", ("gw",)),
            ("Absorption with E&xcitons (BSE)…", ("bse",)),
            ("Carrier &Mobility (EPW)…", ("mobility",)),
            ("&Superconductivity (EPW)…", ("superconductivity",)),
            ("Implicit Sol&vation (Environ)…", ("solvation",)),
        ]:
            action = workflows.addAction(text)
            action.setToolTip("Set up an SCF with this property ticked under Properties")
            action.triggered.connect(partial(self.new_calculation, properties=props))
            self.workflow_actions[text.replace("&", "").removesuffix("…")] = action
        workflows.addSeparator()
        self.act_convergence_test = workflows.addAction("C&onvergence Test…")
        self.act_convergence_test.setToolTip(
            "Scan the cutoff and the k-point mesh of an SCF, and get the cheapest values within "
            "the precision level's thresholds"
        )
        self.act_convergence_test.triggered.connect(
            partial(self.new_calculation, calculation_type="convergence")
        )
        self.act_eos = workflows.addAction("&Equation of State…")
        self.act_eos.setToolTip(
            "Energies at volumes around the structure (ions relaxed when free) and a "
            "Birch–Murnaghan fit: V₀, B₀ and B′"
        )
        self.act_eos.triggered.connect(partial(self.new_calculation, calculation_type="eos"))
        self.act_elastic = workflows.addAction("Elastic &Constants…")
        self.act_elastic.setToolTip(
            "Strain the cell with the patterns of its Laue class and fit stress to strain: "
            "C_ij, bulk and shear moduli, stability"
        )
        self.act_elastic.triggered.connect(
            partial(self.new_calculation, calculation_type="elastic")
        )
        self.act_phonopy = workflows.addAction("Phonons by &Displacements…")
        self.act_phonopy.setToolTip(
            "Phonons from the forces in supercells with one atom moved (phonopy): for hybrids, "
            "meta-GGAs and others that ph.x cannot do"
        )
        self.act_phonopy.triggered.connect(
            partial(self.new_calculation, calculation_type="phonopy")
        )
        self.act_qha = workflows.addAction("Thermal E&xpansion…")
        self.act_qha.setToolTip(
            "Phonons at several volumes (phonopy, quasi-harmonic): thermal expansion, bulk "
            "modulus and heat capacity against temperature"
        )
        self.act_qha.triggered.connect(partial(self.new_calculation, calculation_type="qha"))
        self.act_conductivity = workflows.addAction("Lattice Thermal &Conductivity…")
        self.act_conductivity.setToolTip(
            "Heat carried by phonons that scatter each other (phono3py), from the forces in "
            "supercells with random displacements"
        )
        self.act_conductivity.triggered.connect(
            partial(self.new_calculation, calculation_type="phono3py")
        )
        self.act_neb = workflows.addAction("&Transition State (NEB)…")
        self.act_neb.setToolTip(
            "The minimum-energy path between this structure and another one, and its barrier"
        )
        self.act_neb.triggered.connect(partial(self.new_calculation, calculation_type="neb"))

        analysis = menu("&Analysis")
        analysis.addActions([self.act_band_structure, self.act_dos, self.act_volumetric])
        analysis.addAction(self.act_convergence_results)
        analysis.addAction(self.act_eos_results)
        analysis.addAction(self.act_elastic_results)
        analysis.addAction(self.act_qha_results)
        analysis.addAction(self.act_conductivity_results)
        analysis.addAction(self.act_neb_results)
        analysis.addAction(self.act_hubbard_results)
        analysis.addAction(self.act_wannier_results)
        analysis.addAction(self.act_optics_results)
        analysis.addAction(self.act_tddfpt_results)
        analysis.addAction(self.act_bader_results)
        analysis.addAction(self.act_transport_results)
        analysis.addAction(self.act_fermi_results)
        analysis.addAction(self.act_phonon_results)
        analysis.addAction(self.act_vibration_results)
        analysis.addAction(self.act_gw_results)
        analysis.addAction(self.act_bse_results)
        analysis.addAction(self.act_mobility_results)
        analysis.addAction(self.act_supercond_results)
        analysis.addAction(self.act_solvation_results)
        analysis.addAction(self.act_phase_diagram)
        analysis.addAction(self.act_compare)
        analysis.addAction(self.act_trajectory)

        tools = menu("&Tools")
        tools.addAction(self.act_pseudo_library)
        tools.addAction(self.act_variable_reference)

        help_ = menu("&Help")
        help_.addActions([self.act_help, self.act_tutorial])
        help_.addSeparator()
        help_.addActions([self.act_welcome, self.act_qe_docs])
        help_.addSeparator()
        help_.addAction(self.act_report)
        help_.addActions([self.act_about, self.act_about_qt])

    def _create_toolbar(self) -> None:
        bar = QToolBar("Main", self)
        bar.setObjectName("MainToolBar")
        bar.setIconSize(QSize(20, 20))
        bar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        bar.addAction(self.act_import)
        bar.addSeparator()
        bar.addAction(self.act_new_calc)
        bar.addSeparator()
        bar.addAction(self.act_preferences)
        self.addToolBar(bar)
        self.toolbar = bar

    def _create_status_bar(self) -> None:
        self.qe_label = QLabel()
        self.qe_version: QEVersion | None = None
        self.project_label = QLabel("No project (session only)")
        self.statusBar().addPermanentWidget(self.project_label)
        self.statusBar().addPermanentWidget(self.qe_label)
        self._update_qe_status()

    def _load_config(self) -> Config:
        try:
            return Config.load()
        except ConfigError as exc:
            log.error("%s Using default settings for this session.", exc)
            QMessageBox.warning(self, "Configuration error", f"{exc}\n\nUsing default settings.")
            return Config().effective()

    def _update_qe_status(self) -> None:
        """Locate pw.x and read its version in the background; show the result in the status bar."""
        exe = self.config.find_executable("pw.x")
        if exe is None:
            where = f"in {self.config.qe_bin_dir}" if self.config.qe_bin_dir else "on PATH"
            self.qe_label.setText("Warning: pw.x not found")
            self.qe_label.setToolTip(
                f"pw.x was not found {where}. Set the QE directory in Edit → Preferences."
            )
            self.qe_version = None
            return
        self.qe_label.setText(f"pw.x: {exe} (checking…)")

        def done(info: object) -> None:
            self.qe_version = info if isinstance(info, QEVersion) else None
            if self.qe_version is None:
                self.qe_label.setText(f"Warning: {exe} printed no QE banner")
                return
            self.qe_label.setText(
                f"QE {self.qe_version.version} · {self.qe_version.parallel or '?'}"
            )
            commit = self.qe_version.git_commit
            self.qe_label.setToolTip(
                f"{exe}\n{self.qe_version.describe()}" + (f"\ngit {commit[:12]}" if commit else "")
            )
            log.info("Using %s (%s)", exe, self.qe_version.describe())

        run_in_background(lambda: detect_qe_version(exe), done, owner=self)

    # ================================================================== layout persistence
    def _restore_layout(self) -> None:
        geometry = self.settings.value("window/geometry")
        state = self.settings.value("window/state")
        if isinstance(geometry, QByteArray):
            self.restoreGeometry(geometry)
        if isinstance(state, QByteArray) and not self.restoreState(state, STATE_VERSION):
            log.info("The window layout of another version was not used.")
            self.restoreState(self._default_state, STATE_VERSION)

    def reset_layout(self) -> None:
        self.restoreState(self._default_state, STATE_VERSION)
        for dock in (self.explorer_dock, self.properties_dock, self.log_dock, self.jobs_dock):
            dock.show()

    # ================================================================== documents
    def show_welcome(self) -> None:
        for i in range(self.documents.count()):
            if isinstance(self.documents.widget(i), WelcomePage):
                self.documents.setCurrentIndex(i)
                return
        page = WelcomePage(
            [
                self.act_tutorial,
                self.act_import,
                self.act_new_project,
                self.act_open_project,
                self.act_preferences,
            ],
            self.example_actions,
            self,
        )
        self.documents.insertTab(0, page, "Welcome")
        self.documents.setCurrentIndex(0)

    def open_help(self, page: str = CONTENTS) -> HelpWindow:
        """Show a page of the documentation in the help window (one per main window)."""
        if self.help_window is None:
            # no parent: a dialog that blocks this window must not block the text beside it
            self.help_window = HelpWindow()
        self.help_window.show_page(page)
        return self.help_window

    def structure_documents(self) -> list[StructureDocument]:
        return [
            w
            for i in range(self.documents.count())
            if isinstance(w := self.documents.widget(i), StructureDocument)
        ]

    def current_structure(self) -> StructureDocument | None:
        widget = self.documents.currentWidget()
        return widget if isinstance(widget, StructureDocument) else None

    def open_structure(self, structure: Structure, source: str) -> StructureDocument:
        """Open a document tab; with a project, the structure is added to it (once)."""
        doc = StructureDocument(f"s{next(self._ids)}", structure, source, self)
        self.undo_group.addStack(doc.undo_stack)
        doc.structure_changed.connect(lambda s, d=doc: self._on_structure_edited(d))
        doc.modified_changed.connect(lambda _m, d=doc: self._on_structure_edited(d))
        doc.status_message.connect(lambda text: self.statusBar().showMessage(text, 10000))
        label = structure.label or structure.formula
        index = self.documents.addTab(doc, tab_label(label))
        self.documents.setTabToolTip(index, source)
        self.documents.setCurrentIndex(index)
        if self.project is not None:
            self._project_call(lambda p: p.add_structure(structure))
            self.refresh_project()
        else:
            self.explorer.add_structure(doc.doc_id, f"{label}  ·  {structure.formula}", source)
        log.info(
            "Opened %s (%s, %d atoms) from %s", label, structure.formula, structure.nat, source
        )
        return doc

    def focus_document(self, doc_id: str) -> None:
        for doc in self.structure_documents():
            if doc.doc_id == doc_id:
                self.documents.setCurrentWidget(doc)
                return

    def monitor_documents(self) -> list[MonitorDocument]:
        return [
            w
            for i in range(self.documents.count())
            if isinstance(w := self.documents.widget(i), MonitorDocument)
        ]

    def open_monitor(self, job: Job, title: str = "") -> MonitorDocument:
        """The job's monitor tab (created on first use)."""
        for doc in self.monitor_documents():
            if doc.job is job:
                self.documents.setCurrentWidget(doc)
                return doc
        doc = MonitorDocument(job, self.job_manager, self)
        doc.results_requested.connect(self.open_job_results)
        doc.step_requested.connect(self.open_workflow_step)
        index = self.documents.addTab(doc, tab_label(title or f"Monitor: {job.name}"))
        self.documents.setTabToolTip(index, str(job.workdir))
        self.documents.setCurrentIndex(index)
        return doc

    def electronic_documents(self) -> list[ElectronicDocument]:
        return [
            w
            for i in range(self.documents.count())
            if isinstance(w := self.documents.widget(i), ElectronicDocument)
        ]

    def study_documents(
        self,
    ) -> list[
        StudyDocument
        | EosDocument
        | ElasticDocument
        | NebDocument
        | QuasiHarmonicDocument
        | ConductivityDocument
    ]:
        return [
            w
            for i in range(self.documents.count())
            if isinstance(w := self.documents.widget(i), STUDY_DOCUMENTS)
        ]

    def show_study(self) -> None:
        """Analysis → Convergence Test / Equation of State: the study selected in the project
        tree (or a step of it), or the one whose monitor is shown."""
        target = self._workflow_target()
        if target is None:
            self.statusBar().showMessage(
                "Select a convergence test, equation of state, elastic-constant study or "
                "transition-state search in the project tree, or show its monitor.",
                10000,
            )
            return
        self.open_study(*target)

    def open_study(self, workdir: Path, name: str) -> None:
        """The results of the study in ``workdir`` (read in the background; an open one is
        read again, since more runs may have finished)."""
        if study_kind(workdir) == "phonopy":  # the same results as ph.x's
            self.open_phonons(workdir, name)
            return
        for doc in self.study_documents():
            if doc.workdir == workdir:
                self.close_tab(self.documents.indexOf(doc))

        def shown(
            data: ConvergenceData | EosData | ElasticData | NebData | QhaData | ConductivityData,
        ) -> None:
            doc: (
                StudyDocument
                | EosDocument
                | ElasticDocument
                | NebDocument
                | QuasiHarmonicDocument
                | ConductivityDocument
            )
            if isinstance(data, NebData):
                if data.band is None:
                    why = data.notes[0] if data.notes else "no path yet"
                    self.statusBar().showMessage(f"{name}: nothing to show yet ({why})", 15000)
                    return
                doc = NebDocument(data, workdir, self)
                doc.structure_requested.connect(
                    lambda s: self.open_structure(s, "image of a reaction path")
                )
                title = f"NEB: {name}"
            elif isinstance(data, QhaData):
                if not data.points:
                    why = data.notes[0] if data.notes else "no run has finished yet"
                    self.statusBar().showMessage(f"{name}: nothing to show yet ({why})", 15000)
                    return
                doc = QuasiHarmonicDocument(data, workdir, self)
                title = f"Thermal expansion: {name}"
            elif isinstance(data, ConductivityData):
                if data.state != "done":
                    self.statusBar().showMessage(
                        f"{name}: nothing to show yet ({data.error})", 15000
                    )
                    return
                self.statusBar().clearMessage()
                doc = ConductivityDocument(data, workdir, self)
                title = f"Thermal conductivity: {name}"
            elif isinstance(data, ElasticData):
                if not data.points:
                    why = data.notes[0] if data.notes else "no run has finished yet"
                    self.statusBar().showMessage(f"{name}: nothing to show yet ({why})", 15000)
                    return
                doc = ElasticDocument(data, workdir, self)
                title = f"Elastic: {name}"
            elif isinstance(data, EosData):
                if not data.points:
                    why = data.notes[0] if data.notes else "no run has finished yet"
                    self.statusBar().showMessage(f"{name}: nothing to show yet ({why})", 15000)
                    return
                doc = EosDocument(data, workdir, self)
                doc.structure_requested.connect(self.open_eos_structure)
                title = f"EOS: {name}"
            else:
                if not data.scans:
                    why = data.notes[0] if data.notes else "no run has finished yet"
                    self.statusBar().showMessage(f"{name}: nothing to show yet ({why})", 15000)
                    return
                doc = StudyDocument(data, workdir, self)
                doc.use_requested.connect(self.use_study_values)
                title = f"Convergence: {name}"
            index = self.documents.addTab(doc, tab_label(title))
            self.documents.setTabToolTip(index, str(workdir))
            self.documents.setCurrentIndex(index)

        def failed(exc: BaseException) -> None:
            self.statusBar().showMessage(f"{name}: {exc}", 15000)

        if study_kind(workdir) == "phono3py":
            self.statusBar().showMessage(f"{name}: computing the thermal conductivity…")
        run_in_background(lambda: load_study(workdir), shown, failed, self)

    def hubbard_documents(self) -> list[HubbardDocument]:
        return [
            w
            for i in range(self.documents.count())
            if isinstance(w := self.documents.widget(i), HubbardDocument)
        ]

    def show_hubbard(self) -> None:
        """Analysis → Hubbard U: of the workflow selected in the project tree (or a step of
        it), or the one whose monitor is shown."""
        target = self._workflow_target()
        if target is None:
            self.statusBar().showMessage(
                "Select a workflow with a Hubbard U step in the project tree, or show its monitor.",
                10000,
            )
            return
        self.open_hubbard(*target)

    def open_hubbard(self, workdir: Path, name: str) -> None:
        """hp.x's U in the workflow in ``workdir`` (read in the background; an open one is
        read again)."""
        for doc in self.hubbard_documents():
            if doc.workdir == workdir:
                self.close_tab(self.documents.indexOf(doc))

        def shown(data: HubbardData) -> None:
            if data.result is None:
                self.statusBar().showMessage(f"{name}: no Hubbard U yet ({data.error})", 15000)
                return
            doc = HubbardDocument(data, workdir, self)
            doc.use_requested.connect(self.use_computed_u)
            index = self.documents.addTab(doc, tab_label(f"Hubbard U: {name}"))
            self.documents.setTabToolTip(index, str(workdir))
            self.documents.setCurrentIndex(index)

        def failed(exc: BaseException) -> None:
            self.statusBar().showMessage(f"{name}: {exc}", 15000)

        run_in_background(lambda: load_hubbard(workdir), shown, failed, self)

    def wannier_documents(self) -> list[WannierDocument]:
        return [
            w
            for i in range(self.documents.count())
            if isinstance(w := self.documents.widget(i), WannierDocument)
        ]

    def show_wannier(self) -> None:
        """Analysis → Wannier Functions: of the workflow selected in the project tree (or a
        step of it), or the one whose monitor is shown."""
        target = self._workflow_target()
        if target is None:
            self.statusBar().showMessage(
                "Select a workflow with a Wannier90 step in the project tree, or show its monitor.",
                10000,
            )
            return
        self.open_wannier(*target)

    def open_wannier(self, workdir: Path, name: str) -> None:
        """The Wannier functions of the workflow in ``workdir`` (read in the background; an
        open one is read again)."""
        for doc in self.wannier_documents():
            if doc.workdir == workdir:
                self.close_tab(self.documents.indexOf(doc))

        def shown(data: WannierData) -> None:
            if data.arrays is None:
                self.statusBar().showMessage(
                    f"{name}: no Wannier functions yet ({data.error})", 15000
                )
                return
            doc = WannierDocument(data, workdir, self)
            index = self.documents.addTab(doc, tab_label(f"Wannier: {name}"))
            self.documents.setTabToolTip(index, str(workdir))
            self.documents.setCurrentIndex(index)

        def failed(exc: BaseException) -> None:
            self.statusBar().showMessage(f"{name}: {exc}", 15000)

        run_in_background(lambda: load_wannier(workdir), shown, failed, self)

    def optics_documents(self) -> list[OpticsDocument]:
        return [
            w
            for i in range(self.documents.count())
            if isinstance(w := self.documents.widget(i), OpticsDocument)
        ]

    def show_optics(self) -> None:
        """Analysis → Optical Spectra: of the workflow selected in the project tree (or a step
        of it), or the one whose monitor is shown."""
        target = self._workflow_target()
        if target is None:
            self.statusBar().showMessage(
                "Select a workflow with an epsilon.x step in the project tree, or show its "
                "monitor.",
                10000,
            )
            return
        self.open_optics(*target)

    def open_optics(self, workdir: Path, name: str) -> None:
        """The spectra of the workflow in ``workdir`` (read in the background)."""
        for doc in self.optics_documents():
            if doc.workdir == workdir:
                self.close_tab(self.documents.indexOf(doc))

        def shown(data: OpticsData) -> None:
            if data.energies_ev is None:
                self.statusBar().showMessage(f"{name}: no spectra yet ({data.error})", 15000)
                return
            doc = OpticsDocument(data, workdir, self)
            index = self.documents.addTab(doc, tab_label(f"Optics: {name}"))
            self.documents.setTabToolTip(index, str(workdir))
            self.documents.setCurrentIndex(index)

        def failed(exc: BaseException) -> None:
            self.statusBar().showMessage(f"{name}: {exc}", 15000)

        run_in_background(lambda: load_optics(workdir), shown, failed, self)

    def tddfpt_documents(self) -> list[TddfptDocument]:
        return [
            w
            for i in range(self.documents.count())
            if isinstance(w := self.documents.widget(i), TddfptDocument)
        ]

    def show_tddfpt(self) -> None:
        """Analysis → TDDFPT Spectra: of the workflow selected in the project tree (or a step
        of it), or the one whose monitor is shown."""
        target = self._workflow_target()
        if target is None:
            self.statusBar().showMessage(
                "Select a workflow with a turbo_spectrum.x step in the project tree, or show "
                "its monitor.",
                10000,
            )
            return
        self.open_tddfpt(*target)

    def open_tddfpt(self, workdir: Path, name: str) -> None:
        """The TDDFPT spectra of the workflow in ``workdir`` (read in the background)."""
        for doc in self.tddfpt_documents():
            if doc.workdir == workdir:
                self.close_tab(self.documents.indexOf(doc))

        def shown(data: TddfptData) -> None:
            if data.energies_ev is None:
                self.statusBar().showMessage(f"{name}: no spectra yet ({data.error})", 15000)
                return
            doc = TddfptDocument(data, workdir, self)
            index = self.documents.addTab(doc, tab_label(f"TDDFPT: {name}"))
            self.documents.setTabToolTip(index, str(workdir))
            self.documents.setCurrentIndex(index)

        def failed(exc: BaseException) -> None:
            self.statusBar().showMessage(f"{name}: {exc}", 15000)

        run_in_background(lambda: load_tddfpt(workdir), shown, failed, self)

    def bader_documents(self) -> list[BaderDocument]:
        return [
            w
            for i in range(self.documents.count())
            if isinstance(w := self.documents.widget(i), BaderDocument)
        ]

    def show_bader(self) -> None:
        """Analysis → Bader Charges: of the workflow selected in the project tree (or a step
        of it), or the one whose monitor is shown."""
        target = self._workflow_target()
        if target is None:
            self.statusBar().showMessage(
                "Select a workflow with a Bader step in the project tree, or show its monitor.",
                10000,
            )
            return
        self.open_bader(*target)

    def open_bader(self, workdir: Path, name: str) -> None:
        """The Bader charges of the workflow in ``workdir`` (read in the background)."""
        for doc in self.bader_documents():
            if doc.workdir == workdir:
                self.close_tab(self.documents.indexOf(doc))

        def shown(data: BaderData) -> None:
            if data.charge is None:
                self.statusBar().showMessage(f"{name}: no charges yet ({data.error})", 15000)
                return
            doc = BaderDocument(data, workdir, self)
            index = self.documents.addTab(doc, tab_label(f"Bader: {name}"))
            self.documents.setTabToolTip(index, str(workdir))
            self.documents.setCurrentIndex(index)

        def failed(exc: BaseException) -> None:
            self.statusBar().showMessage(f"{name}: {exc}", 15000)

        run_in_background(lambda: load_bader(workdir), shown, failed, self)

    def transport_documents(self) -> list[TransportDocument]:
        return [
            w
            for i in range(self.documents.count())
            if isinstance(w := self.documents.widget(i), TransportDocument)
        ]

    def show_transport(self) -> None:
        """Analysis → Transport Coefficients: of the workflow selected in the project tree (or
        a step of it), or the one whose monitor is shown."""
        target = self._workflow_target()
        if target is None:
            self.statusBar().showMessage(
                "Select a workflow with a BoltzTraP2 step in the project tree, or show its "
                "monitor.",
                10000,
            )
            return
        self.open_transport(*target)

    def open_transport(self, workdir: Path, name: str) -> None:
        """The transport coefficients of the workflow in ``workdir`` (read in the background)."""
        for doc in self.transport_documents():
            if doc.workdir == workdir:
                self.close_tab(self.documents.indexOf(doc))

        def shown(data: TransportData) -> None:
            if data.mu_ev is None:
                self.statusBar().showMessage(f"{name}: no coefficients yet ({data.error})", 15000)
                return
            doc = TransportDocument(data, workdir, self)
            index = self.documents.addTab(doc, tab_label(f"Transport: {name}"))
            self.documents.setTabToolTip(index, str(workdir))
            self.documents.setCurrentIndex(index)

        def failed(exc: BaseException) -> None:
            self.statusBar().showMessage(f"{name}: {exc}", 15000)

        run_in_background(lambda: load_transport(workdir), shown, failed, self)

    def fermi_documents(self) -> list[FermiDocument]:
        return [
            w
            for i in range(self.documents.count())
            if isinstance(w := self.documents.widget(i), FermiDocument)
        ]

    def show_fermi(self) -> None:
        """Analysis → Fermi Surface: of the workflow selected in the project tree (or a step of
        it), or the one whose monitor is shown."""
        target = self._workflow_target()
        if target is None:
            self.statusBar().showMessage(
                "Select a workflow with a Fermi surface step in the project tree, or show its "
                "monitor.",
                10000,
            )
            return
        self.open_fermi(*target)

    def open_fermi(self, workdir: Path, name: str) -> None:
        """The Fermi surface of the workflow in ``workdir`` (made in the background)."""
        for doc in self.fermi_documents():
            if doc.workdir == workdir:
                self.close_tab(self.documents.indexOf(doc))
        self.statusBar().showMessage(f"{name}: computing the Fermi surface…")

        def shown(data: FermiData) -> None:
            if not data.ready:
                self.statusBar().showMessage(f"{name}: {data.error}", 15000)
                return
            self.statusBar().clearMessage()
            doc = FermiDocument(data, workdir, self)
            index = self.documents.addTab(doc, tab_label(f"Fermi surface: {name}"))
            self.documents.setTabToolTip(index, str(workdir))
            self.documents.setCurrentIndex(index)

        def failed(exc: BaseException) -> None:
            self.statusBar().showMessage(f"{name}: {exc}", 15000)

        run_in_background(lambda: load_fermi(workdir), shown, failed, self)

    def phonon_documents(self) -> list[PhononDocument]:
        return [
            w
            for i in range(self.documents.count())
            if isinstance(w := self.documents.widget(i), PhononDocument)
        ]

    def show_phonons(self) -> None:
        """Analysis → Phonons: of the workflow selected in the project tree (or
        a step of it), or the one whose monitor is shown."""
        target = self._workflow_target()
        if target is None:
            self.statusBar().showMessage(
                "Select a workflow with phonon steps in the project tree, or show its monitor.",
                10000,
            )
            return
        self.open_phonons(*target)

    def open_phonons(self, workdir: Path, name: str) -> None:
        """The phonons of the workflow in ``workdir`` (read in the background)."""
        for doc in self.phonon_documents():
            if doc.workdir == workdir:
                self.close_tab(self.documents.indexOf(doc))

        def shown(data: PhononData) -> None:
            if data.dispersion is None and data.dos is None:
                self.statusBar().showMessage(f"{name}: no phonons yet ({data.error})", 15000)
                return
            doc = PhononDocument(data, workdir, self)
            index = self.documents.addTab(doc, tab_label(f"Phonons: {name}"))
            self.documents.setTabToolTip(index, str(workdir))
            self.documents.setCurrentIndex(index)

        def failed(exc: BaseException) -> None:
            self.statusBar().showMessage(f"{name}: {exc}", 15000)

        run_in_background(lambda: load_phonons(workdir), shown, failed, self)

    def gw_documents(self) -> list[GwDocument]:
        return [
            w
            for i in range(self.documents.count())
            if isinstance(w := self.documents.widget(i), GwDocument)
        ]

    def show_gw(self) -> None:
        """Analysis → Quasiparticle Bands: of the workflow selected in the project tree (or a
        step of it), or the one whose monitor is shown."""
        target = self._workflow_target()
        if target is None:
            self.statusBar().showMessage(
                "Select a workflow with a GW step in the project tree, or show its monitor.",
                10000,
            )
            return
        self.open_gw(*target)

    def open_gw(self, workdir: Path, name: str) -> None:
        """The quasiparticle energies of the workflow in ``workdir`` (read in the background)."""
        for doc in self.gw_documents():
            if doc.workdir == workdir:
                self.close_tab(self.documents.indexOf(doc))

        def shown(data: GwData) -> None:
            if data.energies is None:
                self.statusBar().showMessage(
                    f"{name}: no quasiparticle energies yet ({data.error})", 15000
                )
                return
            doc = GwDocument(data, workdir, self)
            index = self.documents.addTab(doc, tab_label(f"GW: {name}"))
            self.documents.setTabToolTip(index, str(workdir))
            self.documents.setCurrentIndex(index)

        def failed(exc: BaseException) -> None:
            self.statusBar().showMessage(f"{name}: {exc}", 15000)

        run_in_background(lambda: load_gw(workdir), shown, failed, self)

    def bse_documents(self) -> list[BseDocument]:
        return [
            w
            for i in range(self.documents.count())
            if isinstance(w := self.documents.widget(i), BseDocument)
        ]

    def show_bse(self) -> None:
        """Analysis → Absorption with Excitons: of the workflow selected in the project tree (or
        a step of it), or the one whose monitor is shown."""
        target = self._workflow_target()
        if target is None:
            self.statusBar().showMessage(
                "Select a workflow with a BSE step in the project tree, or show its monitor.",
                10000,
            )
            return
        self.open_bse(*target)

    def open_bse(self, workdir: Path, name: str) -> None:
        """The absorption spectrum of the workflow in ``workdir`` (read in the background)."""
        for doc in self.bse_documents():
            if doc.workdir == workdir:
                self.close_tab(self.documents.indexOf(doc))

        def shown(data: BseData) -> None:
            if data.spectrum is None:
                self.statusBar().showMessage(f"{name}: no spectrum yet ({data.error})", 15000)
                return
            doc = BseDocument(data, workdir, self)
            doc.exciton_requested.connect(lambda state: self.open_exciton(workdir, name, state))
            index = self.documents.addTab(doc, tab_label(f"BSE: {name}"))
            self.documents.setTabToolTip(index, str(workdir))
            self.documents.setCurrentIndex(index)

        def failed(exc: BaseException) -> None:
            self.statusBar().showMessage(f"{name}: {exc}", 15000)

        run_in_background(lambda: load_bse(workdir), shown, failed, self)

    def exciton_documents(self) -> list[ExcitonDocument]:
        return [
            w
            for i in range(self.documents.count())
            if isinstance(w := self.documents.widget(i), ExcitonDocument)
        ]

    def open_exciton(self, workdir: Path, name: str, state: int) -> None:
        """One exciton of the BSE run in ``workdir``: its pairs and wavefunction. The workflow has
        one such document, which changes to ``state``."""
        for doc in self.exciton_documents():
            if doc.workdir == workdir:
                self.documents.setCurrentWidget(doc)
                doc.state.setValue(state)
                return

        def shown(run: ExcitonRun) -> None:
            doc = ExcitonDocument(run, state, lambda: self.config, self)
            index = self.documents.addTab(doc, tab_label(f"Exciton: {name}"))
            self.documents.setTabToolTip(index, str(workdir))
            self.documents.setCurrentIndex(index)

        def failed(exc: BaseException) -> None:
            self.statusBar().showMessage(f"{name}: {exc}", 15000)

        run_in_background(lambda: load_exciton_run(workdir), shown, failed, self)

    def mobility_documents(self) -> list[MobilityDocument]:
        return [
            w
            for i in range(self.documents.count())
            if isinstance(w := self.documents.widget(i), MobilityDocument)
        ]

    def show_mobility(self) -> None:
        """Analysis → Carrier Mobility: of the workflow selected in the project tree (or
        a step of it), or the one whose monitor is shown."""
        target = self._workflow_target()
        if target is None:
            self.statusBar().showMessage(
                "Select a workflow with a mobility (EPW) step in the project tree, or show its "
                "monitor.",
                10000,
            )
            return
        self.open_mobility(*target)

    def open_mobility(self, workdir: Path, name: str) -> None:
        """The mobilities of the workflow in ``workdir`` (read in the background)."""
        for doc in self.mobility_documents():
            if doc.workdir == workdir:
                self.close_tab(self.documents.indexOf(doc))

        def shown(data: MobilityData) -> None:
            if not data.carriers:
                self.statusBar().showMessage(f"{name}: no mobility yet ({data.error})", 15000)
                return
            doc = MobilityDocument(data, workdir, self)
            index = self.documents.addTab(doc, tab_label(f"Mobility: {name}"))
            self.documents.setTabToolTip(index, str(workdir))
            self.documents.setCurrentIndex(index)

        def failed(exc: BaseException) -> None:
            self.statusBar().showMessage(f"{name}: {exc}", 15000)

        run_in_background(lambda: load_mobility(workdir), shown, failed, self)

    def supercond_documents(self) -> list[SupercondDocument]:
        return [
            w
            for i in range(self.documents.count())
            if isinstance(w := self.documents.widget(i), SupercondDocument)
        ]

    def show_supercond(self) -> None:
        """Analysis → Superconductivity: of the workflow selected in the project tree (or a step
        of it), or the one whose monitor is shown."""
        target = self._workflow_target()
        if target is None:
            self.statusBar().showMessage(
                "Select a workflow with a superconductivity (EPW) step in the project tree, or "
                "show its monitor.",
                10000,
            )
            return
        self.open_supercond(*target)

    def open_supercond(self, workdir: Path, name: str) -> None:
        """The superconductivity of the workflow in ``workdir`` (read in the background)."""
        for doc in self.supercond_documents():
            if doc.workdir == workdir:
                self.close_tab(self.documents.indexOf(doc))

        def shown(data: SupercondData) -> None:
            if data.spectrum is None:
                self.statusBar().showMessage(f"{name}: no coupling yet ({data.error})", 15000)
                return
            doc = SupercondDocument(data, workdir, self)
            index = self.documents.addTab(doc, tab_label(f"Superconductivity: {name}"))
            self.documents.setTabToolTip(index, str(workdir))
            self.documents.setCurrentIndex(index)

        def failed(exc: BaseException) -> None:
            self.statusBar().showMessage(f"{name}: {exc}", 15000)

        run_in_background(lambda: load_supercond(workdir), shown, failed, self)

    def vibration_documents(self) -> list[VibrationDocument]:
        return [
            w
            for i in range(self.documents.count())
            if isinstance(w := self.documents.widget(i), VibrationDocument)
        ]

    def show_vibrations(self) -> None:
        """Analysis → Vibrations: of the workflow selected in the project tree (or
        a step of it), or the one whose monitor is shown."""
        target = self._workflow_target()
        if target is None:
            self.statusBar().showMessage(
                "Select a workflow with vibrations in the project tree, or show its monitor.",
                10000,
            )
            return
        self.open_vibrations(*target)

    def open_vibrations(self, workdir: Path, name: str) -> None:
        """The molecular vibrations of the workflow in ``workdir`` (read in the background)."""
        for doc in self.vibration_documents():
            if doc.workdir == workdir:
                self.close_tab(self.documents.indexOf(doc))

        def shown(data: VibrationData) -> None:
            if data.modes is None:
                self.statusBar().showMessage(f"{name}: no vibrations yet ({data.error})", 15000)
                return
            doc = VibrationDocument(data, workdir, self)
            index = self.documents.addTab(doc, tab_label(f"Vibrations: {name}"))
            self.documents.setTabToolTip(index, str(workdir))
            self.documents.setCurrentIndex(index)

        def failed(exc: BaseException) -> None:
            self.statusBar().showMessage(f"{name}: {exc}", 15000)

        run_in_background(lambda: load_vibrations(workdir), shown, failed, self)

    def solvation_documents(self) -> list[SolvationDocument]:
        return [
            w
            for i in range(self.documents.count())
            if isinstance(w := self.documents.widget(i), SolvationDocument)
        ]

    def show_solvation(self) -> None:
        """Analysis → Implicit Solvation: of the workflow selected in the project tree (or a step
        of it), or the one whose monitor is shown."""
        target = self._workflow_target()
        if target is None:
            self.statusBar().showMessage(
                "Select a workflow with solvation (Environ) steps in the project tree, or show "
                "its monitor.",
                10000,
            )
            return
        self.open_solvation(*target)

    def open_solvation(self, workdir: Path, name: str) -> None:
        """The solvation results of the workflow in ``workdir`` (read in the background)."""
        for doc in self.solvation_documents():
            if doc.workdir == workdir:
                self.close_tab(self.documents.indexOf(doc))

        def shown(data: SolvationData) -> None:
            if data.solvation_ev is None:
                self.statusBar().showMessage(f"{name}: no solvation yet ({data.error})", 15000)
                return
            doc = SolvationDocument(data, workdir, self)
            index = self.documents.addTab(doc, tab_label(f"Solvation: {name}"))
            self.documents.setTabToolTip(index, str(workdir))
            self.documents.setCurrentIndex(index)

        def failed(exc: BaseException) -> None:
            self.statusBar().showMessage(f"{name}: {exc}", 15000)

        run_in_background(lambda: load_solvation(workdir), shown, failed, self)

    def phase_diagram_documents(self) -> list[PhaseDiagramDocument]:
        return [
            w
            for i in range(self.documents.count())
            if isinstance(w := self.documents.widget(i), PhaseDiagramDocument)
        ]

    def open_phase_diagram(
        self, spec: PhaseDiagramSpec | None = None, diagram_id: str | None = None
    ) -> PhaseDiagramDocument | None:
        """Analysis → Phase Diagram…: a new setup over the project's finished runs, or a saved
        diagram (``spec``, ``diagram_id``)."""
        project = self.project
        if project is None:
            self.statusBar().showMessage(
                "A phase diagram compares finished runs: open a project first.", 10000
            )
            return None
        found = self._project_call(candidates)
        saved = self._project_call(lambda p: p.list_diagrams()) or []
        if not found:
            self.statusBar().showMessage(
                "No finished calculation with an energy in this project yet.", 10000
            )
            return None
        doc = PhaseDiagramDocument(
            found,
            partial(build_system, project),
            spec,
            self,
            saved=saved,
            diagram_id=diagram_id,
            refresh=lambda: self._project_call(candidates) or [],
        )
        doc.save_requested.connect(partial(self.save_phase_diagram, doc))
        doc.references_requested.connect(partial(self.run_missing_references, doc))
        index = self.documents.addTab(doc, tab_label(f"Phase diagram: {doc.name.text()}"))
        self.documents.setCurrentIndex(index)
        return doc

    def trajectory_documents(self) -> list[TrajectoryDocument]:
        return [
            w
            for i in range(self.documents.count())
            if isinstance(w := self.documents.widget(i), TrajectoryDocument)
        ]

    def _run_target(self) -> tuple[Path, str, tuple[bool, bool, bool]] | None:
        """(workdir, name, periodicity) of the single run whose monitor or results are shown,
        else of the calculation selected in the project tree."""
        current = self.documents.currentWidget()
        if isinstance(current, MonitorDocument) and not current.job.is_workflow:
            return current.job.workdir, current.job.name, current.job.pbc
        if isinstance(current, ResultsDocument):
            source = current.source
            return source.workdir, source.name, source.input_structure.pbc
        if self.project is None:
            return None
        kind, ident = self.explorer.current()
        if kind != "calculation":
            return None
        found = self._project_call(
            lambda p: (c := p.get_calculation(ident), p.get_structure(c.structure_id).pbc)
        )
        return None if found is None else (found[0].workdir, found[0].label, found[1])

    def show_trajectory(self) -> None:
        """Analysis → Trajectory: of the run shown or selected."""
        target = self._run_target()
        if target is None:
            self.statusBar().showMessage(
                "Select a molecular-dynamics run in the project tree, or show its monitor.", 10000
            )
            return
        self.open_trajectory(*target)

    def open_trajectory(
        self, workdir: Path, name: str, pbc: tuple[bool, bool, bool] = (True, True, True)
    ) -> None:
        """The trajectory of the run in ``workdir`` (read in the background; also of a run that
        goes on, as far as it is)."""
        for doc in self.trajectory_documents():
            if doc.workdir == workdir:
                self.close_tab(self.documents.indexOf(doc))

        def shown(trajectory: Trajectory) -> None:
            doc = TrajectoryDocument(trajectory, workdir, name, self)
            index = self.documents.addTab(doc, tab_label(f"Trajectory: {name}"))
            self.documents.setTabToolTip(index, str(workdir))
            self.documents.setCurrentIndex(index)

        def failed(exc: BaseException) -> None:
            self.statusBar().showMessage(f"{name}: {exc}", 15000)

        run_in_background(lambda: load_trajectory(workdir, pbc), shown, failed, self)

    def comparison_documents(self) -> list[CompareDocument]:
        return [
            w
            for i in range(self.documents.count())
            if isinstance(w := self.documents.widget(i), CompareDocument)
        ]

    def open_comparison(self, batch_id: str = "") -> CompareDocument | None:
        """The runs of the project side by side (one document per project), or those of a
        batch."""
        project = self.project
        if project is None:
            self.statusBar().showMessage("Open a project to compare its calculations.", 10000)
            return None

        def read() -> tuple[list[Run], list[BatchRecord]] | None:
            if self.project is not project:
                return None
            return self._project_call(lambda p: (load_runs(p), p.list_batches()))

        doc = next(
            (
                d
                for d in self.comparison_documents()
                if d.folder == project.root.parent and d.objectName() == str(project.root)
            ),
            None,
        )
        if doc is None:
            doc = CompareDocument(read, project.name, project.root.parent, self)
            doc.setObjectName(str(project.root))
            doc.run_activated.connect(self._open_run)
            self.documents.addTab(doc, tab_label(f"Comparison: {project.name}"))
        else:
            doc.refresh()
        if batch_id:
            doc.show_batch(batch_id)
        self.documents.setCurrentWidget(doc)
        return doc

    def _open_run(self, kind: str, ident: str) -> None:
        if kind == "workflow":
            self.open_project_workflow(ident)
        else:
            self.open_project_calculation(ident)

    def ask_run_references(self, labels: list[str]) -> bool:
        """Confirm queueing the reference runs (tests patch this)."""
        answer = QMessageBox.question(
            self,
            "Run Missing References",
            "Queue these runs with the settings of the first ticked phase?\n\n"
            + "\n".join(f"• {x}" for x in labels),
        )
        return answer == QMessageBox.StandardButton.Yes

    def run_missing_references(self, doc: PhaseDiagramDocument, spec: PhaseDiagramSpec) -> None:
        """Queue the molecule and bulk runs the reservoirs of ``spec`` lack, with the first
        phase's method. Each becomes a project calculation; the document picks it up when it
        has finished (Compute)."""
        project = self.project
        if project is None or not spec.phases:
            self.statusBar().showMessage("Tick at least one phase first.", 8000)
            return
        try:
            plans = missing_references(build_system(project, spec))
        except ThermoError as exc:
            self.statusBar().showMessage(str(exc), 15000)
            return
        if not plans:
            self.statusBar().showMessage("Every reservoir has a reference run.", 8000)
            return
        library = self.pseudo_library()
        templates = self._project_call(
            lambda p: [p.load_calculation(ph.id, library) for ph in spec.phases]
        )
        if templates is None:
            return
        try:
            calcs = [(plan, reference_calculation(templates, plan)) for plan in plans]
        except (PwguiError, KeyError) as exc:
            self.statusBar().showMessage(f"Cannot set up the reference runs: {exc}", 15000)
            return
        if not self.ask_run_references([plan.label for plan, _ in calcs]):
            return
        for plan, calc in calcs:
            job = self.submit_job(calc, RunSpec(), plan.label)
            if job.project_calc is not None:
                doc.pending_references[plan.species] = job.project_calc[1]
        self.statusBar().showMessage(
            f"Queued {len(calcs)} reference run(s); press Compute when they have finished.", 10000
        )

    def save_phase_diagram(self, doc: PhaseDiagramDocument, spec: PhaseDiagramSpec) -> None:
        """Keep a diagram's setup in the project (the results are recomputed from the runs)."""

        def save(p: Project) -> str:
            if doc.diagram_id is None:
                return p.add_diagram(spec.to_dict())
            p.update_diagram(doc.diagram_id, spec.to_dict())
            return doc.diagram_id

        diagram_id = self._project_call(save)
        if diagram_id is not None:
            doc.diagram_id = diagram_id
            self.statusBar().showMessage(f"Saved phase diagram {spec.name!r}", 8000)

    def use_computed_u(self, data: HubbardData) -> None:
        """A new calculation like the one hp.x read, with the computed U."""
        calc = data.calculation
        self._open_result_structure(calc.structure)
        if self.current_structure() is not None:
            self.new_calculation(
                settings=calc,
                source=data.name,
                revise=lambda options: computed_u_options(options, data),
            )

    def open_eos_structure(self, structure: Structure) -> None:
        """An equation of state's structure at V₀, as a new document (and project structure)."""
        self.open_structure(structure, "equation of state (V₀)")

    def use_study_values(self, data: ConvergenceData) -> None:
        """A new calculation like the scanned one, with the study's suggested values."""
        calc = data.calculation
        if calc is None:
            return
        self._open_result_structure(calc.structure)
        if self.current_structure() is not None:
            self.new_calculation(
                settings=calc,
                source=data.name,
                revise=lambda options: suggested_options(options, data),
            )

    def volume_documents(self) -> list[VolumeDocument]:
        return [
            w
            for i in range(self.documents.count())
            if isinstance(w := self.documents.widget(i), VolumeDocument)
        ]

    def show_volumetric(self) -> None:
        """Analysis → Volumetric Data: for the workflow selected in the project tree (or a
        step of it), or the workflow whose monitor is shown."""
        target = self._workflow_target()
        if target is None:
            self.statusBar().showMessage(
                "Select a workflow with a density, ELF or work-function step in the project "
                "tree, or show its monitor.",
                10000,
            )
            return
        self.open_volumetric(*target)

    def open_volumetric(self, workdir: Path, name: str, step: str = "") -> None:
        """The volumetric document of the workflow in ``workdir`` at ``step`` (its first pp.x
        step by default; an open document is shown again)."""
        for doc in self.volume_documents():
            if doc.workdir == workdir:
                self.documents.setCurrentWidget(doc)
                if step:
                    doc.show_step(step)
                return

        def shown(steps: list[VolumeStep]) -> None:
            if not steps:
                self.statusBar().showMessage(
                    f"{name}: no finished density, ELF or work-function step", 15000
                )
                return
            doc = VolumeDocument(name, workdir, steps, self)
            doc.status_message.connect(lambda text: self.statusBar().showMessage(text, 10000))
            index = self.documents.addTab(doc, tab_label(f"Volumetric: {name}"))
            self.documents.setTabToolTip(index, str(workdir))
            self.documents.setCurrentIndex(index)
            if step:
                doc.show_step(step)

        def failed(exc: BaseException) -> None:
            self.statusBar().showMessage(f"{name}: {exc}", 15000)

        run_in_background(lambda: volume_steps(workdir), shown, failed, self)

    def show_electronic(self) -> None:
        """Analysis → Band Structure / Density of States: for the workflow selected in the
        project tree (or a step of it), or the workflow whose monitor is shown."""
        target = self._workflow_target()
        if target is None:
            self.statusBar().showMessage(
                "Select a workflow with a band structure or DOS in the project tree, or show "
                "its monitor.",
                10000,
            )
            return
        self.open_electronic(*target)

    def _workflow_target(self) -> tuple[Path, str] | None:
        """(workdir, name) of the workflow the analysis actions apply to: the current
        workflow document's, else the one selected in the project tree."""
        current = self.documents.currentWidget()
        if isinstance(current, MonitorDocument) and current.job.is_workflow:
            return current.job.workdir, current.job.name
        if isinstance(current, ElectronicDocument):
            return current.workdir, current.data.name
        if isinstance(current, VolumeDocument):
            return current.workdir, current.name
        if isinstance(
            current,
            (
                *STUDY_DOCUMENTS,
                HubbardDocument,
                WannierDocument,
                OpticsDocument,
                TddfptDocument,
                BaderDocument,
                TransportDocument,
                PhononDocument,
                GwDocument,
            ),
        ):
            return current.workdir, current.data.name
        if self.project is None:
            return None
        kind, ident = self.explorer.current()
        if kind == "calculation":
            record = self._project_call(lambda p: p.get_calculation(ident))
            if record is None or record.workflow_id is None:
                return None
            kind, ident = "workflow", record.workflow_id
        if kind != "workflow":
            return None
        wf = self._project_call(lambda p: p.get_workflow(ident))
        return (wf.workdir, wf.label) if wf is not None else None

    def open_electronic(self, workdir: Path, name: str, step: str | None = None) -> None:
        """The band and DOS document of the workflow in ``workdir`` (read in the background;
        an open one is shown again). ``step`` says which calculation of a custom flow."""

        def show_again(calculation: str | None = None) -> bool:
            for doc in self.electronic_documents():
                if doc.workdir == workdir and calculation in (None, doc.data.calculation):
                    self.documents.setCurrentWidget(doc)
                    return True
            return False

        if step is None and show_again():
            return

        def shown(data: ElectronicData) -> None:
            if step is not None and not data.empty and show_again(data.calculation):
                return
            if data.empty:
                why = data.notes[0] if data.notes else "no bands, DOS or PDOS step"
                self.statusBar().showMessage(f"{name}: nothing to plot yet ({why})", 15000)
                return
            doc = ElectronicDocument(data, workdir, self)
            doc.status_message.connect(lambda text: self.statusBar().showMessage(text, 10000))
            title = f"{name} · {data.calculation}" if data.calculation else name
            index = self.documents.addTab(doc, tab_label(f"Bands & DOS: {title}"))
            self.documents.setTabToolTip(index, str(workdir))
            self.documents.setCurrentIndex(index)

        def failed(exc: BaseException) -> None:
            self.statusBar().showMessage(f"{name}: {exc}", 15000)

        run_in_background(lambda: load_electronic(workdir, name, step), shown, failed, self)

    def results_documents(self) -> list[ResultsDocument]:
        return [
            w
            for i in range(self.documents.count())
            if isinstance(w := self.documents.widget(i), ResultsDocument)
        ]

    def open_results(self, source: ResultsSource) -> ResultsDocument:
        """The results tab of a calculation (one per calculation or work directory)."""
        for doc in self.results_documents():
            same = doc.source.project_calc == source.project_calc
            if same and (source.project_calc is not None or doc.source.workdir == source.workdir):
                self.documents.setCurrentWidget(doc)
                return doc
        doc = ResultsDocument(source, self)
        doc.open_structure_requested.connect(self._open_result_structure)
        doc.new_calculation_requested.connect(
            lambda structure, d=doc: self._new_calculation_for(structure, d)
        )
        doc.continue_requested.connect(self.continue_relaxation)
        doc.export_requested.connect(self.export_results)
        index = self.documents.addTab(doc, tab_label(f"Results: {source.name}"))
        self.documents.setTabToolTip(index, str(source.workdir))
        self.documents.setCurrentIndex(index)
        return doc

    def project_results_source(self, calc_id: str) -> ResultsSource | None:
        """A project calculation with results, ready for :meth:`open_results`."""

        def build(p: Project) -> ResultsSource | None:
            record = p.get_calculation(calc_id)
            if record.results is None:
                return None
            final_id = record.results.get("final_structure_id")
            spec = (record.job or {}).get("spec")
            return ResultsSource(
                name=record.label,
                status=STATUS_TEXT.get(record.status, record.status),
                data=record.results,
                workdir=record.workdir,
                input_structure=p.get_structure(record.structure_id),
                final_structure=p.get_structure(final_id) if final_id else None,
                input=p.calculation_input(calc_id),
                project_calc=(p.root, calc_id),
                spec=spec_from_dict(spec) if spec else None,
            )

        return self._project_call(build)

    def open_job_results(self, job: Job) -> ResultsDocument | None:
        """Results of a finished job: its project calculation, or the job itself (session)."""
        project = self.project
        if (
            job.project_calc is not None
            and project is not None
            and job.project_calc[0] == project.root
        ):
            source = self.project_results_source(job.project_calc[1])
            return self.open_results(source) if source is not None else None
        if job.run is None or job.calc is None:
            return None
        calc = job.calc
        data = results_to_dict(job.run, job.results, job.diagnoses)
        return self.open_results(
            ResultsSource(
                name=job.name,
                status=JOB_STATUS_TEXT[job.status],
                data=data,
                workdir=job.workdir,
                input_structure=calc.structure,
                final_structure=job.results.structure if job.results is not None else None,
                input=calc.to_dict(md5=lambda info: info.md5 or ""),
                calc=calc,
                spec=job.spec,
            )
        )

    def _calculation_of(self, source: ResultsSource) -> PwCalculation | None:
        """The calculation behind a results document (loaded from the project on demand)."""
        if source.calc is not None:
            return source.calc
        if source.project_calc is None or self.project is None:
            return None
        root, calc_id = source.project_calc
        if root != self.project.root:
            return None
        library = self.pseudo_library()
        calc = self._project_call(lambda p: p.load_calculation(calc_id, library))
        if calc is not None:
            source.calc = calc
        return calc

    def _open_result_structure(self, structure: Structure) -> None:
        if self.project is not None and self.project.has_structure(structure.id):
            self.open_project_structure(structure.id)
        else:
            self.open_structure(structure, "calculation result")

    def _new_calculation_for(self, structure: Structure, doc: ResultsDocument) -> None:
        """The setup dialog for ``structure`` (usually the relaxed one), with ``doc``'s
        calculation's settings."""
        settings = self._calculation_of(doc.source)
        self._open_result_structure(structure)
        if self.current_structure() is not None:
            self.new_calculation(settings=settings, source=doc.source.name, spec=doc.source.spec)

    def continue_relaxation(self, doc: ResultsDocument) -> Job | None:
        """Run the relaxation again from its last geometry, as a new calculation."""
        calc = self._calculation_of(doc.source)
        geometry = doc.continuation_geometry()
        if calc is None or geometry is None:
            QMessageBox.warning(
                self,
                "Cannot continue",
                f"The input of {doc.source.name} could not be loaded"
                if calc is None
                else f"{doc.source.name} has no geometry to continue from.",
            )
            return None
        try:
            new = continue_relaxation(calc, geometry)
        except PwguiError as exc:
            QMessageBox.warning(self, "Cannot continue", str(exc))
            return None
        name = doc.source.name.removesuffix(" (continued)") + " (continued)"
        spec = doc.source.spec or RunSpec(nprocs=self.config.default_nprocs)
        log.info("Continuing %s from its last geometry", doc.source.name)
        return self.submit_job(new, spec, name)

    def export_results(self, doc: ResultsDocument) -> None:
        calc = self._calculation_of(doc.source)
        if calc is None:
            QMessageBox.warning(
                self, "Cannot export", f"The input of {doc.source.name} could not be loaded."
            )
            return
        chosen = ask_export_directory(self)
        if chosen is None:
            return
        spec = doc.source.spec or RunSpec(nprocs=self.config.default_nprocs)
        export_in_background(self, calc, chosen[0], spec, self.config, overwrite=chosen[1])

    def close_tab(self, index: int, ask: bool = True) -> bool:
        """Close a tab; an edited structure of a project asks first (False: kept open)."""
        widget = self.documents.widget(index)
        if ask and isinstance(widget, StructureDocument) and not self._keep_edits([widget]):
            return False
        if ask and isinstance(widget, FlowDocument) and not self._keep_flows([widget]):
            return False
        self.documents.removeTab(index)
        if isinstance(widget, StructureDocument) and self.project is None:
            self.explorer.remove_structure(widget.doc_id)
        if isinstance(
            widget,
            (
                StructureDocument,
                MonitorDocument,
                ResultsDocument,
                VolumeDocument,
                WannierDocument,
                ExcitonDocument,
                FermiDocument,
                PhononDocument,
                VibrationDocument,
                NebDocument,
                ConductivityDocument,
                TrajectoryDocument,
            ),
        ):
            widget.dispose()
        if isinstance(widget, StructureDocument | FlowDocument):
            self.undo_group.removeStack(widget.undo_stack)
        if widget is not None:
            widget.deleteLater()
        return True

    # ------------------------------------------------------------------ structure edits
    def _project_documents(self) -> list[StructureDocument]:
        """Structure documents with edits not yet saved to the open project."""
        if self.project is None:
            return []
        return [doc for doc in self.structure_documents() if doc.modified]

    def tab_title(self, widget: QWidget) -> str:
        """The title a document's tab shows."""
        return self.documents.tabText(self.documents.indexOf(widget)).replace("&&", "&")

    def _on_structure_edited(self, doc: StructureDocument) -> None:
        s = doc.structure
        label = s.label or s.formula
        index = self.documents.indexOf(doc)
        if index >= 0:
            mark = " *" if doc.modified and self.project is not None else ""
            self.documents.setTabText(index, tab_label(label + mark))
        if doc is self.current_structure():
            self.properties.show_structure(s)
            self._update_save_action()

    def _update_save_action(self) -> None:
        doc = self.current_structure()
        self.act_save_structure.setEnabled(
            self.project is not None and doc is not None and doc.modified
        )
        self.act_save_structure.setToolTip(
            "Open a project to keep edited structures"
            if self.project is None
            else "Keep the edited structure in the project, as a child of the one it came from"
        )

    def save_current_structure(self) -> None:
        doc = self.current_structure()
        if doc is not None:
            self.save_structure(doc)

    def save_structure(self, doc: StructureDocument) -> bool:
        """Store the document's edited structure in the project as one child of the version it
        was opened from (or last saved), with the edits listed in its provenance."""
        if self.project is None or not doc.modified:
            return self.project is not None
        version = doc.version_to_save()
        if self._project_call(lambda p: p.add_structure(version)) is None:
            return False
        doc.mark_saved(version)
        self.refresh_project()
        log.info("Saved %s to the project (%s)", version.label or version.formula, version.id[:12])
        return True

    def _keep_edits(self, docs: Sequence[StructureDocument]) -> bool:
        """Before edited project structures go away: save them, discard them, or cancel
        (False)."""
        docs = [d for d in docs if d.modified and self.project is not None]
        if not docs:
            return True
        choice = self.ask_save_structures(docs)
        if choice == "cancel":
            return False
        if choice == "save":
            return all(self.save_structure(doc) for doc in docs)
        return True

    def ask_save_structures(
        self, docs: Sequence[StructureDocument]
    ) -> Literal["save", "discard", "cancel"]:
        names = ", ".join(d.structure.label or d.structure.formula for d in docs)
        n = len(docs)
        box = QMessageBox(
            QMessageBox.Icon.Question,
            "Unsaved structure edits",
            f"{'These structures have' if n > 1 else 'This structure has'} edits that are not in "
            f"the project yet: {names}.\n\nSave them as new structures in the project?",
        )
        box.setParent(self, box.windowFlags())
        save = box.addButton(QMessageBox.StandardButton.Save)
        discard = box.addButton(QMessageBox.StandardButton.Discard)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(save)
        box.exec()
        clicked = box.clickedButton()
        return "save" if clicked is save else "discard" if clicked is discard else "cancel"

    def close_current_tab(self) -> None:
        if self.documents.count():
            self.close_tab(self.documents.currentIndex())

    def _on_current_document_changed(self, _index: int) -> None:
        doc = self.current_structure()
        self.properties.show_structure(doc.structure if doc else None)
        shown = self.documents.currentWidget()
        stack = shown.undo_stack if isinstance(shown, StructureDocument | FlowDocument) else None
        self.undo_group.setActiveStack(stack)  # type: ignore[arg-type]
        self._update_save_action()
        self.act_new_calc.setEnabled(doc is not None)
        self.act_run.setEnabled(doc is not None)
        self.act_export.setEnabled(doc is not None)
        self._update_build_actions(doc is not None)

    # ================================================================== commands
    def import_structure(self, path: str | Path | None = None) -> StructureDocument | None:
        if path is None:
            chosen, _ = QFileDialog.getOpenFileName(self, "Import structure", "", STRUCTURE_FILTERS)
            if not chosen:
                return None
            path = chosen
        path = Path(path)
        try:
            try:
                structure = read_structure(path)
            except MissingCellError:
                answer = QMessageBox.question(
                    self,
                    "No unit cell",
                    f"{path.name} has no unit cell (a molecule?). Quantum ESPRESSO always needs "
                    f"one.\n\nPut it in a box with {DEFAULT_VACUUM:g} Å of vacuum on each side?",
                )
                if answer != QMessageBox.StandardButton.Yes:
                    return None
                structure = read_structure(path, vacuum=DEFAULT_VACUUM)
        except StructureError as exc:
            log.error("Could not read %s: %s", path, exc)
            QMessageBox.warning(
                self,
                "Import failed",
                f"{exc}\n\nCheck the file format, or pick it explicitly in the file dialog filter.",
            )
            return None
        return self.open_structure(structure, str(path))

    def import_pw_input(self, path: str | Path | None = None) -> None:
        """Read a pw.x input in the background, then open its structure and the setup dialog
        with its settings."""
        if path is None:
            chosen, _ = QFileDialog.getOpenFileName(
                self, "Import pw.x input", "", "pw.x inputs (*.in *.pwi *.inp);;All files (*)"
            )
            if not chosen:
                return
            path = chosen
        path = Path(path)
        library = self.pseudo_library()
        self.statusBar().showMessage(f"Reading {path.name}…")
        run_in_background(
            lambda: read_pw_input(path, library),
            lambda result: self._open_imported(result[0], path.name, result[1], None),
            lambda exc: self._import_failed(path, exc),
            self,
        )

    def import_deck(self, path: str | Path | None = None) -> None:
        """Open a deck written by Export Input Deck (its own pseudopotentials, checked by md5)."""
        if path is None:
            chosen = QFileDialog.getExistingDirectory(self, "Import input deck")
            if not chosen:
                return
            path = chosen
        deck = Path(path)
        self.statusBar().showMessage(f"Reading the deck {deck.name}…")
        run_in_background(
            lambda: load_deck(deck),
            lambda result: self._open_imported(result[0], f"the deck {deck.name}", [], result[1]),
            lambda exc: self._import_failed(deck, exc),
            self,
        )

    def _open_imported(
        self, calc: PwCalculation, source: str, notes: Sequence[str], spec: RunSpec | None
    ) -> None:
        self.statusBar().clearMessage()
        self.open_structure(calc.structure, source)
        self.new_calculation(settings=calc, source=source, notes=notes, spec=spec)

    def _import_failed(self, path: Path, exc: BaseException) -> None:
        self.statusBar().clearMessage()
        log.error("Could not import %s: %s", path, exc)
        if not isinstance(exc, PwguiError):
            raise exc
        QMessageBox.warning(self, "Import failed", str(exc))

    def clone_calculation(self, calc_id: str) -> None:
        """A new calculation of the same structure, set up like ``calc_id`` (Clone Settings)."""
        record = self._project_call(lambda p: p.get_calculation(calc_id))
        if record is None:
            return
        library = self.pseudo_library()
        calc = self._project_call(lambda p: p.load_calculation(calc_id, library))
        if calc is None:
            return
        self.open_project_structure(record.structure_id)
        job_spec = (record.job or {}).get("spec")
        self.new_calculation(
            settings=calc,
            source=record.label,
            spec=spec_from_dict(job_spec) if job_spec else None,
        )

    def open_example(self, name: str) -> StructureDocument:
        return self.open_structure(example(name), "built-in example")

    def new_calculation(
        self,
        run_page: bool = False,
        export: bool = False,
        settings: PwCalculation | None = None,
        source: str = "",
        notes: Sequence[str] = (),
        spec: RunSpec | None = None,
        properties: Sequence[str] = (),
        revise: Callable[[CalcOptions], CalcOptions] | None = None,
        calculation_type: str = "",
    ) -> None:
        """Open the calculation setup for the active structure; ``run_page`` starts on Resources
        with Run focused (F5), ``export`` with Export Deck focused (Ctrl+E). ``settings`` starts
        from an existing calculation (named by ``source``; ``notes`` say what was left out).
        ``properties`` are ticked, and the dialog starts on its Properties section.
        ``revise`` changes the options shown (e.g. a study's suggested values), and
        ``calculation_type`` picks a type (e.g. "convergence")."""
        doc = self.current_structure()
        if doc is None:
            QMessageBox.information(self, "No structure", "Open or import a structure first.")
            return
        dialog = CalculationSetupDialog(
            doc.structure,
            self.config,
            self,
            qe_version=self._qe_version_text(),
            library=self.pseudo_library(),
        )
        if settings is not None:
            dialog.set_calculation(settings, source, notes)
        if revise is not None:
            dialog.set_options(revise(dialog.options()))
        dialog.pseudos_requested.connect(lambda: self.open_pseudo_library(dialog))
        dialog.help_requested.connect(partial(self.open_help, SETUP))
        dialog.add_final_structures(self._final_candidates(doc))
        if calculation_type:
            dialog.set_calculation_type(calculation_type)
        if spec is not None:
            dialog.set_run_spec(spec)
        if properties:
            dialog.show_properties(properties)
        if export:
            dialog.show_export()
        elif run_page:
            dialog.show_run_page()
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.run_request is not None:
            calc, spec = dialog.run_request
            if self.project is not None and doc.structure.id == calc.structure.id:
                self.save_structure(doc)  # the run's structure joins the project as an edit
            name = doc.structure.label or doc.structure.formula
            cluster, nodes = dialog.run_cluster, dialog.run_nodes
            if dialog.workflow_request is not None:
                self.submit_workflow(dialog.workflow_request, spec, name, cluster, nodes)
            else:
                self.submit_job(calc, spec, name, cluster, nodes)

    def new_batch(self) -> None:
        """Queue one setup for several structures: those open and those of the project."""
        self._choose_batch(None)

    def _choose_batch(self, flow: Flow | None) -> None:
        found = {d.structure.id: d.structure for d in self.structure_documents()}
        if self.project is not None:
            stored = self._project_call(
                lambda p: [p.get_structure(r.id) for r in p.list_structures()]
            )
            found = {**{s.id: s for s in stored or []}, **found}
        doc = self.current_structure()
        if doc is None and len(self.structure_documents()) == 1:
            doc = self.structure_documents()[0]
        dialog = BatchDialog(
            list(found.values()),
            [doc.structure.id] if doc is not None else [],
            self.config,
            self.pseudo_library(),
            self,
            qe_version=self._qe_version_text(),
            flow=flow,
        )
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.plan is not None:
            self.queue_batch(
                dialog.plan, dialog.run_spec, dialog.batch_name(), dialog.cluster, dialog.nodes
            )

    def queue_batch(
        self,
        plan: BatchPlan,
        spec: RunSpec,
        name: str,
        cluster: ClusterProfile | None = None,
        nodes: int | None = None,
    ) -> list[Job]:
        """Queue the plan's runs as independent jobs, recorded as a batch in the project."""
        jobs = []
        for item in plan.runnable:
            if item.workflow is not None:
                jobs.append(self.submit_workflow(item.workflow, spec, item.label, cluster, nodes))
            elif item.calculation is not None:
                jobs.append(self.submit_job(item.calculation, spec, item.label, cluster, nodes))
        calcs = [j.project_calc[1] for j in jobs if j.project_calc is not None]
        workflows = [j.project_workflow[1] for j in jobs if j.project_workflow is not None]
        if len(jobs) > 1 and (calcs or workflows):  # one run is no batch
            self._project_call(lambda p: p.add_batch(name, calcs, workflows))
        self.statusBar().showMessage(f"{name}: {len(jobs)} runs queued", 8000)
        return jobs

    # ------------------------------------------------------------------ custom workflows
    def flow_documents(self) -> list[FlowDocument]:
        return [
            w
            for i in range(self.documents.count())
            if isinstance(w := self.documents.widget(i), FlowDocument)
        ]

    def _fill_flow_menu(self) -> None:
        menu = self.flow_menu
        menu.clear()
        menu.addAction("&New Workflow", self.new_flow)
        menu.addAction("&Open File…", self.open_flow_file)
        saved, problems = saved_flows()
        for title, flows in (("Saved", saved), ("Examples", list(FLOW_EXAMPLES))):
            if flows:
                menu.addSection(title)
            for flow in flows:
                path = flows_dir() / f"{flow.name}.json" if title == "Saved" else None
                action = menu.addAction(
                    flow.name.replace("&", "&&"), partial(self.open_flow, flow, path)
                )
                action.setToolTip(flow.description)
        for problem in problems:
            log.warning("Saved workflow left out: %s", problem)

    def new_flow(self) -> FlowDocument:
        return self.open_flow(Flow("my-workflow", ()))

    def open_flow_file(self) -> FlowDocument | None:
        chosen, _ = QFileDialog.getOpenFileName(self, "Open Workflow", "", "Workflows (*.json)")
        if not chosen:
            return None
        try:
            return self.open_flow(read_flow(Path(chosen)))
        except PwguiError as exc:
            QMessageBox.warning(self, "Cannot open the workflow", str(exc))
            return None

    def open_flow(self, flow: Flow, path: Path | None = None) -> FlowDocument:
        """Edit a flow; one that is kept in ``path`` has one document."""
        for doc in self.flow_documents():
            if path is not None and doc.path == path:
                self.documents.setCurrentWidget(doc)
                return doc
        doc = FlowDocument(flow, path, self)
        self.undo_group.addStack(doc.undo_stack)
        doc.changed.connect(lambda: self._on_flow_changed(doc))
        doc.save_requested.connect(lambda: self.save_flow_document(doc))
        doc.export_requested.connect(lambda: self.export_flow(doc))
        doc.run_requested.connect(lambda: self._choose_batch(doc.flow))
        self.documents.addTab(doc, "")
        self._on_flow_changed(doc)
        self.documents.setCurrentWidget(doc)
        return doc

    def _on_flow_changed(self, doc: FlowDocument) -> None:
        index = self.documents.indexOf(doc)
        if index >= 0:
            mark = " *" if doc.modified else ""
            self.documents.setTabText(index, tab_label(f"Workflow: {doc.flow.name}{mark}"))

    def ask_overwrite_flow(self, name: str) -> bool:
        """Confirm replacing another saved workflow (tests patch this)."""
        answer = QMessageBox.question(
            self,
            "Save Workflow",
            f"There is already a workflow named {name!r}. Replace it?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        return answer == QMessageBox.StandardButton.Yes

    def save_flow_document(self, doc: FlowDocument) -> bool:
        """Keep the document's flow under its name; False if it was not saved."""
        path = flows_dir() / f"{doc.flow.name}.json"
        try:
            require(doc.flow)
            if path != doc.path and path.exists() and not self.ask_overwrite_flow(doc.flow.name):
                return False
            doc.mark_saved(save_flow(doc.flow, overwrite=True))
        except (PwguiError, OSError) as exc:
            QMessageBox.warning(self, "Workflow not saved", str(exc))
            return False
        self.statusBar().showMessage(f"Saved {path}", 8000)
        return True

    def export_flow(self, doc: FlowDocument) -> None:
        chosen, _ = QFileDialog.getSaveFileName(
            self, "Export Workflow", f"{doc.flow.name}.json", "Workflows (*.json)"
        )
        if not chosen:
            return
        try:
            write_flow(doc.flow, Path(chosen))
        except OSError as exc:
            QMessageBox.warning(self, "Workflow not written", str(exc))
            return
        self.statusBar().showMessage(f"Wrote {chosen}", 8000)

    def ask_save_flows(self, docs: Sequence[FlowDocument]) -> Literal["save", "discard", "cancel"]:
        names = ", ".join(d.flow.name for d in docs)
        answer = QMessageBox.question(
            self,
            "Unsaved workflows",
            f"These workflows have changes that are not saved: {names}.\n\nSave them?",
            QMessageBox.StandardButton.Save
            | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Save,
        )
        if answer == QMessageBox.StandardButton.Save:
            return "save"
        return "discard" if answer == QMessageBox.StandardButton.Discard else "cancel"

    def _keep_flows(self, docs: Sequence[FlowDocument]) -> bool:
        """Before changed workflows go away: save them, discard them, or cancel (False)."""
        docs = [d for d in docs if d.modified]
        if not docs:
            return True
        choice = self.ask_save_flows(docs)
        if choice == "save":
            return all(self.save_flow_document(d) for d in docs)
        return choice == "discard"

    def _final_candidates(self, doc: StructureDocument) -> list[tuple[str, Structure]]:
        """Structures that can be the other end of a path from ``doc``: the same atoms and cell
        elsewhere, in open documents and in the project."""
        first = doc.structure
        found = {d.structure.id: d.structure for d in self.structure_documents() if d is not doc}
        if self.project is not None:
            same = [
                r.id
                for r in self._project_call(lambda p: p.list_structures()) or []
                if r.formula == first.formula and r.nat == first.nat and r.id not in found
            ]
            for sid in reversed(same[-MAX_FINALS:]):
                structure = self._project_call(partial(Project.get_structure, structure_id=sid))
                if structure is not None:
                    found[sid] = structure
        out = []
        for sid, s in found.items():
            try:
                match_final(first, s)
            except StructureError:
                continue
            if sid != first.id:
                out.append((s.label or s.formula, s))
        return out

    def submit_workflow(
        self,
        workflow: Workflow,
        spec: RunSpec,
        name: str,
        cluster: ClusterProfile | None = None,
        nodes: int | None = None,
    ) -> Job:
        """Queue a workflow. With a project it becomes a project workflow (one calculation per
        step), run in ``calcs/<uuid>/``; otherwise it runs in the runs directory."""
        self.job_manager.config = self.config
        project = self.project
        if project is not None:
            library = self._pseudo_library

            def add(p: Project) -> str:
                new_id = p.add_workflow(workflow, name, md5=library.md5 if library else None)
                p.mark_workflow_submitted(new_id, spec, "queued")
                return new_id

            wf_id = self._project_call(add)
            if wf_id is not None:
                job = self.job_manager.submit_workflow(
                    workflow,
                    spec,
                    name,
                    project.workflow_dir(wf_id),
                    (project.root, wf_id),
                    cluster,
                    nodes,
                )
                self.refresh_project()
                self._show_job(job, name)
                return job
        job = self.job_manager.submit_workflow(workflow, spec, name, cluster=cluster, nodes=nodes)
        self._show_job(job, name)
        return job

    def submit_job(
        self,
        calc: PwCalculation,
        spec: RunSpec,
        name: str,
        cluster: ClusterProfile | None = None,
        nodes: int | None = None,
    ) -> Job:
        """Queue a pw.x run. With a project it becomes a project calculation, run in
        ``calcs/<uuid>/``; otherwise it runs in the runs directory."""
        self.job_manager.config = self.config
        project = self.project
        if project is not None:
            library = self._pseudo_library

            def add(p: Project) -> str:
                new_id = p.add_calculation(calc, name, md5=library.md5 if library else None)
                p.mark_submitted(new_id, spec, "queued")
                return new_id

            calc_id = self._project_call(add)
            if calc_id is not None:
                job = self.job_manager.submit(
                    calc,
                    spec,
                    name,
                    project.calc_dir(calc_id),
                    (project.root, calc_id),
                    cluster,
                    nodes,
                )
                self.refresh_project()
                self._show_job(job, name)
                return job
        job = self.job_manager.submit(calc, spec, name, cluster=cluster, nodes=nodes)
        self._show_job(job, name)
        return job

    def _show_job(self, job: Job, name: str) -> None:
        self.jobs_dock.show()
        self.jobs_dock.raise_()
        self.statusBar().showMessage(f"Job {job.id} ({name}) queued", 5000)

    # ================================================================== projects
    def new_project(self, path: str | Path | None = None) -> Project | None:
        """Create a project. Structures open in the session join it; another project's
        documents are closed first."""
        if not self._keep_edits(self._project_documents()):
            return None
        if path is None:
            chosen, _ = QFileDialog.getSaveFileName(
                self, "New Project", str(Path.home() / "Untitled.pwgui"), PROJECT_FILTER
            )
            if not chosen:
                return None
            path = chosen
        try:
            project = Project.create(path)
        except PwguiError as exc:
            QMessageBox.warning(self, "Cannot create project", str(exc))
            return None
        self.set_project(project)
        return project

    def open_project(self, path: str | Path | None = None) -> Project | None:
        if not self._keep_edits(self._project_documents()):
            return None
        if path is None:
            chosen = QFileDialog.getExistingDirectory(
                self, "Open Project (.pwgui directory)", str(Path.home())
            )
            if not chosen:
                return None
            path = chosen
        try:
            project = Project.open(path)
        except PwguiError as exc:
            QMessageBox.warning(
                self, "Cannot open project", f"{exc}\n\nChoose the directory ending in .pwgui."
            )
            return None
        self.set_project(project)
        return project

    def set_project(self, project: Project) -> None:
        had_project = self.project is not None
        self.close_project()
        self.project = project
        if had_project:  # documents of another project don't leak into this one
            for index in reversed(range(self.documents.count())):
                if isinstance(self.documents.widget(index), StructureDocument):
                    self.close_tab(index, ask=False)  # asked before the project was left
        else:
            adopted = [(doc, doc.version_to_save()) for doc in self.structure_documents()]
            if self._project_call(lambda p: [p.add_structure(v) for _d, v in adopted]):
                for doc, version in adopted:
                    doc.mark_saved(version)
        self.refresh_project()
        self.act_close_project.setEnabled(True)
        self.settings.add_recent_project(project.root)
        log.info("Project %s opened (%s)", project.name, project.root)
        self._resume_project_jobs()

    def _resume_project_jobs(self) -> None:
        """Pick up the project's runs: running ones are attached (or recorded if they finished
        while PWGui was closed) and queued ones go back into the queue."""
        project = self.project
        if project is None:
            return
        root = project.root
        self._resume_project_workflows(project)
        followed = {j.project_calc for j in self.job_manager.active() if j.project_calc}
        active = self._project_call(lambda p: p.active_calculations()) or []
        active = [r for r in active if (root, r.id) not in followed]
        if not active:
            return
        pbcs = self._project_call(
            lambda p: {r.id: p.get_structure(r.structure_id).pbc for r in active}
        )
        if pbcs is None:
            return
        running = [r for r in active if r.status == "running"]
        for record in (r for r in active if r.status == "queued"):
            self._requeue(project, record)

        def check() -> list[tuple[CalculationRecord, LocalJob | None, RunOutcome | None]]:
            return [(r, *check_job(r.workdir, pbcs[r.id])) for r in running]

        def done(found: list[tuple[CalculationRecord, LocalJob | None, RunOutcome | None]]) -> None:
            current = self.project if self.project and self.project.root == root else None
            try:
                target = current or Project.open(root)
            except PwguiError as exc:
                log.error("Cannot update project %s: %s", root, exc)
                return
            try:
                for record, local, outcome in found:
                    if local is None:
                        target.record_lost(record.id)
                        log.warning("Calculation %s: its run was lost", record.label)
                    elif outcome is not None:
                        target.record_result(
                            record.id, outcome.run, outcome.results, outcome.diagnoses
                        )
                        log.info("Calculation %s finished while PWGui was closed", record.label)
                    else:
                        spec = spec_from_dict((record.job or {}).get("spec", {}))
                        self.job_manager.adopt(
                            local, record.label, pbcs[record.id], (root, record.id), spec
                        )
            except (PwguiError, OSError, sqlite3.Error) as exc:
                log.error("Cannot update project %s: %s", root, exc)
            finally:
                if current is None:
                    target.close()
            if current is not None:
                self.refresh_project()
            if any(local is not None and outcome is None for _, local, outcome in found):
                self.jobs_dock.show()

        if running:
            run_in_background(
                check, done, lambda exc: log.error("Cannot check jobs: %s", exc), self
            )

    def _resume_project_workflows(self, project: Project) -> None:
        """Workflows of the project: running ones are attached (their finished steps are
        recorded first) and queued ones go back into the queue."""
        root = project.root
        followed = {j.project_workflow for j in self.job_manager.active() if j.project_workflow}
        records = self._project_call(lambda p: p.active_workflows()) or []
        records = [r for r in records if (root, r.id) not in followed]
        if not records:
            return
        known = self._project_call(
            lambda p: {
                r.id: (p.get_structure(r.structure_id).pbc, p.recorded_steps(r.id)) for r in records
            }
        )
        if known is None:
            return
        for record in (r for r in records if r.status == "queued"):
            self._requeue_workflow(project, record)
        running = [r for r in records if r.status != "queued"]
        Found = tuple[WorkflowRecord, WorkflowJob | None, WorkflowCheck | None]

        def check() -> list[Found]:
            return [
                (r, *check_workflow(r.workdir, known[r.id][0], known[r.id][1])) for r in running
            ]

        def done(found: list[Found]) -> None:
            current = self.project if self.project and self.project.root == root else None
            try:
                target = current or Project.open(root)
            except PwguiError as exc:
                log.error("Cannot update project %s: %s", root, exc)
                return
            try:
                for record, local, result in found:
                    if local is None or result is None:
                        target.record_workflow_lost(record.id)
                        log.warning("Workflow %s: its run was lost", record.label)
                        continue
                    target.record_workflow(record.id, result)
                    if local.finished:
                        log.info("Workflow %s finished while PWGui was closed", record.label)
                    else:
                        spec = spec_from_dict((record.job or {}).get("spec", {}))
                        self.job_manager.adopt_workflow(
                            local,
                            record.label,
                            known[record.id][0],
                            (root, record.id),
                            spec,
                            known[record.id][1] | set(result.outcomes),
                        )
                        self.jobs_dock.show()
            except (PwguiError, OSError, sqlite3.Error) as exc:
                log.error("Cannot update project %s: %s", root, exc)
            finally:
                if current is None:
                    target.close()
            if current is not None:
                self.refresh_project()

        if running:
            run_in_background(
                check, done, lambda exc: log.error("Cannot check workflows: %s", exc), self
            )

    def resume_job(self, job: Job) -> None:
        """Continue a stopped workflow of the Jobs panel."""
        if job.local is not None:
            self._resume_workflow(job.local, job.name, job.pbc, job.project_workflow)

    def retry_job(self, job: Job) -> None:
        """Change the settings of a stopped workflow of the Jobs panel and run it again."""
        if job.local is not None:
            self._retry_workflow(job.local, job.name, job.pbc, job.project_workflow)

    def resume_project_workflow(self, workflow_id: str) -> None:
        """Continue a stopped workflow of the open project."""
        self._with_project_workflow(workflow_id, self._resume_workflow)

    def retry_project_workflow(self, workflow_id: str) -> None:
        """Change the settings of a stopped workflow of the open project and run it again."""
        self._with_project_workflow(workflow_id, self._retry_workflow)

    def _with_project_workflow(
        self,
        workflow_id: str,
        action: Callable[[LocalJob, str, tuple[bool, bool, bool], tuple[Path, str] | None], None],
    ) -> None:
        project = self.project
        wf = self._project_call(lambda p: p.get_workflow(workflow_id))
        if project is None or wf is None:
            return
        pbc = project.get_structure(wf.structure_id).pbc
        try:
            local = attach_workflow(wf.workdir)
        except PwguiError as exc:
            self._resume_failed(wf.label, exc)
            return
        if local is None:
            self.statusBar().showMessage(f"{wf.label}: no run in {wf.workdir}", 15000)
            return
        action(local, wf.label, pbc, (project.root, workflow_id))

    def _resume_workflow(
        self,
        local: LocalJob,
        name: str,
        pbc: tuple[bool, bool, bool],
        project_workflow: tuple[Path, str] | None,
    ) -> None:
        if local.workdir in self._resuming:
            return
        self._resuming.add(local.workdir)
        config = self.config

        def resumed(job: WorkflowJob) -> None:
            kept = {n for n, s in job.step_states().items() if s == "done"}
            self._follow_again(job, name, pbc, project_workflow, kept)

        def failed(exc: BaseException) -> None:
            self._resuming.discard(local.workdir)
            self._resume_failed(name, exc)

        run_in_background(lambda: resume_job(local, config), resumed, failed, self)

    def _follow_again(
        self,
        job: WorkflowJob,
        name: str,
        pbc: tuple[bool, bool, bool],
        project_workflow: tuple[Path, str] | None,
        kept: Collection[str],
        changed: tuple[Workflow, RetryPlan] | None = None,
    ) -> None:
        """Record and follow a workflow that runs again; ``kept`` steps keep their results."""
        self._resuming.discard(job.workdir)
        spec = spec_from_dict(job.info())
        known: set[str] = set()
        if project_workflow is not None:
            root, workflow_id = project_workflow
            if self.project is not None and self.project.root == root:

                def mark(p: Project) -> set[str]:
                    if changed is not None:
                        p.record_retry(workflow_id, changed[0], changed[1].record())
                    p.mark_workflow_submitted(workflow_id, spec, "running", keep=kept)
                    return p.recorded_steps(workflow_id)

                known = self._project_call(mark) or set()
        followed = self.job_manager.adopt_workflow(job, name, pbc, project_workflow, spec, known)
        self.refresh_project()
        self._show_job(followed, name)

    def _retry_workflow(
        self,
        local: LocalJob,
        name: str,
        pbc: tuple[bool, bool, bool],
        project_workflow: tuple[Path, str] | None,
    ) -> None:
        """Read a stopped workflow and why it failed, then open its settings."""
        if local.workdir in self._resuming or not isinstance(local, WorkflowJob):
            return
        self._resuming.add(local.workdir)
        self.statusBar().showMessage(f"Reading {name}…")

        def failed(exc: BaseException) -> None:
            self._resuming.discard(local.workdir)
            log.error("Cannot retry %s: %s", name, exc)
            self.statusBar().showMessage(f"{name}: cannot retry: {exc}", 15000)

        def loaded(result: tuple[Workflow, list[tuple[str, Diagnosis]]]) -> None:
            self.statusBar().clearMessage()
            workflow, found = result
            dialog = CalculationSetupDialog(
                workflow.root.structure,
                self.config,
                self,
                qe_version=workflow.root.qe_version or self._qe_version_text(),
                library=self.pseudo_library(),
            )
            try:
                dialog.set_retry(local, workflow, found)
            except PwguiError as exc:  # a custom flow, whose settings the dialog cannot show
                dialog.deleteLater()
                failed(exc)
                return
            accepted = dialog.exec() == QDialog.DialogCode.Accepted
            changed, plan = dialog.workflow_request, dialog.retry_plan
            if not accepted or changed is None or plan is None or dialog.run_request is None:
                self._resuming.discard(local.workdir)
                return
            _, spec = dialog.run_request
            config, profile, nodes = self.config, dialog.run_cluster, dialog.run_nodes
            kept = [n for n in plan.kept if n not in plan.reread]
            run_in_background(
                lambda: retry_job(local, changed, config, spec, profile, nodes),
                lambda job: self._follow_again(
                    job, name, pbc, project_workflow, kept, (changed, plan)
                ),
                failed,
                self,
            )

        run_in_background(lambda: (local.workflow(), failures(local)), loaded, failed, self)

    def _resume_failed(self, name: str, exc: BaseException) -> None:
        log.error("Cannot resume %s: %s", name, exc)
        self.statusBar().showMessage(f"{name}: cannot resume: {exc}", 15000)

    def _requeue_workflow(self, project: Project, record: WorkflowRecord) -> None:
        library = self.pseudo_library()
        try:
            workflow = project.load_workflow(record.id, library)
        except (PwguiError, OSError) as exc:
            log.error("Queued workflow %s cannot be restarted: %s", record.label, exc)
            self._project_call(lambda p: p.set_workflow_status(record.id, "failed"))
            return
        spec = spec_from_dict((record.job or {}).get("spec", {}))
        self.job_manager.config = self.config
        self.job_manager.submit_workflow(
            workflow, spec, record.label, record.workdir, (project.root, record.id)
        )
        self.jobs_dock.show()

    def _requeue(self, project: Project, record: CalculationRecord) -> None:
        library = self.pseudo_library()
        try:
            calc = project.load_calculation(record.id, library)
        except (PwguiError, OSError) as exc:
            log.error("Queued calculation %s cannot be restarted: %s", record.label, exc)
            self._project_call(lambda p: p.set_status(record.id, "failed"))
            return
        spec = spec_from_dict((record.job or {}).get("spec", {}))
        self.job_manager.config = self.config
        self.job_manager.submit(calc, spec, record.label, record.workdir, (project.root, record.id))
        self.jobs_dock.show()

    def close_project(self) -> None:
        if self.project is None:
            return
        for index in reversed(range(self.documents.count())):  # results need their project
            widget = self.documents.widget(index)
            if isinstance(widget, ResultsDocument) and widget.source.project_calc is not None:
                self.close_tab(index)
        log.info("Project %s closed", self.project.name)
        self.project.close()
        self.project = None
        self.explorer.show_session()
        for doc in self.structure_documents():
            label = doc.structure.label or doc.structure.formula
            self.explorer.add_structure(
                doc.doc_id, f"{label}  ·  {doc.structure.formula}", doc.source
            )
        self.act_close_project.setEnabled(False)
        self._update_project_status()

    # ------------------------------------------------------------------ recent projects
    def _fill_recent_menu(self) -> None:
        menu = self.recent_menu
        menu.clear()
        recent = self.settings.recent_projects
        for path in recent:
            missing = not (path / "project.sqlite").is_file()
            action = menu.addAction(
                f"{path.stem}{'  (missing)' if missing else ''}",
                partial(self.open_recent_project, path),
            )
            action.setToolTip(str(path))
            action.setStatusTip(str(path))
            action.setEnabled(not missing)
        if recent:
            menu.addSeparator()
        clear = menu.addAction("Clear Recent", self._clear_recent)
        clear.setEnabled(bool(recent))
        menu.setToolTipsVisible(True)

    def _clear_recent(self) -> None:
        self.settings.clear_recent_projects()
        self._fill_recent_menu()

    def open_recent_project(self, path: Path) -> Project | None:
        if not (Path(path) / "project.sqlite").is_file():
            self.settings.remove_recent_project(path)
            self.statusBar().showMessage(f"{path} no longer exists; removed from the list", 8000)
            return None
        return self.open_project(path)

    def reopen_last_project(self) -> Project | None:
        """At start (``app.main``): reopen the most recent project if the preference is on.
        Problems are logged, never shown in a dialog over the starting window."""
        if not self.settings.reopen_last_project or self.project is not None:
            return None
        recent = self.settings.recent_projects
        if not recent or not (recent[0] / "project.sqlite").is_file():
            return None
        try:
            project = Project.open(recent[0])
        except PwguiError as exc:
            log.warning("Cannot reopen project %s: %s", recent[0], exc)
            return None
        self.set_project(project)
        return project

    # ------------------------------------------------------------------ project tree actions
    def _on_project_selection(self, kind: str, ident: str) -> None:
        """The Properties panel follows the project tree's current item."""
        if self.project is None or not kind:
            return
        if kind == "calculation":
            found = self._project_call(
                lambda p: (p.get_calculation(ident), p.calculation_input(ident))
            )
            if found is not None:
                record, data = found
                control = (data.get("parameters") or {}).get("control") or {}
                self.properties.show_calculation(record, str(control.get("calculation", "scf")))
        elif kind == "workflow":
            found_wf = self._project_call(
                lambda p: p.get_structure(p.get_workflow(ident).structure_id)
            )
            if found_wf is not None:
                self.properties.show_structure(found_wf)
        else:
            structure = self._project_call(lambda p: p.get_structure(ident))
            if structure is not None:
                self.properties.show_structure(structure)

    def _update_build_actions(self, has_structure: bool) -> None:
        available = builders_available()
        for kind, action in self.build_actions.items():
            if kind in NO_PARENT_BUILDERS:
                continue
            needs = kind in ("slab", "adsorbate")
            action.setEnabled(has_structure and (available or not needs))
            action.setToolTip(
                "Needs pymatgen: conda install -c conda-forge pymatgen"
                if needs and not available
                else "Open or select a structure first"
                if not has_structure
                else action.statusTip()
            )

    def open_database_search(self) -> DatabaseSearchDialog:
        """Show the database search (one dialog, kept with its results while the window
        lives). Its imports open as new structures (in a project, they join it)."""
        if self.search_dialog is None:
            self.search_dialog = DatabaseSearchDialog(self.config, self)
            self.search_dialog.import_requested.connect(self._import_found)
        self.search_dialog.show()
        self.search_dialog.raise_()
        self.search_dialog.activateWindow()
        return self.search_dialog

    def _import_found(self, structure: Structure, source: str) -> None:
        self.open_structure(structure, source)
        self.statusBar().showMessage(f"Imported {structure.label or structure.formula}", 5000)

    def _film_candidates(self, doc: StructureDocument) -> list[tuple[str, Structure]]:
        """Slabs and layers that can go on top of ``doc``: those open (the others first, then
        itself) and those of the project."""
        others = [d.structure for d in self.structure_documents() if d is not doc]
        found = {s.id: s for s in [*others, doc.structure]}
        if self.project is not None:
            for record in self._project_call(lambda p: p.list_structures()) or []:
                if record.id not in found:
                    s = self._project_call(partial(Project.get_structure, structure_id=record.id))
                    if s is not None:
                        found[s.id] = s
        return [(s.label or s.formula, s) for s in found.values() if is_slab(s)]

    def open_builder(self, kind: str) -> Structure | None:
        """Run a Build menu dialog on the current structure (Crystal: on nothing) and open its
        result as a new document. In a project the result joins it as a child of the current
        structure, whose unsaved edits are saved first."""
        doc = self.current_structure()
        if kind == "crystal":
            dialog: BuilderDialog = CrystalDialog(self)
        elif kind == "molecule":
            dialog = MoleculeDialog(self)
        elif kind == "pack":
            dialog = PackDialog(self.config, None if doc is None else doc.structure, self)
        elif doc is None:
            return None
        elif kind == "xtb":
            dialog = XtbDialog(self.config, doc.structure, self)
        elif kind == "interface":
            dialog = InterfaceDialog(doc.structure, self._film_candidates(doc), self)
        else:
            dialog = {
                "supercell": SupercellDialog,
                "slab": SlabDialog,
                "adsorbate": AdsorbateDialog,
                "defect": DefectDialog,
            }[kind](doc.structure, self)
        if dialog.exec() != QDialog.DialogCode.Accepted or dialog.built is None:
            return None
        built = dialog.built
        # molecules may go around the current structure or into a box of their own
        child = kind not in NO_PARENT_BUILDERS or built.provenance.get("parent") is not None
        if doc is not None and child and self.project is not None and doc.modified:
            self.save_structure(doc)
        if isinstance(dialog, InterfaceDialog):
            film = dialog.film_structure()
            if film is not None and self.project is not None:  # the result names it
                self._project_call(lambda p: p.add_structure(film))
        parent = "" if doc is None or not child else doc.structure.label or doc.structure.formula
        self.open_structure(
            built,
            f"Built ({built.provenance.get('op', kind)})" + (f" from {parent}" if parent else ""),
        )
        return built

    def new_calculation_for_structure(self, structure_id: str) -> None:
        if self.open_project_structure(structure_id) is not None:
            self.new_calculation()

    def open_work_directory(self, calc_id: str) -> None:
        record = self._project_call(lambda p: p.get_calculation(calc_id))
        if record is None:
            return
        if not record.workdir.is_dir():
            self.statusBar().showMessage(f"{record.workdir} does not exist", 8000)
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(record.workdir)))

    def ask_text(self, title: str, label: str, text: str) -> str | None:
        """Ask for a line of text (tests patch this)."""
        value, ok = QInputDialog.getText(self, title, label, text=text)
        return value if ok else None

    def rename_project_item(self, kind: str, ident: str) -> None:
        if self.project is None:
            return
        if kind == "calculation":
            record = self._project_call(lambda p: p.get_calculation(ident))
            current = record.label if record is not None else None
        elif kind == "workflow":
            wf = self._project_call(lambda p: p.get_workflow(ident))
            current = wf.label if wf is not None else None
        else:
            structure = self._project_call(lambda p: p.get_structure(ident))
            current = (structure.label or structure.formula) if structure is not None else None
        if current is None:
            return
        name = self.ask_text(f"Rename {kind.capitalize()}", "Name:", current)
        if name is None or name.strip() == current:
            return
        if kind == "calculation":
            self._project_call(lambda p: p.rename_calculation(ident, name))
        elif kind == "workflow":
            self._project_call(lambda p: p.rename_workflow(ident, name))
        else:
            self._project_call(lambda p: p.rename_structure(ident, name))
        self.refresh_project()
        self._on_project_selection(*self.explorer.current())

    def ask_delete(self, plan: DeletionPlan) -> bool:
        """Confirm a deletion (tests patch this)."""
        names = [c.label for c in plan.calculations] + [
            r.label or r.formula for r in plan.structures
        ]
        shown = ", ".join(names[:8]) + (f", and {len(names) - 8} more" if len(names) > 8 else "")
        text = f"Delete {plan.summary()} from the project?\n\n{shown}"
        if plan.kept:
            kept = "; ".join(f"{r.label or r.formula} ({why})" for r, why in plan.kept)
            text += f"\n\nKept: {kept}."
        text += "\n\nThis cannot be undone."
        answer = QMessageBox.question(
            self,
            "Delete",
            text,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        return answer == QMessageBox.StandardButton.Yes

    def delete_project_item(self, kind: str, ident: str) -> None:
        """Delete a calculation (its work directory and unused final structure), a workflow
        (with its steps) or a structure (with what derives from it), after asking."""
        if self.project is None:
            return
        ids: tuple[list[str], list[str], list[str]] = {
            "calculation": ([ident], [], []),
            "workflow": ([], [], [ident]),
        }.get(kind, ([], [ident], []))
        plan = self._project_call(lambda p: p.plan_deletion(*ids))
        if plan is None or plan.empty or not self.ask_delete(plan):
            return
        done = self._project_call(lambda p: p.delete(*ids))
        if done is None:
            return
        gone_calcs = {c.id for c in done.calculations}
        gone_structures = {r.id for r in done.structures}
        gone_workflows = {(self.project.root, w.id) for w in done.workflows}
        gone_workdirs = {w.workdir for w in done.workflows}
        for index in reversed(range(self.documents.count())):
            widget = self.documents.widget(index)
            if isinstance(widget, MonitorDocument):
                if widget.job.project_workflow in gone_workflows:
                    self.close_tab(index)
            elif isinstance(widget, (ElectronicDocument, VolumeDocument, *STUDY_DOCUMENTS)):
                if widget.workdir in gone_workdirs:
                    self.close_tab(index)
            elif isinstance(widget, ResultsDocument):
                project_calc = widget.source.project_calc
                if project_calc is not None and project_calc[1] in gone_calcs:
                    self.close_tab(index)
            elif (
                isinstance(widget, StructureDocument)
                and widget.saved.id in gone_structures
                and not widget.modified
            ):
                self.close_tab(index, ask=False)
        self.refresh_project()
        self.properties.show_structure(None)
        log.info("Deleted %s from project %s", done.summary(), self.project.name)

    def refresh_project(self) -> None:
        project = self.project
        if project is None:
            return
        listing = self._project_call(
            lambda p: (p.list_structures(), p.list_calculations(), p.list_workflows())
        )
        if listing is not None:
            self.explorer.show_project(project.name, *listing)
        self._update_project_status()

    def _update_project_status(self) -> None:
        if self.project is None:
            self.explorer_dock.setWindowTitle("Project")
            self.project_label.setText("No project (session only)")
            self.project_label.setToolTip("File → New Project keeps structures and runs on disk")
            self.setWindowTitle("PWGui")
        else:
            self.explorer_dock.setWindowTitle(f"Project — {self.project.name}")
            self.project_label.setText(f"Project: {self.project.name}")
            self.project_label.setToolTip(str(self.project.root))
            self.setWindowTitle(f"{self.project.name} — PWGui")
        for doc in self.structure_documents():  # "*" marks edits only a project can keep
            self._on_structure_edited(doc)
        self._update_save_action()

    def _project_call(self, fn: Callable[[Project], _T]) -> _T | None:
        """Run a (fast, local) project-store call; report failures instead of raising."""
        if self.project is None:
            return None
        try:
            return fn(self.project)
        except (PwguiError, OSError, sqlite3.Error) as exc:
            log.error("Project %s: %s", self.project.name, exc)
            QMessageBox.warning(self, "Project error", str(exc))
            return None

    def open_project_structure(self, structure_id: str) -> StructureDocument | None:
        for doc in self.structure_documents():
            if structure_id in (doc.structure.id, doc.saved.id):
                self.documents.setCurrentWidget(doc)
                return doc
        structure = self._project_call(lambda p: p.get_structure(structure_id))
        if structure is None:
            return None
        return self.open_structure(
            structure, f"project {self.project.name if self.project else ''}"
        )

    def open_project_calculation(self, calc_id: str) -> None:
        """Show a calculation: the monitor while its job runs; otherwise its final structure (or
        its input structure) and its outcome."""
        if self.project is not None:
            key = (self.project.root, calc_id)
            job = next((j for j in self.job_manager.active() if j.project_calc == key), None)
            if job is not None and job.status == "running":
                self.open_monitor(job)
                return
            step = self._project_call(lambda p: p.get_calculation(calc_id))
            if step is not None and step.workflow_id is not None and step.status in ACTIVE:
                self.open_project_workflow(step.workflow_id)  # its workflow's monitor
                return
            if step is not None and step.workflow_id is not None and step.status == "finished":
                wf_id = step.workflow_id
                wf = self._project_call(lambda p: p.get_workflow(wf_id))
                kinds = {
                    s.get("name"): s.get("kind") for s in (wf.recipe if wf else {}).get("steps", [])
                }
                if wf is not None and (wf.recipe or {}).get("study"):
                    self.open_study(wf.workdir, wf.label)  # every step is a point of it
                    return
                if wf is not None and kinds.get(step.step) in ELECTRONIC_KINDS:
                    self.open_electronic(wf.workdir, wf.label, step.step)  # its bands and DOS
                    return
                if wf is not None and kinds.get(step.step) in VOLUME_KINDS and step.step:
                    self.open_volumetric(wf.workdir, wf.label, step.step)
                    return
        source = self.project_results_source(calc_id)
        if source is not None:
            self.open_results(source)
        record = self._project_call(lambda p: p.get_calculation(calc_id))
        if record is None:
            return
        results = record.results or {}
        if source is None:
            self.open_project_structure(record.structure_id)
        summary = results.get("summary") or STATUS_TEXT.get(record.status, record.status)
        if record.energy_ev is not None:
            summary = f"E = {record.energy_ev:.6f} eV ({summary})"
        self.statusBar().showMessage(f"{record.label}: {summary} — {record.workdir}", 15000)

    def _workflow_job(self, workflow_id: str) -> Job | None:
        """The job following a workflow of the open project, if any (running or not)."""
        if self.project is None:
            return None
        key = (self.project.root, workflow_id)
        jobs = [j for j in self.job_manager.jobs if j.project_workflow == key]
        return next((j for j in reversed(jobs) if not j.finished), jobs[-1] if jobs else None)

    def open_project_workflow(self, workflow_id: str) -> None:
        """A workflow's monitor: live while this window follows its job; otherwise read from
        its directory (in the background) to show its steps, their outcomes and output."""
        job = self._workflow_job(workflow_id)
        if job is not None and job.status != "queued":
            self.open_monitor(job)
            return
        found = self._project_call(
            lambda p: (p.get_workflow(workflow_id), p.workflow_steps(workflow_id))
        )
        if found is None:
            return
        wf, steps = found
        if wf.status in ("draft", "queued"):
            self.statusBar().showMessage(f"{wf.label}: not started yet", 8000)
            return
        for doc in self.monitor_documents():
            if doc.job.workdir == wf.workdir:
                self.documents.setCurrentWidget(doc)
                return
        messages = {s.step or s.label: _step_record_message(s) for s in steps}
        root = self.project.root if self.project is not None else None

        def shown(view: Job) -> None:
            if root is not None:
                view.project_workflow = (root, workflow_id)
            self.open_monitor(view, title=f"Workflow: {wf.label}")

        def failed(exc: BaseException) -> None:
            self.statusBar().showMessage(f"{wf.label}: {exc}", 15000)

        run_in_background(
            lambda: workflow_view(wf.workdir, wf.label, messages), shown, failed, self
        )

    def open_workflow_directory(self, workflow_id: str) -> None:
        wf = self._project_call(lambda p: p.get_workflow(workflow_id))
        if wf is None:
            return
        if not wf.workdir.is_dir():
            self.statusBar().showMessage(f"{wf.workdir} does not exist", 8000)
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(wf.workdir)))

    def open_workflow_step(self, job: Job, step: str) -> None:
        """A step of a monitored workflow: the band and DOS document for a finished bands, dos
        or projwfc step (also outside a project); otherwise its results, from the project."""
        info = next((s for s in job.step_info if s.name == step), None)
        if info is not None and info.kind == "variant" and info.state == "done":
            self.open_study(job.workdir, job.name)
            return
        if info is not None and info.state == "done" and (info.kind == "gw" or step == "gwbands"):
            self.open_gw(job.workdir, job.name)
            return
        if info is not None and info.kind == "mob" and info.state == "done":
            self.open_mobility(job.workdir, job.name)
            return
        if info is not None and info.kind in ("a2f", "eliashberg") and info.state == "done":
            self.open_supercond(job.workdir, job.name)
            return
        if info is not None and info.kind in ("bse", "excitons") and info.state == "done":
            self.open_bse(job.workdir, job.name)
            return
        if info is not None and info.kind in ELECTRONIC_KINDS and info.state == "done":
            self.open_electronic(job.workdir, job.name, step)
            return
        if info is not None and info.kind in VOLUME_KINDS and info.state == "done":
            self.open_volumetric(job.workdir, job.name, step)
            return
        if info is not None and info.kind == "hp" and info.state == "done":
            self.open_hubbard(job.workdir, job.name)
            return
        if info is not None and info.name == "fsnscf" and info.state == "done":
            self.open_fermi(job.workdir, job.name)
            return
        if info is not None and info.kind == "btp2t" and info.state == "done":
            self.open_transport(job.workdir, job.name)
            return
        if info is not None and info.kind == "matdyn" and info.state == "done":
            self.open_phonons(job.workdir, job.name)
            return
        if info is not None and info.kind == "environ" and info.state == "done":
            self.open_solvation(job.workdir, job.name)
            return
        if info is not None and info.name == "vib" and info.state == "done":
            self.open_vibrations(job.workdir, job.name)
            return
        if info is not None and info.kind == "bader" and info.state == "done":
            self.open_bader(job.workdir, job.name)
            return
        if info is not None and info.kind == "tds" and info.state == "done":
            self.open_tddfpt(job.workdir, job.name)
            return
        if info is not None and info.kind == "eps" and info.state == "done":
            self.open_optics(job.workdir, job.name)
            return
        if info is not None and info.kind == "w90" and info.state == "done":
            self.open_wannier(job.workdir, job.name)
            return
        project = self.project
        if (
            job.project_workflow is None
            or project is None
            or job.project_workflow[0] != project.root
        ):
            folder = job.workdir / "steps" / step
            self.statusBar().showMessage(
                f"Step {step}: results open from a project's tree; its files are in {folder}",
                15000,
            )
            return
        wf_id = job.project_workflow[1]
        steps = self._project_call(lambda p: p.workflow_steps(wf_id))
        record = next((s for s in steps or [] if s.step == step), None)
        if record is None:
            return
        if record.status in ACTIVE or record.status == "draft":
            self.statusBar().showMessage(
                f"Step {step}: {STATUS_TEXT.get(record.status, record.status)}", 8000
            )
            return
        self.open_project_calculation(record.id)

    def _record_job(self, job: Job) -> None:
        """Keep a project calculation's status and results in step with its job."""
        if job.project_workflow is not None:
            self._record_workflow_job(job)
            return
        if job.project_calc is None or job.status == "queued":
            return
        root, calc_id = job.project_calc
        current = self.project if self.project and self.project.root == root else None
        try:
            project = current or Project.open(root)  # the job outlived its project's window
        except PwguiError as exc:
            log.error("Cannot record job %d in %s: %s", job.id, root, exc)
            return
        try:
            if job.status == "running":
                project.mark_submitted(calc_id, job.spec, "running")
            elif job.run is not None:
                project.record_result(calc_id, job.run, job.results, job.diagnoses)
            else:  # removed from the queue, or the run could not start
                project.set_status(calc_id, "cancelled" if job.status == "cancelled" else "failed")
        except (PwguiError, OSError, sqlite3.Error) as exc:
            log.error("Cannot record job %d in project %s: %s", job.id, root, exc)
        finally:
            if current is None:
                project.close()
        if current is not None:
            self.refresh_project()

    def _record_workflow_job(self, job: Job) -> None:
        """Keep a project workflow and its steps in step with its job: steps are recorded as
        they finish (``job.check``, read off the GUI thread by the job manager)."""
        assert job.project_workflow is not None
        if job.status == "queued":
            return
        root, wf_id = job.project_workflow
        check, job.check = job.check, None
        current = self.project if self.project and self.project.root == root else None
        try:
            project = current or Project.open(root)
        except PwguiError as exc:
            log.error("Cannot record workflow job %d in %s: %s", job.id, root, exc)
            return
        try:
            if check is not None:
                project.record_workflow(wf_id, check)
            elif job.status == "running":
                if project.get_workflow(wf_id).status == "queued":
                    project.set_workflow_status(wf_id, "running")
            elif job.finished and job.local is None:  # removed from the queue, or never started
                project.set_workflow_status(
                    wf_id, "cancelled" if job.status == "cancelled" else "failed"
                )
        except (PwguiError, OSError, sqlite3.Error) as exc:
            log.error("Cannot record workflow job %d in project %s: %s", job.id, root, exc)
        finally:
            if current is None:
                project.close()
        if current is not None:
            self.refresh_project()

    def pseudo_library(self, refresh: bool = True) -> PseudoLibrary:
        """The pseudopotential library for the current config, refreshed (incremental, cached).
        ``refresh=False`` leaves the scan to the caller (e.g. in the background)."""
        dirs = self.config.effective_pseudo_dirs()
        if self._pseudo_library is None or self._pseudo_library.dirs != dirs:
            self._pseudo_library = PseudoLibrary(dirs, cache=default_cache_path())
        if not refresh:
            return self._pseudo_library
        report = self._pseudo_library.refresh()
        for path, message in report.errors:
            log.warning("Unreadable pseudopotential %s: %s", path, message)
        return self._pseudo_library

    def open_pseudo_library(self, setup: CalculationSetupDialog | None = None) -> None:
        """Browse the library, or get files for the calculation being set up in ``setup``."""
        dialog = PseudoLibraryDialog(self.pseudo_library(), setup or self)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.files_installed.connect(lambda report: self._on_family_files(dialog, report))
        if setup is not None:
            dialog.library_changed.connect(lambda: setup.set_library(dialog.library))
            dialog.show_families()
        dialog.show()

    def _on_family_files(self, dialog: PseudoLibraryDialog, report: FetchReport) -> None:
        """A family's files were downloaded: add their directory to pseudos.dirs (the config
        file, as Preferences would) and show the library with it."""

        try:
            stored = Config.load_file()
            updated = stored.with_pseudo_dir(report.directory)
            if updated != stored:
                updated.save()
        except (PwguiError, OSError) as exc:
            dialog.family_status.setText(
                f"Error: cannot add {report.directory} to the configuration ({exc}). Add it in "
                "Preferences → Pseudopotentials."
            )
            return
        self.config = self._load_config()
        if report.directory.resolve() not in {
            d.expanduser().resolve() for d in self.config.effective_pseudo_dirs()
        }:
            dialog.family_status.setText(
                f"{dialog.family_status.text()} Warning: $PWGUI_PSEUDO_DIRS overrides the "
                f"configured directories; add {report.directory} there to use the files."
            )
            return
        dialog.set_library(self.pseudo_library(refresh=False))

    def open_problem_report(self) -> None:
        text = problem_report(default_log_dir(), self.config, self._qe_version_text(), gui_info())
        dialog = ReportDialog(
            "Problem report", "Add this to a question or a bug report about PWGui.", text, self
        )
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.show()

    def _qe_version_text(self) -> str | None:
        return self.qe_version.version if self.qe_version is not None else None

    def open_variable_reference(self) -> None:
        dialog = VariableReferenceDialog(self._qe_version_text(), self)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.show()

    def open_preferences(self) -> None:
        try:
            file_config = Config.load_file()
        except ConfigError:
            file_config = Config(source=default_config_path())
        dialog = PreferencesDialog(self.settings, file_config, self)
        if dialog.exec():
            self.set_theme(self.settings.theme)
            self.config = self._load_config()
            self.job_manager.set_config(self.config)
            self._update_qe_status()

    def set_theme(self, mode: ThemeMode) -> None:
        self.settings.theme = mode
        self.theme_actions[mode].setChecked(True)
        app = QApplication.instance()
        if isinstance(app, QApplication):
            apply_theme(app, mode)
        for monitor in self.monitor_documents():
            monitor.restyle()
        for results in self.results_documents():
            results.restyle()
        for electronic in self.electronic_documents():
            electronic.restyle()
        for volume in self.volume_documents():
            volume.restyle()
        for wannier in self.wannier_documents():
            wannier.restyle()
        for optics in self.optics_documents():
            optics.restyle()
        for tddfpt in self.tddfpt_documents():
            tddfpt.restyle()
        for transport in self.transport_documents():
            transport.restyle()
        for fermi in self.fermi_documents():
            fermi.restyle()
        for phonons in self.phonon_documents():
            phonons.restyle()
        for quasiparticles in self.gw_documents():
            quasiparticles.restyle()
        for mobility in self.mobility_documents():
            mobility.restyle()
        for superconductivity in self.supercond_documents():
            superconductivity.restyle()
        for absorption in self.bse_documents():
            absorption.restyle()
        for exciton in self.exciton_documents():
            exciton.restyle()
        for vibrations in self.vibration_documents():
            vibrations.restyle()
        for comparison in self.comparison_documents():
            comparison.restyle()
        for trajectory in self.trajectory_documents():
            trajectory.restyle()
        for flow in self.flow_documents():
            flow.restyle()
        for study in self.study_documents():
            if isinstance(study, NebDocument):
                study.restyle()
        for doc in self.structure_documents():
            doc.view.redraw(reset_camera=False)

    # ================================================================== events
    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls() and any(u.isLocalFile() for u in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        for url in event.mimeData().urls():
            if url.isLocalFile():
                self.import_structure(url.toLocalFile())
        event.acceptProposedAction()

    def ask_quit_with_jobs(self, active: list[Job]) -> Literal["leave", "stop", "cancel"]:
        """Ask what to do with unfinished jobs on quit (default: leave them running)."""
        running = [j for j in active if j.status == "running"]
        queued = [j for j in active if j.status == "queued"]
        lines = []
        if running:
            n = len(running)
            lines.append(
                f"{n} job{'s are' if n > 1 else ' is'} running. Left running, "
                f"{'they continue' if n > 1 else 'it continues'} after PWGui closes; reopen the "
                "project to see the results (jobs outside a project write to their folder in the "
                "runs directory)."
            )
        if queued:
            lines.append(
                "Queued jobs of a project start again when the project is reopened; other queued "
                "jobs are dropped."
            )
        box = QMessageBox(QMessageBox.Icon.Question, "Jobs still running", "\n\n".join(lines))
        box.setParent(self, box.windowFlags())
        n = len(running) or len(queued)
        leave = box.addButton(
            f"Leave {n} Job{'s' if n > 1 else ''} Running" if running else "Quit",
            QMessageBox.ButtonRole.AcceptRole,
        )
        stop = box.addButton("Stop Jobs and Quit", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(leave)
        box.exec()
        clicked = box.clickedButton()
        return "leave" if clicked is leave else "stop" if clicked is stop else "cancel"

    def closeEvent(self, event: QCloseEvent) -> None:
        if not self._keep_edits(self._project_documents()) or not self._keep_flows(
            self.flow_documents()
        ):
            event.ignore()
            return
        active = self.job_manager.active()
        if active:
            choice = self.ask_quit_with_jobs(active)
            if choice == "cancel":
                event.ignore()
                return
            self.job_manager.shutdown()
            if choice == "stop":
                self.job_manager.stop_all()
                QThreadPool.globalInstance().waitForDone(15000)  # submissions in flight
                for job in active:  # their final state would arrive after the window is gone
                    if job.local is not None:
                        job.local.cancel()
                        job.local.wait(timeout_s=KILL_GRACE_S + 2)
                    if not job.finished:  # nothing polls any more: settle it here
                        job.status = "cancelled"
                        job.message = "stopped on quit"
                        if job.project_calc is not None or job.project_workflow is not None:
                            self._record_job(job)
            else:  # leave: running jobs go on; a project's queued jobs stay queued in it
                QThreadPool.globalInstance().waitForDone(15000)
        self.close_project()
        if self.help_window is not None:
            self.help_window.close()  # else the application goes on without this window
        self.settings.set_value("window/geometry", self.saveGeometry())
        self.settings.set_value("window/state", self.saveState(STATE_VERSION))
        for doc in self.structure_documents():
            doc.dispose()
        for monitor in self.monitor_documents():
            monitor.dispose()
        for results in self.results_documents():
            results.dispose()
        for volume in self.volume_documents():
            volume.dispose()
        for wannier in self.wannier_documents():
            wannier.dispose()
        for exciton in self.exciton_documents():
            exciton.dispose()
        for fermi in self.fermi_documents():
            fermi.dispose()
        for phonons in self.phonon_documents():
            phonons.dispose()
        for vibrations in self.vibration_documents():
            vibrations.dispose()
        for study in self.study_documents():
            if isinstance(study, NebDocument | ConductivityDocument):
                study.dispose()
        if self.search_dialog is not None:
            self.search_dialog.dispose()
        self.log_panel.uninstall()
        super().closeEvent(event)
