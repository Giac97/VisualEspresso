# SPDX-License-Identifier: GPL-3.0-or-later
"""pw.x calculation setup dialog (MedeA-style sections plus a live input preview).

Layout:
    ┌ sections ────────┬ page ───────────────────┐ ┌ input preview ┐
    │ Calculation      │ form for the selected   │ │               │
    │ Hamiltonian      │ section (≤ 720 px wide) │ │ issues list   │
    │ Precision … Expert│                         │ │               │
    └──────────────────┴─────────────────────────┘ └───────────────┘
    [Copy input]                     [Export deck…] [Run] [Close]

UX rules: every field has a visible label with units. Issues are shown next to the field they
concern (text prefix, not color alone) and summarized in the issues list. Advanced settings
live in later sections (progressive disclosure). Every pw.x namelist variable is reachable in
"Expert", generated from QE's own input definitions; overrides set there win over the other
sections.

The widgets produce ``parameters()``, a ``{namelist: {variable: value}}`` mapping, and
``calculation()`` wraps it with the structure, pseudopotentials and k-points in a core
:class:`~pwgui.core.qe.pw_input.PwCalculation`: the preview is its ``to_text(force=True)`` and the
issues are its ``validate()`` plus the run settings checked here (MPI processes, pools).
"""

from __future__ import annotations

import dataclasses
import logging
import os
import shlex
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QDoubleValidator, QGuiApplication, QStandardItemModel
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from pwgui.config import Config
from pwgui.core.codes.detect import missing_programs
from pwgui.core.qe import dipole
from pwgui.core.qe.families import (
    FAMILIES,
    FamilyError,
    PseudoFamily,
    coverage,
    default_family,
    family_available,
    family_file,
    family_issues,
    load_family,
    recommended_cutoffs,
    with_recommended_cutoffs,
)
from pwgui.core.qe.fortran import format_value
from pwgui.core.qe.hp import default_manifolds, q_mesh
from pwgui.core.qe.kpath import KPathError, kpath, pretty_label
from pwgui.core.qe.kpoints import KGamma, KList, KMesh, KPoints, mesh_from_spacing
from pwgui.core.qe.neb import MIN_DISPLACEMENT_ANG, MIN_IMAGES
from pwgui.core.qe.options import (
    COUPLED_THERMOSTATS,
    DEFAULT_DEGAUSS_EV,
    DEFAULT_DOS_STEP_EV,
    PRECISION_LEVELS,
    PROPERTIES,
    CalcOptions,
    MdOptions,
    NebOptions,
    PostOptions,
    Property,
    RelaxOptions,
    ScanOptions,
    ScanParameter,
    ScfOptions,
    StudyKind,
    build_pw,
    cutoffs,
    format_temperatures,
    options_from,
    parse_temperatures,
    prefer_norm_conserving,
    pseudo_functional,
    with_leftovers,
)
from pwgui.core.qe.pseudos import (
    PseudoInfo,
    PseudoLibrary,
    default_cache_path,
    suggested_cutoffs,
)
from pwgui.core.qe.pw_input import DEFAULT_PREFIX, HubbardSpec, PwCalculation, pseudos_by_kind
from pwgui.core.qe.pw_out import Diagnosis
from pwgui.core.qe.pw_rules import hubbard_manifold, is_managed
from pwgui.core.qe.schema.model import ProgramSchema, Variable
from pwgui.core.qe.schema.registry import load_schema
from pwgui.core.qe.validate import LEVEL_PREFIX, Issue, has_errors
from pwgui.core.remote.jobs import RemoteJob
from pwgui.core.remote.profiles import ClusterProfile
from pwgui.core.remote.runtime import package_hash
from pwgui.core.remote.slurm import batch_script, format_slurm_time, parse_slurm_time
from pwgui.core.run.local import RunSpec, spec_from_dict
from pwgui.core.run.retry import retry_plan
from pwgui.core.run.workflow import WorkflowJob
from pwgui.core.structure.io import read_structure
from pwgui.core.structure.model import Structure
from pwgui.core.structure.path import match_final
from pwgui.core.workflow.displacements import MANY_ATOMS, supercell_for
from pwgui.core.workflow.model import Workflow
from pwgui.core.workflow.recipes import (
    plan_from_options,
    properties_missing_programs,
    step_properties,
    unavailable_properties,
)
from pwgui.core.workflow.render import RenderedStep, render_all
from pwgui.core.workflow.revise import (
    RetryPlan,
    plan_lines,
    rebuild,
    suggested_fix,
    workflow_options,
)
from pwgui.errors import ConfigError, PwguiError, RemoteError, SchemaError, StructureError
from pwgui.gui.export import ask_export_directory, export_in_background
from pwgui.gui.help_viewer import leave_help_usable
from pwgui.gui.theme import monospace_font
from pwgui.gui.widgets.variable_browser import VariableBrowser
from pwgui.units import RY_EV

# (value, label, milestone). A milestone marks an entry that is shown but not available yet.
CALCULATION_TYPES: list[tuple[str, str, str | None]] = [
    ("scf", "Single point energy (scf)", None),
    ("relax", "Geometry optimization (relax)", None),
    ("vc-relax", "Geometry + cell optimization (vc-relax)", None),
    ("md", "Molecular dynamics (md)", None),
    ("vc-md", "Variable-cell molecular dynamics (vc-md)", None),
    ("bands", "Band structure (an SCF, then bands)", None),
    ("dos", "Density of states / PDOS (an SCF, then DOS)", None),
    ("convergence", "Convergence test (cutoff, k-points)", None),
    ("eos", "Equation of state (volume scan, Birch–Murnaghan fit)", None),
    ("elastic", "Elastic constants (strain patterns, stress–strain fit)", None),
    ("phonons", "Phonons (an SCF, then DFPT)", None),
    ("phonopy", "Phonons by finite displacements (supercells, phonopy)", None),
    ("qha", "Thermal expansion (phonons at several volumes, phonopy)", None),
    ("phono3py", "Lattice thermal conductivity (displaced supercells, phono3py)", None),
    ("vibrations", "Vibrations of a molecule (an SCF, then DFPT)", None),
    ("neb", "Transition state (NEB, two structures)", None),
]
#: calculation types that are an SCF with properties ticked (one model: CalcOptions.properties)
SHORTCUTS: dict[str, tuple[Property, ...]] = {
    "bands": ("bands",),
    "dos": ("dos", "pdos"),
    "phonons": ("phonons",),
    "vibrations": ("vibrations",),
}
PROPERTY_TEXT: dict[Property, str] = {
    "bands": "Band structure along the high-symmetry path",
    "dos": "Density of states (dos.x)",
    "pdos": "Projected DOS and Löwdin charges (projwfc.x)",
    "charge_density": "Charge density (cube file)",
    "spin_density": "Spin density (cube file)",
    "elf": "Electron localization function (cube file)",
    "work_function": "Work function of a slab (electrostatic potential, cube file)",
    "hubbard_u": "Hubbard U of the DFT+U manifolds by linear response (hp.x)",
    "wannier": "Maximally localized Wannier functions and interpolated bands (Wannier90)",
    "optics": "Optical spectra ε(ω), independent particles (epsilon.x, norm-conserving only)",
    "tddfpt": "Absorption of a molecule by TDDFT linear response (turbo_lanczos.x, Γ only)",
    "eels": "Electron energy loss of a solid at a momentum q (turbo_eels.x, norm-conserving)",
    "bader": "Bader charges per atom (bader program; PAW gives the all-electron partition)",
    "transport": "Seebeck coefficient, σ/τ and κe/τ against μ and T (BoltzTraP2, constant τ)",
    "fermi_surface": "Fermi surface of a metal in 3D, colored by the electrons' speed (IFermi)",
    "phonons": "Phonon dispersion, DOS and harmonic free energy by DFPT (ph.x)",
    "vibrations": "Vibrations and infrared spectrum of a molecule by DFPT (ph.x, Γ only)",
    "gw": "Quasiparticle gap and bands, G₀W₀ (Yambo, norm-conserving, insulators)",
    "bse": "Optical absorption with excitons, BSE on G₀W₀ (Yambo; adds the GW steps)",
    "mobility": "Electron and hole mobility limited by phonons (EPW; adds the phonon steps)",
    "superconductivity": "Coupling λ, Tc and gap of a metal (EPW; adds the phonon steps)",
    "solvation": "Energy and work function in an implicit solvent (Environ; molecules, slabs)",
}
SOLVENT_MODELS = [
    ("auto", "Automatic: soft spheres for molecules, density for slabs"),
    ("sccs", "From the electron density (SCCS)"),
    ("sscs", "Soft spheres on the atoms (SSCS)"),
]
WANNIER_MODES = [
    ("auto", "Automatic: isolated bands of an insulator, else entangled"),
    ("isolated", "SCDM, isolated valence bands (insulators)"),
    ("erfc", "SCDM, entangled bands (erfc weight at the Fermi energy)"),
    ("projections", "Explicit projections (Wannier90 syntax)"),
]
#: ph.x tr2_ph choices
PH_MIXING = 0.7  # ph.x's own alpha_mix(1)
PHONON_THRESHOLDS = (1e-12, 1e-14, 1e-16, 1e-18)
SUM_RULE_TEXT = [
    ("crystal", "Crystal: optimized correction"),
    ("simple", "Simple: on-site terms only"),
    ("no", "None"),
]
#: hp.x conv_thr_chi choices
CHI_THRESHOLDS = [
    (1e-5, "1e-5 (hp.x default)"),
    (1e-6, "1e-6"),
    (1e-7, "1e-7"),
    (1e-8, "1e-8 (QE's examples)"),
]
RELAX_TYPES = {"relax", "vc-relax"}
#: calculation types that are a scan of an SCF (CalcOptions.study)
STUDY_TYPES: dict[str, StudyKind] = {
    "convergence": "convergence",
    "eos": "eos",
    "elastic": "elastic",
    "neb": "neb",
    "phonopy": "phonopy",
    "qha": "qha",
    "phono3py": "phono3py",
}
#: studies of a structure at its equilibrium: they may start from a relaxation
EQUILIBRIUM_STUDIES = {"eos", "elastic", "phonopy", "qha", "phono3py"}
#: what such a study starts from (its root calculation)
STUDY_STARTS = [
    ("scf", "This structure as it is (scf)"),
    ("relax", "A relaxation of the ions (relax)"),
    ("vc-relax", "A relaxation of ions and cell (vc-relax)"),
]
#: the two ends of a path (its root calculation)
NEB_ENDS = [
    ("relax", "Relax both ends first (relax)"),
    ("scf", "Use the ends as they are (scf)"),
]
NEB_INTERPOLATIONS = [
    ("idpp", "IDPP (keeps atoms apart)"),
    ("linear", "Straight line"),
]
STUDY_RELAX = [
    ("auto", "When symmetry leaves them free"),
    ("yes", "Always"),
    ("no", "Never"),
]
#: strain magnitudes of an elastic study (each applied with both signs)
STRAIN_PRESETS: list[tuple[tuple[float, ...], str]] = [
    ((0.005, 0.01), "±0.5 % and ±1 % (4 runs per pattern)"),
    ((0.01,), "±1 % (2 runs per pattern)"),
    ((0.0025, 0.005, 0.0075, 0.01), "±0.25 % to ±1 % (8 runs per pattern)"),
]


def _strain_key(magnitudes: Sequence[float]) -> str:
    """Combo data for strain magnitudes (Qt matches strings, not tuples)."""
    return ",".join(f"{float(m):g}" for m in magnitudes)


SCAN_TEXT: dict[ScanParameter, str] = {
    "ecutwfc": "Plane-wave cutoff (ecutwfc, at the current dual)",
    "ecutrho": "Charge-density cutoff (the dual ecutrho/ecutwfc; US and PAW files only)",
    "kspacing": "k-point mesh (each distinct mesh once)",
}
MD_TYPES = {"md", "vc-md"}
CELL_TYPES = {"vc-relax", "vc-md"}

FUNCTIONALS = [
    ("", "From pseudopotentials"),
    ("pbe", "PBE"),
    ("pbesol", "PBEsol"),
    ("pz", "LDA (Perdew–Zunger)"),
    ("revpbe", "revPBE"),
    ("hse", "HSE06 (hybrid)"),
    ("pbe0", "PBE0 (hybrid)"),
]
SPIN_MODES = [
    ("auto", "Automatic (spin-polarized if atoms have moments)"),
    ("none", "Non-spin-polarized"),
    ("collinear", "Spin-polarized (collinear)"),
    ("noncollinear", "Non-collinear"),
    ("soc", "Non-collinear + spin–orbit"),
]
VDW = [
    ("", "None"),
    ("dft-d3", "Grimme D3"),
    ("ts", "Tkatchenko–Scheffler"),
    ("mbd", "MBD"),
    ("xdm", "XDM"),
]
DIPOLE = [
    ("auto", "Auto (slabs that need it)"),
    ("on", "On"),
    ("off", "Off"),
]
PAGE_MAX_WIDTH = 720  # px; long form rows are hard to scan
log = logging.getLogger(__name__)

DEFAULT_PSEUDO_FUNCTIONAL = "PBE"


def _combo(items: list[tuple[str, str]], parent: QWidget) -> QComboBox:
    combo = QComboBox(parent)
    for value, label in items:
        combo.addItem(label, value)
    return combo


def _dspin(
    lo: float, hi: float, val: float, step: float, decimals: int, parent: QWidget
) -> QDoubleSpinBox:
    box = QDoubleSpinBox(parent)
    box.setRange(lo, hi)
    box.setDecimals(decimals)
    box.setSingleStep(step)
    box.setValue(val)
    return box


def _ispin(lo: int, hi: int, val: int, parent: QWidget) -> QSpinBox:
    box = QSpinBox(parent)
    box.setRange(lo, hi)
    box.setValue(val)
    return box


_SEVERITY = {"info": 0, "warning": 1, "error": 2}


def kpoints_text(kpoints: KPoints) -> str:
    if isinstance(kpoints, KMesh):
        m = kpoints.mesh
        offset = (
            "Γ-centered"
            if kpoints.shift == (0, 0, 0)
            else "offset " + " ".join(map(str, kpoints.shift))
        )
        return f"{m[0]} × {m[1]} × {m[2]}  ({offset})"
    if isinstance(kpoints, KGamma):
        return "Γ point only"
    return f"{len(kpoints.weights)} listed points ({kpoints.units})"


class CalculationSetupDialog(QDialog):
    #: "Get Pseudopotentials…": the main window opens the library, whose files come back
    #: through :meth:`set_library`
    pseudos_requested = Signal()
    #: Help (F1): the main window opens the page on setting up a calculation
    help_requested = Signal()

    def __init__(
        self,
        structure: Structure,
        config: Config,
        parent: QWidget | None = None,
        qe_version: str | None = None,
        library: PseudoLibrary | None = None,
    ) -> None:
        super().__init__(parent)
        leave_help_usable(self)
        self.structure = structure
        label = structure.label or structure.formula
        self.config = config
        self.schema: ProgramSchema | None
        try:
            self.schema = load_schema("pw", qe_version)
        except SchemaError:
            self.schema = None
        #: Expert overrides: (namelist lower case, variable name) -> value; they win over sections.
        #: None: the variable is not written (pw.x's default applies).
        self.overrides: dict[tuple[str, str], Any] = {}
        #: Expert per-kind arrays (variable → kind → value) carried over from a calculation
        self.per_kind: dict[str, dict[str, float]] = {}
        #: an explicit k-point list carried over from a calculation (k-point mode "list")
        self._klist: KList | None = None
        #: text a precision level last put in a number field (left to core until edited)
        self._level_text: dict[QLineEdit, str] = {}
        #: elements whose pseudopotential the user picked (functional changes keep them)
        self._pseudos_by_hand: set[str] = set()
        self._choosing = False
        if library is None:
            library = PseudoLibrary(config.effective_pseudo_dirs(), cache=default_cache_path())
            library.refresh()
        self.library = library
        #: properties whose programs are not installed here (found once: file checks); they
        #: stay available for decks, and Run says what is missing
        self._missing_programs = properties_missing_programs(config)
        self.current_issues: list[Issue] = []
        #: each step's input as last rendered (empty without properties)
        self.rendered: dict[str, RenderedStep] = {}
        self._step_previews: dict[str, QPlainTextEdit] = {}
        self._post = PostOptions()  # the options shown, with those that have no field
        self._scan = ScanOptions()  # likewise (a scan's explicit values)
        #: a stopped workflow that Run replaces (:meth:`set_retry`) and what it holds now
        self._retry: tuple[WorkflowJob, Workflow] | None = None
        self._retry_target = ""  # where its files are: the entry of "Run on"
        self._time_limit_s: float | None = None  # of a local run; it has no field
        #: what Run would keep and run again, as last worked out; None with ``retry_error``
        self.retry_plan: RetryPlan | None = None
        self.retry_error = ""
        self._script_tab: QPlainTextEdit | None = None  # the Slurm job.sh preview of a cluster
        self._package_digest: str | None = None
        self.elements = structure.elements
        self.setWindowTitle(f"New pw.x calculation: {label}")
        screen = QGuiApplication.primaryScreen()
        room = screen.availableGeometry().size() if screen is not None else None
        width, height = 1260, 780
        if room is not None:  # never larger than the screen
            width, height = min(width, room.width() - 40), min(height, room.height() - 60)
        self.resize(width, height)
        self._issue_labels: dict[str, QLabel] = {}

        # Section sidebar + stacked pages: scales to many sections without tab overflow.
        self.nav = QListWidget(self)
        self.nav.setAccessibleName("Sections")
        self.nav.setFixedWidth(170)
        self.nav.setProperty("role", "nav")
        # Apply the role's stylesheet (item padding) before items are laid out; otherwise rows
        # keep their unpadded height and overlap once the style is applied at show time.
        self.nav.ensurePolished()
        self.pages = QStackedWidget(self)
        for title, page in [
            ("Calculation", self._tab_calculation(label)),
            ("Hamiltonian", self._tab_hamiltonian()),
            ("Precision", self._tab_precision()),
            ("SCF", self._tab_scf()),
            ("Relaxation & MD", self._tab_dynamics()),
            ("Properties", self._tab_properties()),
            ("Pseudopotentials", self._tab_pseudos()),
            ("Resources", self._tab_resources()),
            ("Expert", self._tab_expert()),
        ]:
            self.nav.addItem(title)
            self.pages.addWidget(page)
        self.nav.currentRowChanged.connect(self.pages.setCurrentIndex)
        self.nav.setCurrentRow(0)
        sections = QWidget(self)
        row = QHBoxLayout(sections)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.nav)
        row.addWidget(self.pages, 1)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.addWidget(sections)
        splitter.addWidget(self._preview_pane())
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([760, 500])
        splitter.setChildrenCollapsible(False)

        self.buttons = QDialogButtonBox(self)
        self.copy_button = QPushButton("Copy Input", self)
        self.copy_button.clicked.connect(self._copy_input)
        self.export_button = QPushButton("Export Deck…", self)
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self._choose_export_dir)
        #: last deck written (for tests and the status message)
        self.last_export: Path | None = None
        self.run_button = QPushButton("Run", self)
        self.run_button.setEnabled(False)
        self.run_button.clicked.connect(self._request_run)
        self._for_batch = False
        #: set when the user presses Run: what the main window should queue
        self.run_request: tuple[PwCalculation, RunSpec] | None = None
        #: the cluster (with the Slurm settings shown) and node count when Run targets one
        self.run_cluster: ClusterProfile | None = None
        self.run_nodes: int | None = None
        #: with properties ticked, Run queues this workflow (its root is run_request's calc)
        self.workflow_request: Workflow | None = None
        self.buttons.addButton(self.copy_button, QDialogButtonBox.ButtonRole.ActionRole)
        self.buttons.addButton(self.export_button, QDialogButtonBox.ButtonRole.ActionRole)
        self.buttons.addButton(self.run_button, QDialogButtonBox.ButtonRole.AcceptRole)
        self.buttons.addButton(QDialogButtonBox.StandardButton.Close)
        help_button = self.buttons.addButton(QDialogButtonBox.StandardButton.Help)
        help_button.setAutoDefault(False)
        help_button.setShortcut("F1")
        self.buttons.helpRequested.connect(self.help_requested)
        self.buttons.rejected.connect(self.reject)

        #: where the settings came from (Clone Settings, Import, …) and what was left out
        self.origin = QLabel(self)
        self.origin.setWordWrap(True)
        self.origin.setProperty("role", "muted")
        self.origin.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.origin.hide()

        #: which steps a retry keeps and runs again, kept up to date with the settings
        self.retry_note = QLabel(self)
        self.retry_note.setWordWrap(True)
        self.retry_note.setAccessibleName("What the retry keeps and runs again")
        self.retry_note.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.retry_note.hide()

        layout = QVBoxLayout(self)
        layout.addWidget(self.origin)
        layout.addWidget(self.retry_note)
        #: why Run is off, unless the user chose to export only (a tooltip is easily missed)
        self.run_note = QLabel(self)
        self.run_note.setWordWrap(True)
        self.run_note.setAccessibleName("Why Run is not available")
        self.run_note.hide()
        layout.addWidget(splitter, 1)
        layout.addWidget(self.run_note)
        layout.addWidget(self.buttons)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(150)
        self._timer.timeout.connect(self.refresh)
        self._connect_all()
        self._apply_precision_level()
        self._on_calc_type_changed()
        self._on_occupations_changed()
        self._on_kmode_changed()
        self.refresh()

    # ================================================================== helpers
    def _field(
        self, form: QFormLayout, label: str, widget: QWidget, key: str | None = None
    ) -> QWidget:
        """Add a labelled row; if ``key`` is given, an inline issue label sits under the widget."""
        if key is None:
            form.addRow(label, widget)
            return widget
        holder = QWidget(widget.parentWidget())
        column = QVBoxLayout(holder)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(2)
        column.addWidget(widget)
        issue = QLabel(holder)
        issue.setWordWrap(True)
        issue.hide()
        column.addWidget(issue)
        self._issue_labels[key] = issue
        form.addRow(label, holder)
        return widget

    @staticmethod
    def _show_row(form: QFormLayout, widget: QWidget, visible: bool) -> None:
        """Show or hide a row that :meth:`_field` added with a key."""
        holder = widget.parentWidget()
        if holder is not None:
            form.setRowVisible(holder, visible)

    @staticmethod
    def _page(*widgets: QWidget | QFormLayout) -> QWidget:
        """A section: its forms at a readable width, scrolling when taller than the dialog (the
        dialog would otherwise be as tall as its tallest section, and leave the screen)."""
        page = QWidget()
        content = QWidget(page)
        content.setMaximumWidth(PAGE_MAX_WIDTH)
        column = QVBoxLayout(content)
        column.setContentsMargins(12, 12, 12, 12)
        column.setSpacing(10)
        for w in widgets:
            if isinstance(w, QFormLayout):
                column.addLayout(w)
            else:
                column.addWidget(w)
        column.addStretch(1)
        outer = QVBoxLayout(page)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(content, 0, Qt.AlignmentFlag.AlignLeft)
        scroll = QScrollArea()
        scroll.setWidget(page)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        return scroll

    @staticmethod
    def _temperatures(edit: QLineEdit) -> tuple[float, ...]:
        """The temperatures typed (K); none if an entry is not a number, which becomes an issue
        (a dropped entry would go unnoticed)."""
        try:
            return parse_temperatures(edit.text())
        except ValueError:
            return ()

    def _gap_temperatures(self) -> tuple[float, ...]:
        """Empty means automatic, so an entry that is no number becomes 0 K, an issue."""
        text = self.sc_temperatures.text()
        return self._temperatures(self.sc_temperatures) or ((0.0,) if text.strip() else ())

    @staticmethod
    def _density(edit: QLineEdit) -> float:
        """A density such as 1e17; −1 if it is no number, which becomes an issue."""
        try:
            return float(edit.text() or 0)
        except ValueError:
            return -1.0

    @staticmethod
    def _note(text: str) -> QLabel:
        label = QLabel(text)
        label.setWordWrap(True)
        label.setProperty("role", "muted")
        return label

    # ================================================================== section pages
    def _tab_calculation(self, label: str) -> QWidget:
        form = QFormLayout()
        self.calc_type = QComboBox()
        model = self.calc_type.model()
        assert isinstance(model, QStandardItemModel)
        for value, text, milestone in CALCULATION_TYPES:
            self.calc_type.addItem(
                text if milestone is None else f"{text}  (planned, {milestone})", value
            )
            if milestone is not None:
                model.item(self.calc_type.count() - 1).setEnabled(False)
        self._field(form, "Calculation type", self.calc_type)
        self.calc_type_note = self._note("")
        self.calc_type_note.hide()
        form.addRow("", self.calc_type_note)
        self.scan_box = QGroupBox("Convergence test")
        scan_column = QVBoxLayout(self.scan_box)
        self.scan_checks: dict[ScanParameter, QCheckBox] = {}
        for parameter, text in SCAN_TEXT.items():
            check = QCheckBox(text)
            check.setChecked(parameter in ScanOptions().convergence)
            scan_column.addWidget(check)
            self.scan_checks[parameter] = check
        scan_column.addWidget(
            self._note(
                "Runs this SCF at several values of each ticked parameter, around the current "
                "ones, and suggests the cheapest that stays within the Precision level's "
                "thresholds of the best-converged run (energy, pressure, forces)."
            )
        )
        self.start_box = QGroupBox("Structure")
        start_form = QFormLayout(self.start_box)
        self.study_start = _combo(STUDY_STARTS, self)
        start_form.addRow("Start from", self.study_start)
        self.study_relax = _combo(STUDY_RELAX, self)
        start_form.addRow("Relax the ions", self.study_relax)
        start_form.addRow(
            self._note(
                "After a relaxation the runs deform its result; ions are relaxed at fixed cell "
                "in each run when the deformation leaves them free (by symmetry)."
            )
        )
        self.eos_box = QGroupBox("Equation of state")
        eos_form = QFormLayout(self.eos_box)
        self.eos_range = _dspin(1, 20, 6, 1, 1, self)
        self.eos_range.setSuffix(" %")
        eos_form.addRow("Volume range ±", self.eos_range)
        self.eos_points = _ispin(5, 15, 7, self)
        eos_form.addRow("Volumes", self.eos_points)
        eos_form.addRow(
            self._note(
                "Runs the structure at evenly spaced volumes (cell scaled evenly) and fits a "
                "third-order Birch–Murnaghan equation: V₀, B₀ and B′."
            )
        )
        self.elastic_box = QGroupBox("Elastic constants")
        elastic_form = QFormLayout(self.elastic_box)
        self.strains = QComboBox(self)
        for magnitudes, text in STRAIN_PRESETS:
            self.strains.addItem(text, _strain_key(magnitudes))
        elastic_form.addRow("Strains", self.strains)
        elastic_form.addRow(
            self._note(
                "Strains the cell with the patterns its Laue class needs (cubic 2, hexagonal 3, "
                "… triclinic 6), in the standardized conventional frame, and fits stress to "
                "strain: the C_ij matrix, bulk and shear moduli, and Born stability."
            )
        )
        self.phonopy_box = QGroupBox("Phonons by finite displacements")
        phonopy_form = QFormLayout(self.phonopy_box)
        self.phonon_auto = QCheckBox("Choose the supercell by its width")
        self.phonon_auto.setChecked(True)
        phonopy_form.addRow("", self.phonon_auto)
        self.phonon_width = _dspin(3, 50, ScanOptions().phonon_width, 1, 1, self)
        self.phonon_width.setSuffix(" Å")
        phonopy_form.addRow("Width at least", self.phonon_width)
        self.phonon_repeats = tuple(_ispin(1, 20, 2, self) for _ in range(3))
        row = QHBoxLayout()
        for axis, repeat in zip("abc", self.phonon_repeats, strict=True):
            repeat.setAccessibleName(f"Repeats along {axis}")
            row.addWidget(repeat)
        phonopy_form.addRow("Repeats a, b, c", row)
        self.phonon_displacement = _dspin(
            0.001, 0.1, ScanOptions().phonon_displacement, 0.005, 3, self
        )
        self.phonon_displacement.setSuffix(" Å")
        phonopy_form.addRow("Displacement", self.phonon_displacement)
        self.conductivity_displacement = _dspin(
            0.001, 0.1, ScanOptions().conductivity_displacement, 0.005, 3, self
        )
        self.conductivity_displacement.setSuffix(" Å")
        phonopy_form.addRow("Displacement of every atom", self.conductivity_displacement)
        self.conductivity_runs = _ispin(0, 2000, 0, self)
        self.conductivity_runs.setSpecialValueText("Automatic")
        self.conductivity_runs.setToolTip(
            "Supercells with random displacements. Automatic: as many as phono3py estimates. More "
            "of them make the result more reliable."
        )
        phonopy_form.addRow("Number of supercells", self.conductivity_runs)
        self.phonon_size = self._note("")
        phonopy_form.addRow("", self.phonon_size)
        self.phonopy_note = self._note("")
        phonopy_form.addRow(self.phonopy_note)
        self.phonopy_form = phonopy_form
        self.phonon_auto.toggled.connect(self._update_phonopy)
        self.phonon_width.valueChanged.connect(self._update_phonopy)
        for repeat in self.phonon_repeats:
            repeat.valueChanged.connect(self._update_phonopy)
        self.neb_box = QGroupBox("Transition state")
        neb_form = QFormLayout(self.neb_box)
        self.neb_final = QComboBox(self)
        self.neb_final.addItem("Choose the final structure…", None)
        self.neb_final.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self._neb_finals: list[Structure] = []
        self.neb_file = QPushButton("From File…", self)
        self.neb_file.setAutoDefault(False)
        self.neb_file.clicked.connect(self._choose_final_file)
        row = QHBoxLayout()
        row.addWidget(self.neb_final, 1)
        row.addWidget(self.neb_file)
        neb_form.addRow("Final structure", row)
        self.neb_note = self._note("")
        neb_form.addRow("", self.neb_note)
        self.neb_keep_order = QCheckBox("Keep the atoms' order")
        self.neb_keep_order.setToolTip(
            "Pair the atoms by their order in the two files, not by distance: for paths on which "
            "equal atoms swap places"
        )
        neb_form.addRow("", self.neb_keep_order)
        self.neb_ends = _combo(NEB_ENDS, self)
        neb_form.addRow("Ends", self.neb_ends)
        self.neb_images = _ispin(MIN_IMAGES, 41, NebOptions().images, self)
        neb_form.addRow("Images", self.neb_images)
        self.neb_climbing = QCheckBox("Climb to the saddle point")
        self.neb_climbing.setChecked(NebOptions().climbing)
        neb_form.addRow("", self.neb_climbing)
        self.neb_interpolation = _combo(NEB_INTERPOLATIONS, self)
        neb_form.addRow("First guess", self.neb_interpolation)
        self.neb_fmax = _dspin(0.001, 1, NebOptions().fmax_ev_ang, 0.01, 3, self)
        self.neb_fmax.setSuffix(" eV/Å")
        neb_form.addRow("Force threshold", self.neb_fmax)
        self.neb_steps = _ispin(1, 10000, NebOptions().max_steps, self)
        neb_form.addRow("Most path steps", self.neb_steps)
        neb_form.addRow(
            self._note(
                "The structure of this dialog is the initial end. neb.x finds the minimum-energy "
                "path between the two in a fixed cell; each step runs an SCF for every image. A "
                "run out of steps can be resumed."
            )
        )
        self.study_panel = QWidget(self)
        panel = QVBoxLayout(self.study_panel)
        panel.setContentsMargins(0, 0, 0, 0)
        panel.addWidget(self.scan_box)
        panel.addWidget(self.start_box)
        panel.addWidget(self.eos_box)
        panel.addWidget(self.elastic_box)
        panel.addWidget(self.neb_box)
        panel.addWidget(self.phonopy_box)
        self._update_phonopy()
        self._field(form, "", self.study_panel, "study")
        for box in (self.study_panel, self.scan_box, self.start_box, self.eos_box):
            box.setVisible(False)
        self.elastic_box.setVisible(False)
        self.phonopy_box.setVisible(False)
        self.neb_box.setVisible(False)
        self.title_edit = QLineEdit(label)
        self._field(form, "Title", self.title_edit)
        self.prefix_edit = QLineEdit("pwgui")
        self._field(form, "Prefix", self.prefix_edit, "control.prefix")
        return self._page(
            form,
            self._note(
                "Band structure and DOS are an SCF with those properties ticked (Properties "
                "section): the steps run one after the other as a workflow."
            ),
        )

    def _tab_hamiltonian(self) -> QWidget:
        form = QFormLayout()
        self.functional = _combo(FUNCTIONALS, self)
        self._field(form, "Exchange–correlation", self.functional, "system.input_dft")
        self.spin = _combo(SPIN_MODES, self)
        self._field(form, "Spin treatment", self.spin, "system.nspin")
        self.vdw = _combo(VDW, self)
        self._field(form, "van der Waals correction", self.vdw)
        self.charge = _dspin(-20, 20, 0, 1, 2, self)
        self._field(form, "Total charge (e)", self.charge)
        self.dipole = _combo(DIPOLE, self)
        self.dipole.setToolTip(
            "For slabs: cancels the artificial field across the vacuum (Bengtsson). Auto turns "
            "it on when the two surfaces differ or a work function is computed."
        )
        self._field(form, "Dipole correction", self.dipole, "control.dipfield")
        self.dipole_note = self._note("")
        form.addRow("", self.dipole_note)
        return self._page(form, self._hubbard_box())

    def _hubbard_box(self) -> QGroupBox:
        self.hubbard_box = QGroupBox("DFT+U (HUBBARD card)", self)
        self.hubbard_box.setCheckable(True)
        self.hubbard_box.setChecked(False)
        form = QFormLayout()
        projectors = [
            ("ortho-atomic", "Löwdin-orthogonalized atomic (recommended)"),
            ("atomic", "Atomic"),
            ("norm-atomic", "Löwdin-normalized atomic"),
            ("wf", "Wannier functions (pmw.x)"),
            ("pseudo", "Pseudopotential projectors"),
        ]
        self.hubbard_projector = _combo(projectors, self)
        self._field(form, "Projectors", self.hubbard_projector)
        self.hubbard_table = QTableWidget(0, 3, self)
        self.hubbard_table.setHorizontalHeaderLabels(["Kind", "Manifold", "U (eV)"])
        self.hubbard_table.verticalHeader().hide()
        self.hubbard_table.horizontalHeader().setStretchLastSection(True)
        self.hubbard_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.hubbard_table.setAccessibleName("Hubbard U")
        self.hubbard_table.setMaximumHeight(160)
        self._field(form, "U per kind", self.hubbard_table, "hubbard")
        buttons = QHBoxLayout()
        add = QPushButton("Add", self)
        add.setToolTip("Add a U for a kind (no value is filled in)")
        add.clicked.connect(lambda: self.add_hubbard_row())
        remove = QPushButton("Remove", self)
        remove.clicked.connect(self._remove_hubbard_row)
        buttons.addWidget(add)
        buttons.addWidget(remove)
        buttons.addStretch(1)
        column = QVBoxLayout(self.hubbard_box)
        column.addLayout(form)
        column.addLayout(buttons)
        column.addWidget(
            self._note(
                "No default U values: U depends on the projectors, the pseudopotentials and the "
                "code, so values from other studies or codes are not transferable. Compute U "
                "for this setup: tick Hubbard U in Properties (rows with U = 0 compute it from "
                "the plain functional)."
            )
        )
        self.hubbard_box.toggled.connect(lambda _on: self._timer.start())
        return self.hubbard_box

    def add_hubbard_row(
        self, kind: str | None = None, manifold: str | None = None, u: float = 0.0
    ) -> None:
        """A U row: kind, manifold (the element's usual one by default) and U in eV."""
        kinds = self.structure.species
        kind = kind or kinds[0]
        table = self.hubbard_table
        row = table.rowCount()
        table.insertRow(row)
        kind_combo = QComboBox(table)
        kind_combo.addItems(kinds)
        if kind not in kinds:
            kind_combo.addItem(kind)  # from another structure: validation reports it
        kind_combo.setCurrentText(kind)
        kind_combo.setAccessibleName("Hubbard kind")
        element = self.structure.kind_table().get(kind, kind)
        manifold_edit = QLineEdit(manifold or hubbard_manifold(element), table)
        manifold_edit.setAccessibleName("Hubbard manifold")
        manifold_edit.setPlaceholderText("e.g. 3d")
        value = _dspin(-20.0, 20.0, u, 0.1, 3, table)
        value.setAccessibleName("U (eV)")

        def kind_changed(text: str) -> None:
            manifold_edit.setText(hubbard_manifold(self.structure.kind_table().get(text, text)))

        kind_combo.currentTextChanged.connect(kind_changed)
        for signal in (
            kind_combo.currentIndexChanged,
            manifold_edit.textChanged,
            value.valueChanged,
        ):
            signal.connect(lambda *_: self._timer.start())
        table.setCellWidget(row, 0, kind_combo)
        table.setCellWidget(row, 1, manifold_edit)
        table.setCellWidget(row, 2, value)
        self._timer.start()

    def _remove_hubbard_row(self) -> None:
        row = self.hubbard_table.currentRow()
        if row < 0:
            row = self.hubbard_table.rowCount() - 1
        if row >= 0:
            self.hubbard_table.removeRow(row)
            self._timer.start()

    def hubbard_spec(self) -> HubbardSpec | None:
        """The HUBBARD card as edited (None when DFT+U is off or no U is listed)."""
        if not self.hubbard_box.isChecked():
            return None
        u: dict[tuple[str, str], float] = {}
        table = self.hubbard_table
        for row in range(table.rowCount()):
            kind, manifold, value = (table.cellWidget(row, c) for c in range(3))
            assert isinstance(kind, QComboBox)
            assert isinstance(manifold, QLineEdit)
            assert isinstance(value, QDoubleSpinBox)
            u[(kind.currentText(), manifold.text().strip())] = value.value()
        return HubbardSpec(self.hubbard_projector.currentData(), u) if u else None

    def _tab_precision(self) -> QWidget:
        form = QFormLayout()
        self.precision = QComboBox()
        for level in PRECISION_LEVELS.values():
            self.precision.addItem(level.label, level.name)
        self.precision.setCurrentIndex(self.precision.findData(CalcOptions().precision))
        self._field(form, "Precision level", self.precision)
        self.ecutwfc = _dspin(5, 500, 40, 5, 1, self)
        self._field(form, "Wavefunction cutoff, ecutwfc (Ry)", self.ecutwfc, "system.ecutwfc")
        self.ecutrho = _dspin(20, 4000, 320, 20, 1, self)
        self._field(form, "Density cutoff, ecutrho (Ry)", self.ecutrho, "system.ecutrho")
        self.cutoff_source = QLabel(self)
        self.cutoff_source.setProperty("role", "muted")
        self.cutoff_source.setWordWrap(True)
        self._field(form, "", self.cutoff_source)
        self.kmode = _combo(
            [
                ("spacing", "From the k-point spacing"),
                ("mesh", "Mesh"),
                ("gamma", "Γ point only (Γ tricks)"),
            ],
            self,
        )
        self._field(form, "k-points", self.kmode)
        self.kspacing = _dspin(0.03, 1.5, 0.20, 0.01, 3, self)
        self._field(form, "k-point spacing (1/Å, incl. 2π)", self.kspacing)
        mesh_row = QWidget(self)
        mesh_layout = QHBoxLayout(mesh_row)
        mesh_layout.setContentsMargins(0, 0, 0, 0)
        self.kmesh_spins = [_ispin(1, 200, 1, mesh_row) for _ in range(3)]
        for axis, spin in zip("abc", self.kmesh_spins, strict=True):
            spin.setAccessibleName(f"k-points along {axis}")
            mesh_layout.addWidget(spin)
        self.kshift = _combo([("000", "No offset"), ("111", "Offset by ½ (1 1 1)")], mesh_row)
        self.kshift.setAccessibleName("Mesh offset")
        mesh_layout.addWidget(self.kshift)
        mesh_layout.addStretch(1)
        self._field(form, "Mesh", mesh_row)
        self.kmesh_row = mesh_row
        self.kmesh_label = QLabel()
        self._field(form, "k-points used", self.kmesh_label, "kpoints")

        occ = QFormLayout()
        self.occupations = _combo(
            [
                ("smearing", "Smearing (metals, safe default)"),
                ("fixed", "Fixed (insulators)"),
                ("tetrahedra_opt", "Optimized tetrahedra (DOS)"),
            ],
            self,
        )
        self._field(occ, "Method", self.occupations, "system.occupations")
        self.smearing = _combo(
            [
                ("mv", "Marzari–Vanderbilt (cold)"),
                ("gaussian", "Gaussian"),
                ("mp", "Methfessel–Paxton"),
                ("fd", "Fermi–Dirac"),
            ],
            self,
        )
        self._field(occ, "Smearing", self.smearing)
        self.degauss = _dspin(0, 3.0, round(DEFAULT_DEGAUSS_EV, 3), 0.01, 4, self)
        self._field(occ, "Width (eV)", self.degauss, "system.degauss")
        box = QGroupBox("Occupations")
        box.setLayout(occ)
        return self._page(
            form,
            box,
            self._note(
                "The precision level sets cutoffs, k-point spacing, the SCF threshold and the "
                "relaxation thresholds together. "
                "Cutoffs are the largest suggestions of the selected pseudopotentials, scaled by "
                "the level (Low ×0.8 … Accurate ×1.4); edit them freely afterwards."
            ),
        )

    def _tab_scf(self) -> QWidget:
        form = QFormLayout()
        defaults = ScfOptions()
        self.conv_thr = self._number_edit()
        self._field(
            form, "Convergence threshold (eV, whole cell)", self.conv_thr, "electrons.conv_thr"
        )
        self.mixing_beta = _dspin(0.01, 1.0, defaults.mixing_beta, 0.05, 3, self)
        self._field(form, "Mixing factor, mixing_beta", self.mixing_beta)
        self.mixing_mode = _combo(
            [
                ("plain", "Plain (bulk)"),
                ("TF", "Thomas–Fermi"),
                ("local-TF", "Local Thomas–Fermi (surfaces, inhomogeneous)"),
            ],
            self,
        )
        self._field(form, "Mixing mode", self.mixing_mode)
        self.maxstep = _ispin(1, 10000, defaults.max_steps, self)
        self._field(form, "Maximum SCF iterations", self.maxstep)
        self.diago = _combo(
            [
                ("david", "Davidson"),
                ("ppcg", "PPCG"),
                ("paro", "ParO"),
                ("cg", "Conjugate gradient"),
                ("rmm-davidson", "RMM-DIIS + Davidson"),
            ],
            self,
        )
        self._field(form, "Diagonalization", self.diago)
        return self._page(form)

    def _tab_dynamics(self) -> QWidget:
        relax = QFormLayout()
        relax_defaults, md_defaults = RelaxOptions(), MdOptions()
        self.fmax = _dspin(1e-4, 5.0, CalcOptions().level.fmax_ev_ang, 0.005, 5, self)
        self._field(relax, "Force threshold (eV/Å)", self.fmax, "control.forc_conv_thr")
        self.energy_thr = self._number_edit()
        self._field(
            relax, "Energy threshold (eV, whole cell)", self.energy_thr, "control.etot_conv_thr"
        )
        self.ion_dynamics = _combo(
            [("bfgs", "BFGS"), ("fire", "FIRE"), ("damp", "Damped dynamics")], self
        )
        self._field(relax, "Algorithm", self.ion_dynamics)
        self.relax_steps = _ispin(1, 100_000, relax_defaults.max_steps, self)
        self._field(relax, "Maximum ionic steps", self.relax_steps)
        self.cell_dofree = _combo(
            [
                ("all", "All cell parameters"),
                ("ibrav", "Keep Bravais lattice"),
                ("shape", "Shape only (fixed volume)"),
                ("volume", "Volume only"),
                ("2Dxy", "In-plane only (2D)"),
            ],
            self,
        )
        self._field(relax, "Cell degrees of freedom", self.cell_dofree)
        self.press = _dspin(-1e4, 1e4, relax_defaults.press_gpa, 0.1, 3, self)
        self._field(relax, "Target pressure (GPa)", self.press, "cell.press")
        self.relax_box = QGroupBox("Relaxation")
        self.relax_box.setLayout(relax)

        md = QFormLayout()
        self.dt = _dspin(0.01, 20, md_defaults.dt_fs, 0.1, 3, self)
        self._field(md, "Time step (fs)", self.dt, "control.dt")
        self.nstep = _ispin(1, 1_000_000, md_defaults.steps, self)
        self._field(md, "Number of steps", self.nstep)
        self.thermostat = _combo(
            [
                ("initial", "None: start at the temperature (NVE)"),
                ("not_controlled", "None: start from rest"),
                ("svr", "Stochastic velocity rescaling (NVT)"),
                ("berendsen", "Berendsen"),
                ("andersen", "Andersen"),
                ("rescaling", "Velocity rescaling (variable cell)"),
            ],
            self,
        )
        self._field(md, "Thermostat", self.thermostat, "ions.ion_temperature")
        self.tempw = _dspin(0, 10000, md_defaults.temperature_k, 10, 1, self)
        self._field(md, "Temperature (K)", self.tempw)
        self.coupling = _dspin(0.01, 1e5, md_defaults.coupling_fs, 10, 1, self)
        self.coupling.setToolTip(
            "How fast the thermostat acts. Shorter than about ten steps, it replaces the "
            "dynamics; 100 fs suits most runs."
        )
        self._field(md, "Thermostat time (fs)", self.coupling, "ions.nraise")
        self.thermostat.currentIndexChanged.connect(self._sync_thermostat)
        self._sync_thermostat()
        self.md_box = QGroupBox("Molecular dynamics")
        self.md_box.setLayout(md)
        return self._page(self.relax_box, self.md_box)

    def _sync_thermostat(self) -> None:
        thermostat = self.thermostat.currentData()
        self.tempw.setEnabled(thermostat != "not_controlled")
        self.coupling.setEnabled(thermostat in COUPLED_THERMOSTATS)

    def _property_check(self, column: QVBoxLayout, prop: Property) -> QCheckBox:
        """A property's checkbox, with the reason it is unavailable and its inline issue
        (key ``property.<name>``) under it."""
        holder = QWidget()
        rows = QVBoxLayout(holder)
        rows.setContentsMargins(0, 0, 0, 0)
        rows.setSpacing(2)
        check = QCheckBox(PROPERTY_TEXT[prop], holder)
        check.setAccessibleName(PROPERTY_TEXT[prop])
        rows.addWidget(check)
        issue = QLabel(holder)
        issue.setWordWrap(True)
        issue.hide()
        rows.addWidget(issue)
        self._issue_labels[f"property.{prop}"] = issue
        reason = self._note("")
        reason.hide()
        rows.addWidget(reason)
        self._unavailable_labels[prop] = reason
        column.addWidget(holder)
        self.property_checks[prop] = check
        return check

    def _tab_properties(self) -> QWidget:
        defaults = PostOptions()
        self.property_checks: dict[Property, QCheckBox] = {}
        self._unavailable_labels: dict[Property, QLabel] = {}

        bands = QGroupBox("Band structure")
        column = QVBoxLayout(bands)
        self._property_check(column, "bands")
        form = QFormLayout()
        self.path_edit = QLineEdit(self)
        self.path_edit.setPlaceholderText("Standard path of the lattice")
        self.path_edit.setToolTip(
            "Special points by label, e.g. GXWKGL; a comma starts a new segment (GX,LG). "
            "Leave empty for the standard path."
        )
        self._field(form, "Path (labels)", self.path_edit, "post.path")
        self.path_label = QLabel(self)
        self.path_label.setWordWrap(True)
        self.path_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._field(form, "Points", self.path_label)
        self.path_density = _dspin(1.0, 500.0, defaults.path_density, 5.0, 1, self)
        self._field(form, "Points per Å⁻¹", self.path_density)
        column.addLayout(form)
        self.bands_form = form

        dos = QGroupBox("Density of states")
        column = QVBoxLayout(dos)
        self._property_check(column, "dos")
        self._property_check(column, "pdos")
        form = QFormLayout()
        self.nscf_kspacing = _dspin(0.0, 2.0, 0.0, 0.05, 3, self)
        self.nscf_kspacing.setSpecialValueText("Automatic (twice the SCF mesh)")
        self._field(form, "k-spacing of the denser mesh (Å⁻¹)", self.nscf_kspacing)
        self.nscf_occupations = _combo(
            [("tetrahedra_opt", "Tetrahedra (optimized)"), ("smearing", "Smearing, as the SCF")],
            self,
        )
        self._field(form, "Occupations of the nscf run", self.nscf_occupations)
        self.dos_broadening = _dspin(0.0, 5.0, 0.0, 0.01, 3, self)
        self.dos_broadening.setSpecialValueText("Automatic")
        self.dos_broadening.setToolTip(
            "Automatic: tetrahedra with a tetrahedron nscf run, else the SCF's smearing width. "
            "A value broadens every state by a Gaussian of that width."
        )
        self._field(form, "Gaussian broadening (eV)", self.dos_broadening)
        self.dos_step = _dspin(0.0, 1.0, DEFAULT_DOS_STEP_EV, 0.005, 3, self)
        self.dos_step.setSpecialValueText("Program default (0.01 eV)")
        self.dos_step.setToolTip(
            "Energy step of dos.x and projwfc.x. A finer step costs time: dos.x's tetrahedron "
            "DOS grows with the number of energies."
        )
        self._field(form, "Energy step (eV)", self.dos_step)
        column.addLayout(form)
        self.dos_form = form

        densities = QGroupBox("Densities")
        column = QVBoxLayout(densities)
        for prop in ("charge_density", "spin_density", "elf"):
            self._property_check(column, prop)

        surface = QGroupBox("Surfaces")
        column = QVBoxLayout(surface)
        self._property_check(column, "work_function")
        form = QFormLayout()
        self.wf_axis = _combo(
            [("", "Automatic: across the widest vacuum"), ("0", "a"), ("1", "b"), ("2", "c")],
            self,
        )
        self._field(form, "Slab normal along", self.wf_axis)
        column.addLayout(form)
        self.wf_form = form

        hubbard = QGroupBox("Hubbard U")
        column = QVBoxLayout(hubbard)
        self._property_check(column, "hubbard_u")
        form = QFormLayout()
        self.hp_q_spacing = _dspin(0.1, 5.0, defaults.hp_q_spacing, 0.1, 2, self)
        self.hp_q_spacing.setToolTip(
            "The q-point mesh is the supercell that isolates a perturbed atom: its images are "
            "about 2π/spacing apart. Converge it like the k-points."
        )
        self._field(form, "q-point spacing (Å⁻¹)", self.hp_q_spacing)
        self.hp_q_mesh = QLabel(self)
        self._field(form, "q-point mesh", self.hp_q_mesh)
        self.hp_conv_thr_chi = QComboBox(self)
        for value, text in CHI_THRESHOLDS:
            self.hp_conv_thr_chi.addItem(text, value)
        self._select(self.hp_conv_thr_chi, defaults.hp_conv_thr_chi)
        self._field(form, "Response threshold (conv_thr_chi)", self.hp_conv_thr_chi)
        column.addLayout(form)
        column.addWidget(
            self._note(
                "U is computed for the manifolds listed in Hamiltonian → DFT+U. Ticking this "
                "with none listed adds the d and f manifolds there with U = 0 (U of the plain "
                "functional); edit them to choose others. The SCF lists the Hubbard atoms "
                "first and converges to 1e-10 Ry, as hp.x needs."
            )
        )
        self.hp_form = form
        optics = QGroupBox("Optical spectra")
        column = QVBoxLayout(optics)
        self._property_check(column, "optics")
        form = QFormLayout()
        self.optics_kspacing = _dspin(0.05, 5.0, defaults.optics_kspacing, 0.05, 2, self)
        self.optics_kspacing.setToolTip(
            "Spacing of the full uniform k-mesh (no symmetry): spectra need dense meshes."
        )
        self._field(form, "k-spacing (Å⁻¹)", self.optics_kspacing)
        self.optics_wmax = _dspin(1.0, 200.0, defaults.optics_wmax_ev, 1.0, 1, self)
        self._field(form, "Highest energy (eV)", self.optics_wmax)
        self.optics_nw = _ispin(10, 20000, defaults.optics_nw, self)
        self._field(form, "Energy points", self.optics_nw)
        self.optics_smear = _dspin(0.001, 5.0, defaults.optics_smear_ev, 0.05, 3, self)
        self._field(form, "Broadening (eV)", self.optics_smear)
        self.optics_nbnd = _ispin(0, 2000, 0, self)
        self.optics_nbnd.setSpecialValueText("Automatic")
        self._field(form, "Bands", self.optics_nbnd)
        column.addLayout(form)
        column.addWidget(
            self._note(
                "epsilon.x needs norm-conserving pseudopotentials, empty bands and every k-point "
                "of the mesh, so PWGui runs an nscf calculation without symmetry first. Metals "
                "get the intraband (Drude) term."
            )
        )
        self.optics_form = form
        transport = QGroupBox("Transport (BoltzTraP2)")
        column = QVBoxLayout(transport)
        self._property_check(column, "transport")
        form = QFormLayout()
        self.tr_kspacing = _dspin(0.05, 2.0, defaults.transport_kspacing, 0.05, 2, self)
        self.tr_kspacing.setToolTip("Spacing of the dense nscf mesh (Å⁻¹, with 2π).")
        self._field(form, "k-spacing (Å⁻¹)", self.tr_kspacing)
        self.tr_multiplier = _dspin(1.0, 100.0, defaults.transport_multiplier, 1.0, 1, self)
        self._field(form, "Interpolation factor", self.tr_multiplier)
        self.tr_window = _dspin(0.5, 30.0, defaults.transport_window_ev, 0.5, 1, self)
        self._field(form, "Window around E_F (eV)", self.tr_window)
        self.tr_temperatures = QLineEdit(
            ", ".join(f"{t:g}" for t in defaults.transport_temperatures), self
        )
        self._field(form, "Temperatures (K)", self.tr_temperatures)
        column.addLayout(form)
        column.addWidget(
            self._note(
                "Runs an nscf calculation on a dense mesh with empty bands. Results are per "
                "relaxation time (σ/τ, κe/τ): BoltzTraP2 does not compute τ. BoltzTraP2 is a "
                "separate program (conda install -c conda-forge boltztrap2)."
            )
        )
        self.tr_form = form
        fermi = QGroupBox("Fermi surface")
        column = QVBoxLayout(fermi)
        self._property_check(column, "fermi_surface")
        form = QFormLayout()
        self.fs_kspacing = _dspin(0.03, 1.0, defaults.fermi_kspacing, 0.01, 3, self)
        self.fs_kspacing.setToolTip("Spacing of the dense nscf mesh (Å⁻¹, with 2π).")
        self._field(form, "k-spacing (Å⁻¹)", self.fs_kspacing)
        column.addLayout(form)
        column.addWidget(
            self._note(
                "For metals: runs an nscf calculation on a dense mesh. IFermi, an optional part of "
                "PWGui (conda install -c conda-forge ifermi), makes the surface when you open it."
            )
        )
        self.fs_form = form
        bader = QGroupBox("Bader charges")
        column = QVBoxLayout(bader)
        self._property_check(column, "bader")
        column.addWidget(
            self._note(
                "PAW files give the all-electron partition (pp.x plot_num 17 and 21); keep "
                "ecutrho at about 16× ecutwfc or the integration misses electrons. Other files "
                "use the valence pseudo-density, which is approximate near the nuclei."
            )
        )
        phonons = QGroupBox("Phonons (ph.x)")
        column = QVBoxLayout(phonons)
        self._property_check(column, "phonons")
        self._property_check(column, "vibrations")
        form = QFormLayout()
        self.ph_qspacing = _dspin(0.1, 5.0, defaults.phonon_qspacing, 0.1, 2, self)
        self.ph_qspacing.setToolTip(
            "Spacing of ph.x's q-mesh (Å⁻¹, with 2π). The cost grows with the number of "
            "irreducible q-points; frequencies between them are interpolated."
        )
        self._field(form, "q-spacing (Å⁻¹)", self.ph_qspacing)
        self.ph_dos_qspacing = _dspin(0.02, 2.0, defaults.phonon_dos_qspacing, 0.02, 2, self)
        self.ph_dos_qspacing.setToolTip("Spacing of the interpolated q-mesh of the phonon DOS.")
        self._field(form, "DOS q-spacing (Å⁻¹)", self.ph_dos_qspacing)
        self.ph_tr2 = QComboBox(self)
        for threshold in PHONON_THRESHOLDS:
            self.ph_tr2.addItem(f"{threshold:.0e}", threshold)
        self._select(self.ph_tr2, defaults.phonon_tr2)
        self._field(form, "Threshold tr2_ph", self.ph_tr2)
        self.ph_mixing = _dspin(0.05, 1.0, PH_MIXING, 0.1, 2, self)
        self.ph_mixing.setToolTip(
            "alpha_mix(1): how much of each new potential ph.x takes. Lower it (0.3, or 0.1 for "
            "metals) when ph.x does not converge."
        )
        self._field(form, "Mixing", self.ph_mixing)
        self.ph_asr = _combo(SUM_RULE_TEXT, self)
        self._field(form, "Acoustic sum rule", self.ph_asr)
        column.addLayout(form)
        column.addWidget(
            self._note(
                "Relax the structure first: forces and stress left over show up as imaginary "
                "modes. Insulators need fixed occupations for the LO–TO splitting. DFPT costs "
                "many times the SCF. The path is the one of the band structure."
            )
        )
        self.ph_form = form
        self._phonon_only = (self.ph_qspacing, self.ph_dos_qspacing, self.ph_asr)
        solvation = QGroupBox("Implicit solvent (Environ)")
        column = QVBoxLayout(solvation)
        self._property_check(column, "solvation")
        form = QFormLayout()
        self.solvent_permittivity = _dspin(1.0, 1000.0, defaults.solvent_permittivity, 1.0, 2, self)
        self.solvent_permittivity.setToolTip("Static permittivity: water has 78.3.")
        self._field(form, "Permittivity", self.solvent_permittivity, "solvation.permittivity")
        self.solvent_model = _combo(SOLVENT_MODELS, self)
        self._field(form, "Cavity", self.solvent_model, "solvation.model")
        self.solvent_fitted = QCheckBox("Fitted to water", self)
        self.solvent_fitted.setToolTip(
            "Surface tension and pressure fitted to the solvation energies of molecules in water; "
            "none for slabs and other solvents."
        )
        self._field(form, "Cavity terms", self.solvent_fitted)
        self.solvent_tension = _dspin(-500.0, 500.0, 0.0, 1.0, 2, self)
        self.solvent_pressure = _dspin(-100.0, 100.0, 0.0, 0.05, 3, self)
        self._field(
            form, "Surface tension (dyn/cm)", self.solvent_tension, "solvation.surface_tension"
        )
        self._field(form, "Pressure (GPa)", self.solvent_pressure)
        self.solvent_relax = QCheckBox("In vacuum and in the solvent", self)
        self.solvent_relax.setToolTip("Unticked: both runs keep the structure.")
        self._field(form, "Relax the atoms", self.solvent_relax)
        self.solvent_fitted.setChecked(True)
        self.solvent_fitted.toggled.connect(lambda _: self._on_properties_changed())
        column.addLayout(form)
        column.addWidget(
            self._note(
                "Two more SCF runs with Environ's pw.x, in vacuum and in the solvent. Molecules "
                "need a cubic box, slabs their normal along a Cartesian axis. The solvent has no "
                "ions, so slabs are neutral."
            )
        )
        self.solvent_form = form
        tddfpt = QGroupBox("TDDFT spectra (turbo_*.x)")
        column = QVBoxLayout(tddfpt)
        self._property_check(column, "tddfpt")
        self._property_check(column, "eels")
        form = QFormLayout()
        self.td_itermax = _ispin(10, 20000, defaults.tddfpt_itermax, self)
        self.td_itermax.setToolTip("Lanczos iterations: more resolve sharper spectra.")
        self._field(form, "Lanczos iterations", self.td_itermax)
        self.td_wmax = _dspin(1.0, 200.0, defaults.tddfpt_wmax_ev, 1.0, 1, self)
        self._field(form, "Highest energy (eV)", self.td_wmax)
        self.td_step = _dspin(0.001, 5.0, defaults.tddfpt_step_ev, 0.01, 3, self)
        self._field(form, "Energy step (eV)", self.td_step)
        self.td_smear = _dspin(0.001, 5.0, defaults.tddfpt_smear_ev, 0.05, 3, self)
        self._field(form, "Broadening (eV)", self.td_smear)
        self.eels_q = [_dspin(-5.0, 5.0, v, 0.1, 3, self) for v in defaults.eels_q]
        q_row = QHBoxLayout()
        for box in self.eels_q:
            q_row.addWidget(box)
        q_widget = QWidget(self)
        q_widget.setLayout(q_row)
        self._field(form, "EELS momentum q (2π/a)", q_widget)
        column.addLayout(form)
        column.addWidget(
            self._note(
                "Molecular absorption needs K_POINTS gamma, no PAW files and fixed occupations; "
                "EELS needs an automatic mesh, norm-conserving files and q ≠ 0. Both are for "
                "spin-unpolarized insulators."
            )
        )
        self.td_form = form
        wannier = QGroupBox("Wannier functions")
        column = QVBoxLayout(wannier)
        self._property_check(column, "wannier")
        form = QFormLayout()
        self.w90_mode = _combo(WANNIER_MODES, self)
        self._field(form, "Projections", self.w90_mode)
        self.w90_num_wann = _ispin(0, 200, 0, self)
        self.w90_num_wann.setSpecialValueText("Automatic")
        self.w90_num_wann.setToolTip(
            "Isolated: the occupied bands. Entangled: the atomic wavefunctions of the "
            "pseudopotentials (PP_CHI), which most files list."
        )
        self._field(form, "Wannier functions", self.w90_num_wann)
        self.w90_kspacing = _dspin(0.05, 5.0, defaults.wannier_kspacing, 0.05, 2, self)
        self.w90_kspacing.setToolTip(
            "Spacing of the full uniform k-mesh the overlaps are computed on (no symmetry: "
            "the mesh is not reduced)."
        )
        self._field(form, "k-spacing (Å⁻¹)", self.w90_kspacing)
        self.w90_fit = QCheckBox("Fit centre, width and frozen window to the projectability", self)
        self.w90_fit.setChecked(defaults.wannier_fit)
        self.w90_fit.setToolTip(
            "Entangled bands: a projwfc.x run on the nscf mesh gives how atomic each band is, "
            "and an erfc is fitted to it (Vitale et al.). Untick to give the centre and width."
        )
        form.addRow(self.w90_fit)
        self.w90_mu = _dspin(-20.0, 20.0, defaults.wannier_mu_ev, 0.5, 2, self)
        self._field(form, "erfc centre above E_F (eV)", self.w90_mu)
        self.w90_sigma = _dspin(0.1, 20.0, defaults.wannier_sigma_ev, 0.5, 2, self)
        self._field(form, "erfc width (eV)", self.w90_sigma)
        self.w90_projections = QLineEdit(self)
        self.w90_projections.setPlaceholderText("Si:sp3; O:p")
        self._field(form, "Explicit projections", self.w90_projections)
        column.addLayout(form)
        column.addWidget(
            self._note(
                "The calculation must be spin-unpolarized. PWGui runs an nscf calculation on "
                "the full mesh, wannier90.x -pp, pw2wannier90.x and wannier90.x, with SCDM "
                "projections (no orbitals to choose). The centre and width of the erfc weight "
                "are fitted to the projectability (or the values above): check the spreads and "
                "the interpolated bands."
            )
        )
        self.w90_form = form
        gw_box = QGroupBox("Quasiparticle energies (GW)")
        column = QVBoxLayout(gw_box)
        self._property_check(column, "gw")
        form = QFormLayout()
        self.gw_kspacing = _dspin(0.05, 2.0, defaults.gw_kspacing, 0.05, 2, self)
        self.gw_kspacing.setToolTip("Spacing of the k- and q-mesh (Å⁻¹, with 2π).")
        self._field(form, "k-spacing (Å⁻¹)", self.gw_kspacing, "gw.kspacing")
        self.gw_nbnd = _ispin(0, 100000, 0, self)
        self.gw_nbnd.setSpecialValueText("Automatic")
        self.gw_nbnd.setToolTip(
            "Bands in the screening and the self-energy, empty ones included. Automatic: the "
            "states up to about 80 eV for free electrons in this cell."
        )
        self._field(form, "Bands", self.gw_nbnd, "gw.nbnd")
        self.gw_block = _dspin(0.5, 500.0, defaults.gw_block_ry, 1.0, 1, self)
        self.gw_block.setToolTip("Cutoff of the dielectric matrix (Yambo's NGsBlkXp).")
        self._field(form, "Dielectric matrix (Ry)", self.gw_block, "gw.block")
        self.gw_valence = _ispin(1, 1000, defaults.gw_valence, self)
        self.gw_valence.setToolTip("Of each spin. With spin–orbit coupling twice as many are used.")
        self._field(form, "Valence bands to correct", self.gw_valence, "gw.range")
        self.gw_conduction = _ispin(1, 1000, defaults.gw_conduction, self)
        self._field(form, "Conduction bands to correct", self.gw_conduction)
        self.gw_terminator = QCheckBox("Terminator for the empty-band sums", self)
        self.gw_terminator.setToolTip(
            "Bruneval–Gonze: the missing empty states count as one level, so fewer bands do."
        )
        self.gw_terminator.setChecked(defaults.gw_terminator)
        self._field(form, "", self.gw_terminator)
        self.gw_check = QCheckBox("Check the convergence of the gap", self)
        self.gw_check.setToolTip(
            "Four more runs with 50 and 75 % of the bands and of the matrix's cutoff."
        )
        self.gw_check.setChecked(defaults.gw_check)
        self._field(form, "", self.gw_check)
        column.addLayout(form)
        column.addWidget(
            self._note(
                "One-shot G₀W₀ with a plasmon-pole model on an LDA or GGA calculation. The gap "
                "depends on the k-mesh, the bands and the matrix together: converge all three "
                "before you trust 0.1 eV. Yambo is a separate program with its own MPI library "
                "(Preferences → Codes)."
            )
        )
        self.gw_form = form
        bse_box = QGroupBox("Absorption with excitons (BSE)")
        column = QVBoxLayout(bse_box)
        self._property_check(column, "bse")
        form = QFormLayout()
        self.bse_valence = _ispin(1, 1000, defaults.bse_valence, self)
        self.bse_valence.setToolTip(
            "Of each spin. With spin–orbit coupling twice as many are used."
        )
        self._field(form, "Valence bands", self.bse_valence, "bse.range")
        self.bse_conduction = _ispin(1, 1000, defaults.bse_conduction, self)
        self._field(form, "Conduction bands", self.bse_conduction)
        self.bse_solver = QComboBox(self)
        self.bse_solver.addItem("Diagonalization: spectrum and list of excitons", "diagonalization")
        self.bse_solver.addItem("Haydock recursion: spectrum only, less memory", "haydock")
        self._field(form, "Solver", self.bse_solver, "bse.solver")
        self.bse_wmax = _dspin(1.0, 200.0, defaults.bse_wmax_ev, 1.0, 1, self)
        self._field(form, "Highest energy (eV)", self.bse_wmax, "bse.wmax")
        self.bse_broadening = _dspin(0.01, 2.0, defaults.bse_broadening_ev, 0.05, 2, self)
        self._field(form, "Broadening (eV)", self.bse_broadening, "bse.broadening")
        column.addLayout(form)
        column.addWidget(
            self._note(
                "Uses the k-mesh, screening and quasiparticle energies of the GW run above, "
                "whose bands must include these. Spectra and binding energies converge slowly "
                "with the k-mesh. For a slab the result is its 2D polarizability."
            )
        )
        self.bse_form = form
        mobility_box = QGroupBox("Carrier mobility (EPW)")
        column = QVBoxLayout(mobility_box)
        self._property_check(column, "mobility")
        form = QFormLayout()
        self.mob_carriers = QComboBox(self)
        self.mob_carriers.addItem("Electrons and holes", "both")
        self.mob_carriers.addItem("Electrons", "electrons")
        self.mob_carriers.addItem("Holes", "holes")
        self._field(form, "Carriers", self.mob_carriers, "mobility.carriers")
        self.mob_temperatures = QLineEdit(format_temperatures(defaults.mobility_temperatures), self)
        self.mob_temperatures.setToolTip("A list (100, 300) or a range with its step (100:500:50).")
        self._field(form, "Temperatures (K)", self.mob_temperatures, "mobility.t")
        self.mob_fine = _dspin(0.005, 1.0, defaults.mobility_fine_kspacing, 0.01, 3, self)
        self.mob_fine.setToolTip(
            "Spacing of the interpolated k- and q-mesh (Å⁻¹, with 2π). The mobility converges "
            "slowly with it, and the cost grows fast."
        )
        self._field(form, "Fine mesh spacing (Å⁻¹)", self.mob_fine, "mobility.fine")
        self.mob_window = _dspin(0.05, 5.0, defaults.mobility_window_ev, 0.05, 2, self)
        self._field(form, "Window at the band edge (eV)", self.mob_window, "mobility.window")
        slab = sum(map(bool, self.structure.pbc)) == 2
        self.mob_density = QLineEdit(f"{defaults.mobility_concentration_cm3:g}", self)
        self.mob_sheet = QLineEdit(f"{defaults.mobility_sheet_cm2:g}", self)
        self._field(form, "Carriers (cm⁻³)", self.mob_density, "mobility.concentration")
        self._field(form, "Carriers (cm⁻²)", self.mob_sheet, "mobility.sheet")
        self._show_row(form, self.mob_density, not slab)
        self._show_row(form, self.mob_sheet, slab)
        self.mob_hall = QComboBox(self)
        self.mob_hall.addItem("No", "")
        for axis in "xyz":
            self.mob_hall.addItem(f"Magnetic field along {axis}", axis)
        self._field(form, "Hall mobility", self.mob_hall, "mobility.hall")
        self.mob_impurities = QLineEdit(f"{defaults.mobility_impurities_cm3:g}", self)
        self.mob_impurities.setToolTip(
            "Ionized dopants scatter the carriers too. 0: phonons only. If every carrier comes "
            "from a dopant, this is the carriers' density."
        )
        self._field(form, "Ionized impurities (cm⁻³)", self.mob_impurities, "mobility.impurities")
        self.mob_charge = _dspin(0.0, 10.0, defaults.mobility_impurity_charge, 1.0, 1, self)
        self._field(form, "Impurity charge (e)", self.mob_charge, "mobility.impurity_charge")
        self._show_row(form, self.mob_impurities, not slab)
        self._show_row(form, self.mob_charge, not slab)
        column.addLayout(form)
        column.addWidget(
            self._note(
                "Limited by phonons: electron-phonon coupling on the phonons' q-mesh and the "
                "Wannier functions' k-mesh (set above), interpolated to the fine mesh, then the "
                "Boltzmann equation. For nonmagnetic semiconductors; a slab needs its vacuum "
                "along z and assume_isolated = '2D' (Expert). Takes hours."
            )
        )
        self.mob_form = form
        supercond_box = QGroupBox("Superconductivity (EPW)")
        column = QVBoxLayout(supercond_box)
        self._property_check(column, "superconductivity")
        form = QFormLayout()
        self.sc_muc = _dspin(0.0, 0.9, defaults.supercond_muc, 0.01, 3, self)
        self.sc_muc.setToolTip(
            "The electrons' repulsion, which no step computes: usually 0.10 to 0.16. Tc depends "
            "strongly on it; the results show Tc for any other value."
        )
        self._field(form, "Coulomb pseudopotential μ*", self.sc_muc, "supercond.muc")
        self.sc_gap = QComboBox(self)
        self.sc_gap.addItem("Isotropic Eliashberg equations", "isotropic")
        self.sc_gap.addItem("Anisotropic Eliashberg equations (slow)", "anisotropic")
        self.sc_gap.addItem("No gap, only Tc", "none")
        self._field(form, "Gap", self.sc_gap, "supercond.gap")
        self.sc_temperatures = QLineEdit(format_temperatures(defaults.supercond_temperatures), self)
        self.sc_temperatures.setPlaceholderText("Automatic: up to Tc")
        self.sc_temperatures.setToolTip(
            "Of the gap: a list (2, 4) or a range with its step (1:8:1). Empty: chosen from Tc."
        )
        self._field(form, "Temperatures (K)", self.sc_temperatures, "supercond.t")
        self.sc_fine_k = _dspin(0.01, 1.0, defaults.supercond_fine_kspacing, 0.01, 3, self)
        self.sc_fine_q = _dspin(0.01, 1.0, defaults.supercond_fine_qspacing, 0.01, 3, self)
        for field in (self.sc_fine_k, self.sc_fine_q):
            field.setToolTip(
                "Spacing of the interpolated mesh (Å⁻¹, with 2π). λ converges slowly with both; "
                "the k-mesh becomes a multiple of the q-mesh."
            )
        self._field(form, "Fine k-spacing (Å⁻¹)", self.sc_fine_k, "supercond.fine")
        self._field(form, "Fine q-spacing (Å⁻¹)", self.sc_fine_q, "supercond.fine_q")
        self.sc_smearing = _dspin(0.005, 1.0, defaults.supercond_smearing_ev, 0.01, 3, self)
        self._field(form, "Electron smearing (eV)", self.sc_smearing, "supercond.smearing")
        self.sc_window = _dspin(0.05, 5.0, defaults.supercond_window_ev, 0.05, 2, self)
        self._field(form, "Fermi window (eV)", self.sc_window, "supercond.window")
        column.addLayout(form)
        column.addWidget(
            self._note(
                "For nonmagnetic metals: the Eliashberg function on the fine meshes, Tc from it "
                "(Allen–Dynes) and from the linearized equation, then the gap. Uses the phonons' "
                "q-mesh and the Wannier functions' k-mesh set above. Takes hours."
            )
        )
        self.sc_form = form
        return self._page(
            bands,
            dos,
            densities,
            surface,
            hubbard,
            wannier,
            optics,
            bader,
            transport,
            fermi,
            phonons,
            solvation,
            tddfpt,
            gw_box,
            bse_box,
            mobility_box,
            supercond_box,
            self._note(
                "Each property adds steps that run after the calculation, as one workflow: an "
                "SCF on the relaxed structure first after a relaxation. The preview shows one "
                "tab per step."
            ),
        )

    def _tab_pseudos(self) -> QWidget:
        self.family = QComboBox(self)
        self.family.setAccessibleName("Pseudopotential family")
        self.family.addItem("None: choose from the library", None)
        self.family.setItemData(
            0,
            "The library's own preference per element; cutoffs from the files' suggestions.",
            Qt.ItemDataRole.ToolTipRole,
        )
        self._fill_families()
        #: the family was picked by the user (else it follows core's default_family)
        self._family_by_hand = False
        self.family.currentIndexChanged.connect(self._on_family_changed)
        self.family_note = QLabel(self)
        self.family_note.setWordWrap(True)
        self.family_note.setProperty("role", "muted")
        family_row = QFormLayout()
        family_row.addRow("Family:", self.family)
        family_row.addRow("", self.family_note)
        self.pseudo_table = QTableWidget(len(self.elements), 3)
        self.pseudo_table.setHorizontalHeaderLabels(["Element", "Pseudopotential", "Details"])
        self.pseudo_table.verticalHeader().setVisible(False)
        header = self.pseudo_table.horizontalHeader()
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.pseudo_combos: dict[str, QComboBox] = {}
        for row, el in enumerate(self.elements):
            self.pseudo_table.setCellWidget(row, 0, QLabel(f"  {el}"))
            combo = QComboBox()
            combo.setAccessibleName(f"Pseudopotential for {el}")
            self._fill_candidates(combo, el)
            combo.currentIndexChanged.connect(lambda _i, el=el: self._on_pseudo_changed(el))
            self.pseudo_combos[el] = combo
            self.pseudo_table.setCellWidget(row, 1, combo)
            self.pseudo_table.setItem(row, 2, QTableWidgetItem())
        self._choose_default_pseudos()
        self.get_pseudos_button = QPushButton("Get Pseudopotentials…", self)
        self.get_pseudos_button.setToolTip(
            "Open the pseudopotential library, which downloads tested files for most elements"
        )
        self.get_pseudos_button.setAutoDefault(False)
        self.get_pseudos_button.clicked.connect(self.pseudos_requested)
        get_row = QWidget(self)
        get_layout = QHBoxLayout(get_row)
        get_layout.setContentsMargins(0, 0, 0, 0)
        get_layout.addWidget(self.get_pseudos_button)
        get_layout.addStretch(1)
        self.library_note = self._note("")
        self._update_library_note()
        issue = QLabel()
        issue.setWordWrap(True)
        issue.hide()
        self._issue_labels["pseudos"] = issue
        self._update_family_note()
        return self._page(
            family_row,
            self.pseudo_table,
            issue,
            get_row,
            self.library_note,
        )

    def _update_library_note(self) -> None:
        dirs = ", ".join(str(d) for d in self.library.dirs) or "(none)"
        self.library_note.setText(
            f"Library: {dirs} ({len(self.library)} files). Defaults prefer files of the "
            f"selected functional ({DEFAULT_PSEUDO_FUNCTIONAL} if it comes from the "
            "pseudopotentials) with suggested cutoffs, PAW before ultrasoft before "
            "norm-conserving. Hybrids (PBE0, HSE) use their parent functional's files and "
            "prefer norm-conserving ones. A family's files (matched by md5) come first, "
            "with the family's tested cutoffs. Change the directories in Preferences; "
            "download PseudoDojo metadata in Tools → Pseudopotential Library → Families."
        )

    def _fill_candidates(self, combo: QComboBox, element: str) -> None:
        """The library's files for ``element``."""
        candidates = self.library.for_element(element)
        if not candidates:
            combo.addItem("— none found —", None)
        for info in candidates:
            combo.addItem(info.filename, info)
            combo.setItemData(
                combo.count() - 1,
                f"{info.path}\n{info.describe()}",
                Qt.ItemDataRole.ToolTipRole,
            )

    def set_library(self, library: PseudoLibrary) -> None:
        """Offer the files of ``library`` (files were downloaded meanwhile). The user's own
        picks stay when it still has them; the other elements get the default choice."""
        chosen = {el: p.path for el, p in self.selected_pseudos().items() if p is not None}
        family = self.family.currentData()
        self.library = library
        self.family.blockSignals(True)
        while self.family.count() > 1:
            self.family.removeItem(1)
        self._fill_families()
        self.family.blockSignals(False)
        self._set_family(family)
        self._choosing = True
        for el, combo in self.pseudo_combos.items():
            combo.clear()
            self._fill_candidates(combo, el)
            paths = [
                p.path if isinstance(p := combo.itemData(i), PseudoInfo) else None
                for i in range(combo.count())
            ]
            if el in self._pseudos_by_hand and chosen.get(el) in paths:
                combo.setCurrentIndex(paths.index(chosen[el]))
            else:
                self._pseudos_by_hand.discard(el)
        self._choosing = False
        self._choose_default_pseudos()
        self._update_family_note()
        self._update_library_note()
        self.refresh()

    def _fill_families(self) -> None:
        """One entry per family; those whose metadata is missing are shown disabled."""
        self._families: dict[str, PseudoFamily] = {}
        model = self.family.model()
        for spec in FAMILIES:
            if not family_available(spec.key):
                self.family.addItem(f"{spec.label}: not downloaded", spec.key)
                item = model.item(self.family.count() - 1)  # type: ignore[attr-defined]
                item.setEnabled(False)
                item.setToolTip("Download it in Tools → Pseudopotential Library → Families.")
                continue
            try:
                family = load_family(spec.key)
            except FamilyError as exc:
                self.family.addItem(f"{spec.label}: unusable", spec.key)
                item = model.item(self.family.count() - 1)  # type: ignore[attr-defined]
                item.setEnabled(False)
                item.setToolTip(str(exc))
                continue
            self._families[spec.key] = family
            have = coverage(self.library, family, self.elements)
            self.family.addItem(
                f"{spec.label}: {len(have.present)}/{len(self.elements)} elements in the library",
                spec.key,
            )
            self.family.setItemData(
                self.family.count() - 1, spec.citation, Qt.ItemDataRole.ToolTipRole
            )

    def selected_family(self) -> PseudoFamily | None:
        key = self.family.currentData() if hasattr(self, "family") else None
        return self._families.get(key) if key else None

    def _set_family(self, key: str | None) -> None:
        """Show ``key`` (None: no family) without re-choosing the pseudopotentials."""
        index = self.family.findData(key) if key in self._families else 0
        self.family.blockSignals(True)
        self.family.setCurrentIndex(max(index, 0))
        self.family.blockSignals(False)
        self._update_family_note()

    def _on_family_changed(self) -> None:
        # choosing a family is an explicit choice for every element: it replaces picks by hand
        self._family_by_hand = True
        self._pseudos_by_hand.clear()
        self._choose_default_pseudos()
        self._update_family_note()

    def _update_family_note(self) -> None:
        family = self.selected_family()
        if family is None:
            self.family_note.hide()
            return
        have = coverage(self.library, family, self.elements)
        missing = [el for el in self.elements if el not in have.present]
        text = f"Cite: {family.spec.citation}."
        if missing:
            files = ", ".join(
                f"{el}: {family.entries[el].filename}" if el in family.entries else f"{el}: none"
                for el in missing
            )
            text = (
                f"Not in the library ({files}): Get Pseudopotentials downloads the "
                f"family's files. {text}"
            )
        self.family_note.setText(text)
        self.family_note.show()

    def _tab_resources(self) -> QWidget:
        form = QFormLayout()
        self.target = _combo(
            [
                ("local", "This computer"),
                *((f"cluster:{n}", f"Cluster {n} (Slurm)") for n in sorted(self.config.clusters)),
                ("export", "Export only (run elsewhere)"),
            ],
            self,
        )
        self._field(form, "Run on", self.target)
        cpus = os.cpu_count() or 1
        self._local_cpus = max(1, cpus)
        self.nprocs = _ispin(1, max(1, cpus), min(self.config.default_nprocs, cpus), self)
        self._field(form, "MPI processes", self.nprocs, "resources.nprocs")
        self.npool = _ispin(1, 1024, 1, self)
        self._field(form, "k-point pools (-nk)", self.npool, "resources.npool")
        self.threads = _ispin(1, max(1, cpus), 1, self)
        self._field(form, "OpenMP threads per process", self.threads)
        self.command_label = QLabel()
        self.command_label.setFont(monospace_font())
        self.command_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._field(form, "Command", self.command_label)

        # the Slurm settings of a cluster target, prefilled from its profile
        self.cluster_box = QGroupBox("Slurm job", self)
        slurm = QFormLayout(self.cluster_box)
        self.time_limit = QLineEdit(self.cluster_box)
        self.time_limit.setPlaceholderText("e.g. 24:00:00 or 1-00:00:00")
        self._field(slurm, "Time limit", self.time_limit, "resources.time_limit")
        self.partition = QLineEdit(self.cluster_box)
        self.partition.setPlaceholderText("Empty: the site's default")
        self._field(slurm, "Partition", self.partition)
        self.account = QLineEdit(self.cluster_box)
        self._field(slurm, "Account", self.account)
        self.qos = QLineEdit(self.cluster_box)
        self._field(slurm, "QOS", self.qos)
        self.nodes = _ispin(0, 4096, 0, self.cluster_box)
        self.nodes.setSpecialValueText("automatic")
        self.nodes.setToolTip(
            "Automatic: enough nodes for the MPI processes at the profile's ranks per node"
        )
        self._field(slurm, "Nodes", self.nodes)
        self.cluster_box.hide()
        self._cluster_name: str | None = None
        self.target.currentIndexChanged.connect(self._on_target_changed)
        return self._page(form, self.cluster_box)

    def _tab_expert(self) -> QWidget:
        page = QWidget()
        self._expert_page = page
        column = QVBoxLayout(page)
        column.setContentsMargins(12, 12, 12, 12)
        column.setSpacing(8)
        if self.schema is None:
            column.addWidget(self._note("No pw.x input schema is available."))
            column.addStretch(1)
            return page
        self.expert_browser = VariableBrowser(self.schema, page, include_cards=False)
        self.expert_browser.currentVariableChanged.connect(self._on_expert_variable)
        column.addWidget(self.expert_browser, 3)

        row = QHBoxLayout()
        self.expert_target = QLabel("Select a variable", page)
        self.expert_value = QLineEdit(page)
        self.expert_value.setAccessibleName("Override value")
        self.expert_value.setEnabled(False)
        self.expert_value.returnPressed.connect(self._set_override)
        self.expert_set = QPushButton("Set", page)
        self.expert_set.setEnabled(False)
        self.expert_set.clicked.connect(self._set_override)
        self.expert_browser.variableActivated.connect(lambda _var: self.expert_value.setFocus())
        row.addWidget(self.expert_target)
        row.addWidget(self.expert_value, 1)
        row.addWidget(self.expert_set)
        column.addLayout(row)
        self.expert_feedback = QLabel(page)
        self.expert_feedback.setWordWrap(True)
        self.expert_feedback.hide()
        column.addWidget(self.expert_feedback)

        heading = QLabel("Overrides", page)
        heading.setProperty("role", "heading")
        column.addWidget(heading)
        holder = QWidget(page)
        holder_column = QVBoxLayout(holder)
        holder_column.setContentsMargins(0, 0, 0, 0)
        holder_column.setSpacing(2)
        self.overrides_table = QTableWidget(0, 2, holder)
        self.overrides_table.setHorizontalHeaderLabels(["Variable", "Value"])
        self.overrides_table.horizontalHeader().setStretchLastSection(True)
        self.overrides_table.verticalHeader().hide()
        self.overrides_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.overrides_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.overrides_table.setAccessibleName("Overrides")
        self.overrides_table.setMaximumHeight(150)
        self.overrides_table.cellDoubleClicked.connect(self._edit_override)
        holder_column.addWidget(self.overrides_table)
        overrides_issue = QLabel(holder)
        overrides_issue.setWordWrap(True)
        overrides_issue.hide()
        holder_column.addWidget(overrides_issue)
        self._issue_labels["expert.overrides"] = overrides_issue
        column.addWidget(holder, 1)
        buttons = QHBoxLayout()
        self.remove_override_button = QPushButton("Remove", page)
        self.remove_override_button.clicked.connect(self._remove_override)
        buttons.addWidget(self.remove_override_button)
        buttons.addStretch(1)
        column.addLayout(buttons)
        column.addWidget(
            self._note(
                f"All pw.x namelist variables of QE {self.schema.qe_version}, documented from "
                "Quantum ESPRESSO's own input definitions. Overrides replace the values from the "
                "other sections. ibrav, nat, ntyp, pseudo_dir and the cell (celldm, A…cosBC) are "
                "managed by PWGui. Arrays are set in their sections."
            )
        )
        return page

    def _preview_pane(self) -> QWidget:
        pane = QWidget(self)
        column = QVBoxLayout(pane)
        column.setContentsMargins(0, 0, 0, 0)
        heading = QLabel("Input preview")
        heading.setProperty("role", "heading")
        self.preview = self._preview_text("Input preview")
        #: the calculation's input first, then one tab per workflow step
        self.preview_tabs = QTabWidget(self)
        self.preview_tabs.setDocumentMode(True)
        self.preview_tabs.addTab(self.preview, "pw.x")
        issues_heading = QLabel("Issues")
        issues_heading.setProperty("role", "heading")
        self.issues = QListWidget()
        self.issues.setAccessibleName("Issues")
        self.issues.setMaximumHeight(140)
        self.issues.setWordWrap(True)
        self.issues.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.issues.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.issues.itemActivated.connect(self._jump_to_issue)
        column.addWidget(heading)
        column.addWidget(self.preview_tabs, 1)
        column.addWidget(issues_heading)
        column.addWidget(self.issues)
        column.addWidget(
            self._note(
                "Written by PWGui's pw.x writer. Inputs with errors are shown for reference but "
                "cannot be exported or run."
            )
        )
        return pane

    @staticmethod
    def _preview_text(name: str) -> QPlainTextEdit:
        text = QPlainTextEdit()
        text.setReadOnly(True)
        text.setFont(monospace_font())
        text.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        text.setAccessibleName(name)
        return text

    # ================================================================== behavior
    def _connect_all(self) -> None:
        schedule: Callable[..., None] = lambda *_: self._timer.start()  # noqa: E731
        for combo in self.findChildren(QComboBox):
            combo.currentIndexChanged.connect(schedule)
        for dspin in self.findChildren(QDoubleSpinBox):
            dspin.valueChanged.connect(schedule)
        for ispin in self.findChildren(QSpinBox):
            ispin.valueChanged.connect(schedule)
        expert = getattr(self, "_expert_page", None)
        for edit in self.findChildren(QLineEdit):
            if expert is not None and expert.isAncestorOf(edit):
                continue  # search and value entry do not change the input until "Set"
            edit.textChanged.connect(schedule)
        for check in self.property_checks.values():
            check.toggled.connect(schedule)
            check.toggled.connect(self._on_properties_changed)
        self.property_checks["hubbard_u"].toggled.connect(self._on_hubbard_u_toggled)
        for check in self.scan_checks.values():
            check.toggled.connect(schedule)
        self.calc_type.currentIndexChanged.connect(self._on_calc_type_changed)
        self.study_start.currentIndexChanged.connect(self._on_calc_type_changed)
        self.neb_ends.currentIndexChanged.connect(self._on_calc_type_changed)
        self.neb_final.currentIndexChanged.connect(self._show_final)
        for box in (self.neb_keep_order, self.neb_climbing):
            box.toggled.connect(schedule)
        self.neb_keep_order.toggled.connect(self._show_final)
        self.precision.currentIndexChanged.connect(self._apply_precision_level)
        self.functional.currentIndexChanged.connect(self._choose_default_pseudos)
        self.occupations.currentIndexChanged.connect(self._on_occupations_changed)
        self.kmode.currentIndexChanged.connect(self._on_kmode_changed)

    def _apply_precision_level(self) -> None:
        """Set the fields a precision level controls (core values; the user may edit them)."""
        options = CalcOptions(
            precision=self.precision.currentData(),
            pseudo_family=self.family.currentData() or None if hasattr(self, "family") else None,
        )
        level = options.level
        selected = {el: p for el, p in self.selected_pseudos().items() if p is not None}
        ecutwfc, ecutrho, _missing = cutoffs(selected, options)
        self.ecutwfc.setValue(ecutwfc)
        self.ecutrho.setValue(ecutrho)
        tested = {
            el: found
            for el, p in selected.items()
            if (found := recommended_cutoffs(p, options.pseudo_family)) is not None
        }
        base = suggested_cutoffs(
            with_recommended_cutoffs(p, options.pseudo_family) for p in selected.values()
        )
        text = f"Suggested by the pseudopotentials: {base.ecutwfc:.0f} / {base.ecutrho:.0f} Ry"
        if tested:
            names = " and ".join(sorted({spec.label for spec, _entry in tested.values()}))
            untested = [el for el in selected if el not in tested]
            if untested:
                text += (
                    f" (tested by {names} for {', '.join(tested)}; "
                    f"file hints for {', '.join(untested)})"
                )
            else:
                text += f" (tested by {names})"
        if base.missing:
            text += f"; no suggestion in {', '.join(base.missing)}, generic values used"
        if not selected:
            text = "No pseudopotentials selected: generic cutoffs."
        self.cutoff_source.setText(f"{text} (×{level.cutoff_factor:g} for this level).")
        self.kspacing.setValue(level.kspacing)
        self.fmax.setValue(level.fmax_ev_ang)
        nat = self.structure.nat
        # Shown in eV, but left to core (None) until edited, so the input matches `pwgui input`.
        self._set_level_value(self.conv_thr, level.conv_thr_ry_per_atom * nat * RY_EV)
        self._set_level_value(self.energy_thr, level.energy_ev_per_atom * nat)

    # ---------------------------------------------- numbers that follow the level until edited
    def _number_edit(self) -> QLineEdit:
        edit = QLineEdit(self)
        validator = QDoubleValidator(0.0, 1e3, 20, edit)
        validator.setNotation(QDoubleValidator.Notation.ScientificNotation)
        edit.setValidator(validator)
        return edit

    def _set_level_value(self, edit: QLineEdit, value: float) -> None:
        text = f"{value:.3g}"
        self._level_text[edit] = text
        edit.setText(text)

    def _edited_value(self, edit: QLineEdit) -> float | None:
        """None while the field shows the precision level's value, else the number typed."""
        text = edit.text().strip()
        if text == self._level_text.get(edit):
            return None
        try:
            return float(text)
        except ValueError:
            return None

    def _bad_numbers(self) -> list[Issue]:
        issues = []
        for edit, where, what in (
            (self.conv_thr, "electrons.conv_thr", "SCF convergence threshold"),
            (self.energy_thr, "control.etot_conv_thr", "energy threshold"),
        ):
            try:
                ok = float(edit.text()) > 0
            except ValueError:
                ok = False
            if not ok:
                issues.append(
                    Issue(
                        "error",
                        "input.not_a_number",
                        f"The {what} must be a positive number in eV, e.g. 1e-5.",
                        where,
                    )
                )
        return issues

    def _on_calc_type_changed(self) -> None:
        calc = self.calc_type.currentData()
        if calc in SHORTCUTS:  # an SCF with the properties ticked
            for prop in SHORTCUTS[calc]:
                self.property_checks[prop].setChecked(True)
            self.calc_type_note.setText(
                f"An SCF with {', '.join(PROPERTY_TEXT[p].lower() for p in SHORTCUTS[calc])} "
                "ticked under Properties."
            )
            self.calc_type_note.show()
            self.calc_type.setCurrentIndex(self.calc_type.findData("scf"))
            return
        study = STUDY_TYPES.get(calc)
        self.study_panel.setVisible(study is not None)
        self.scan_box.setVisible(study == "convergence")
        self.start_box.setVisible(study in EQUILIBRIUM_STUDIES)
        self.eos_box.setVisible(study in ("eos", "qha"))
        self.eos_box.setTitle("Volumes" if study == "qha" else "Equation of state")
        self.elastic_box.setVisible(study == "elastic")
        self.neb_box.setVisible(study == "neb")
        self.phonopy_box.setVisible(study in ("phonopy", "qha", "phono3py"))
        conductivity = study == "phono3py"
        self.phonopy_box.setTitle(
            "Displaced supercells" if conductivity else "Phonons by finite displacements"
        )
        self.phonopy_form.setRowVisible(self.phonon_displacement, not conductivity)
        self.phonopy_form.setRowVisible(self.conductivity_displacement, conductivity)
        self.phonopy_form.setRowVisible(self.conductivity_runs, conductivity)
        self.phonopy_note.setText(
            "Moves every atom in a random direction, in several supercells, and fits the force "
            "constants to the forces. The runs are large and many: use a cluster if you can."
            if conductivity
            else "Moves one atom at a time in a supercell and reads the forces. Works with every "
            "functional, also the hybrids and meta-GGAs that ph.x refuses."
        )
        self.study_relax.setEnabled(study not in ("phonopy", "phono3py"))  # they never relax
        if study is not None:
            self.calc_type_note.setText(
                "One workflow: both ends of the path, then neb.x between them."
                if study == "neb"
                else "A scan: one workflow of runs, one after another. Properties are computed "
                "in a calculation of their own."
            )
            self.calc_type_note.show()
        if study in EQUILIBRIUM_STUDIES:
            calc = self.study_start.currentData()  # its settings: relaxation, cell
        elif study == "neb":
            calc = self.neb_ends.currentData()
        self.relax_box.setEnabled(calc in RELAX_TYPES or calc in CELL_TYPES)
        for field in (self.fmax, self.energy_thr, self.ion_dynamics, self.relax_steps):
            field.setEnabled(calc in RELAX_TYPES)  # vc-md uses the cell's fields only
        self.md_box.setEnabled(calc in MD_TYPES)
        self.cell_dofree.setEnabled(calc in CELL_TYPES)
        self.press.setEnabled(calc in CELL_TYPES)

    def _on_hubbard_u_toggled(self, on: bool) -> None:
        """Hubbard U needs manifolds: with none listed, turn DFT+U on with the d and f
        manifolds at U = 0 (U from the plain functional), where they can be edited."""
        if not on or self.hubbard_spec() is not None:
            return
        defaults = default_manifolds(self.structure)
        if not defaults:
            return
        self.hubbard_table.setRowCount(0)
        self.hubbard_box.setChecked(True)
        for kind, manifold in defaults:
            self.add_hubbard_row(kind, manifold, 0.0)

    def _on_properties_changed(self) -> None:
        """Settings of unticked properties are disabled (they would not be used)."""
        checks = self.property_checks
        for form, props in (
            # they share the path
            (
                self.bands_form,
                ("bands", "phonons", "gw", "bse", "mobility", "superconductivity"),
            ),
            (self.ph_form, ("phonons", "vibrations", "mobility", "superconductivity")),
            (self.dos_form, ("dos", "pdos")),
            (self.wf_form, ("work_function",)),
            (self.hp_form, ("hubbard_u",)),
            # all build Wannier functions
            (self.w90_form, ("wannier", "mobility", "superconductivity")),
            (self.optics_form, ("optics",)),
            (self.solvent_form, ("solvation",)),
            (self.td_form, ("tddfpt", "eels")),
            (self.tr_form, ("transport",)),
            (self.fs_form, ("fermi_surface",)),
            (self.gw_form, ("gw", "bse")),  # the BSE runs on the GW step
            (self.bse_form, ("bse",)),
            (self.mob_form, ("mobility",)),
            (self.sc_form, ("superconductivity",)),
        ):
            used = any(checks[p].isChecked() for p in props)  # type: ignore[index]
            for row in range(form.rowCount()):
                for role in (QFormLayout.ItemRole.LabelRole, QFormLayout.ItemRole.FieldRole):
                    item = form.itemAt(row, role)
                    widget = item.widget() if item is not None else None
                    if widget is not None:
                        widget.setEnabled(used)
        own_terms = checks["solvation"].isChecked() and not self.solvent_fitted.isChecked()
        self.solvent_tension.setEnabled(own_terms)
        self.solvent_pressure.setEnabled(own_terms)
        for field in self._phonon_only:  # the molecule has no q-mesh and its own sum rule
            field.setEnabled(
                any(checks[p].isChecked() for p in ("phonons", "mobility", "superconductivity"))
            )
        if not any(c.isChecked() for c in checks.values()) and self.study() is None:
            self.calc_type_note.hide()

    def set_calculation_type(self, value: str) -> None:
        """Pick a calculation type (pw.x's, a shortcut such as "bands", or a study)."""
        self._select(self.calc_type, value)

    def study(self) -> StudyKind | None:
        """The scan the calculation type asks for (None: a calculation of its own)."""
        return STUDY_TYPES.get(self.calc_type.currentData())

    def scan_options(self) -> ScanOptions:
        ticked = tuple(p for p, check in self.scan_checks.items() if check.isChecked())
        relax = self.study_relax.currentData()
        return dataclasses.replace(
            self._scan,
            convergence=ticked,
            volume_range=round(self.eos_range.value() / 100, 6),
            volume_points=self.eos_points.value(),
            relax_ions=None if relax == "auto" else relax == "yes",
            strain_magnitudes=tuple(float(m) for m in str(self.strains.currentData()).split(",")),
            neb=NebOptions(
                images=self.neb_images.value(),
                climbing=self.neb_climbing.isChecked(),
                interpolation=self.neb_interpolation.currentData(),
                fmax_ev_ang=round(self.neb_fmax.value(), 6),
                max_steps=self.neb_steps.value(),
            ),
            neb_final=self.final_structure(),
            neb_keep_order=self.neb_keep_order.isChecked(),
            phonon_supercell=None if self.phonon_auto.isChecked() else self._repeats(),
            phonon_width=round(self.phonon_width.value(), 6),
            phonon_displacement=round(self.phonon_displacement.value(), 6),
            conductivity_displacement=round(self.conductivity_displacement.value(), 6),
            conductivity_runs=self.conductivity_runs.value() or None,
        )

    def _repeats(self) -> tuple[int, int, int]:
        a, b, c = (box.value() for box in self.phonon_repeats)
        return a, b, c

    def _update_phonopy(self) -> None:
        """Show the supercell that the width gives, and its size."""
        auto = self.phonon_auto.isChecked()
        self.phonon_width.setEnabled(auto)
        for box in self.phonon_repeats:
            box.setEnabled(not auto)
        if auto:
            wanted = supercell_for(self.structure, self.phonon_width.value())
            for box, n in zip(self.phonon_repeats, wanted, strict=True):
                box.blockSignals(True)
                box.setValue(n)
                box.blockSignals(False)
        a, b, c = self._repeats()
        atoms = a * b * c * self.structure.nat
        text = f"Each run has {atoms} atoms."
        if atoms > MANY_ATOMS:
            text += " Warning: that is large; consider a cluster or a smaller supercell."
        self.phonon_size.setText(text)

    # ------------------------------------------------------------------ the other end of a path
    def final_structure(self) -> Structure | None:
        """The final structure chosen for a transition state."""
        index = self.neb_final.currentData()
        return None if index is None else self._neb_finals[index]

    def add_final_structures(self, structures: Sequence[tuple[str, Structure]]) -> None:
        """Offer ``(name, structure)`` as the final structure (nothing is chosen)."""
        for name, structure in structures:
            self.neb_final.addItem(name, len(self._neb_finals))
            self._neb_finals.append(structure)

    def set_final_structure(self, structure: Structure, name: str = "") -> None:
        """Choose the final structure (added to the list when it is not there)."""
        if structure not in self._neb_finals:
            self.add_final_structures([(name or structure.label or structure.formula, structure)])
        index = self._neb_finals.index(structure)
        self.neb_final.setCurrentIndex(self.neb_final.findData(index))

    def ask_final_file(self) -> str:
        """The file of the final structure (tests patch this)."""
        path, _ = QFileDialog.getOpenFileName(self, "Final structure of the path")
        return path

    def _choose_final_file(self) -> None:
        if not (path := self.ask_final_file()):
            return
        try:
            self.set_final_structure(read_structure(path), Path(path).name)
        except StructureError as exc:
            self.neb_note.setText(f"Error: {exc}")

    def _show_final(self) -> None:
        """How the atoms of the two ends pair up."""
        final = self.final_structure()
        text = ""
        if final is not None:
            try:
                matched = match_final(self.structure, final, self.neb_keep_order.isChecked())
            except StructureError as exc:
                text = f"Error: {exc}"
            else:
                d = np.linalg.norm(matched.positions - self.structure.positions, axis=1)
                far = int(np.argmax(d))
                text = (
                    f"{int(np.sum(d > MIN_DISPLACEMENT_ANG))} of {len(d)} atoms move; "
                    f"{self.structure.kinds[far]} (atom {far + 1}) moves most, by {d[far]:.2f} Å."
                )
        self.neb_note.setText(text)

    def _calculation(self) -> str:
        """pw.x's calculation: the type's, or a study's starting calculation."""
        study = self.study()
        if study in EQUILIBRIUM_STUDIES:
            return str(self.study_start.currentData())
        if study == "neb":
            return str(self.neb_ends.currentData())
        return "scf" if study else str(self.calc_type.currentData())

    def properties(self) -> tuple[Property, ...]:
        """The ticked properties that the calculation allows, in recipe order."""
        return tuple(
            p
            for p in PROPERTIES
            if self.property_checks[p].isChecked() and self.property_checks[p].isEnabled()
        )

    def post_options(self) -> PostOptions:
        axis = self.wf_axis.currentData()
        fitted = self.solvent_fitted.isChecked()
        return dataclasses.replace(
            self._post,  # what no field shows (Bader's algorithm, Wannier90 keywords, …)
            path_density=self.path_density.value(),
            path=self.path_edit.text().strip() or None,
            nscf_kspacing=self.nscf_kspacing.value() or None,
            nscf_occupations=self.nscf_occupations.currentData(),
            dos_step_ev=self.dos_step.value() or None,
            dos_broadening_ev=self.dos_broadening.value() or None,
            work_function_axis=int(axis) if axis else None,
            hp_q_spacing=self.hp_q_spacing.value(),
            hp_conv_thr_chi=float(self.hp_conv_thr_chi.currentData()),
            optics_kspacing=self.optics_kspacing.value(),
            optics_wmax_ev=self.optics_wmax.value(),
            optics_nw=self.optics_nw.value(),
            optics_smear_ev=self.optics_smear.value(),
            optics_nbnd=self.optics_nbnd.value() or None,
            phonon_qspacing=self.ph_qspacing.value(),
            phonon_dos_qspacing=self.ph_dos_qspacing.value(),
            phonon_tr2=float(self.ph_tr2.currentData()),
            phonon_mixing=None if self.ph_mixing.value() == PH_MIXING else self.ph_mixing.value(),
            phonon_asr=self.ph_asr.currentData(),
            gw_kspacing=self.gw_kspacing.value(),
            gw_nbnd=self.gw_nbnd.value() or None,
            gw_block_ry=self.gw_block.value(),
            gw_valence=self.gw_valence.value(),
            gw_conduction=self.gw_conduction.value(),
            gw_terminator=self.gw_terminator.isChecked(),
            gw_check=self.gw_check.isChecked(),
            mobility_carriers=self.mob_carriers.currentData(),
            mobility_temperatures=self._temperatures(self.mob_temperatures),
            mobility_fine_kspacing=self.mob_fine.value(),
            mobility_window_ev=self.mob_window.value(),
            mobility_concentration_cm3=self._density(self.mob_density),
            mobility_sheet_cm2=self._density(self.mob_sheet),
            mobility_hall=self.mob_hall.currentData(),
            mobility_impurities_cm3=self._density(self.mob_impurities),
            mobility_impurity_charge=self.mob_charge.value(),
            supercond_muc=self.sc_muc.value(),
            supercond_gap=self.sc_gap.currentData(),
            supercond_temperatures=self._gap_temperatures(),
            supercond_fine_kspacing=self.sc_fine_k.value(),
            supercond_fine_qspacing=self.sc_fine_q.value(),
            supercond_smearing_ev=self.sc_smearing.value(),
            supercond_window_ev=self.sc_window.value(),
            bse_valence=self.bse_valence.value(),
            bse_conduction=self.bse_conduction.value(),
            bse_solver=self.bse_solver.currentData(),
            bse_wmax_ev=self.bse_wmax.value(),
            bse_broadening_ev=self.bse_broadening.value(),
            transport_kspacing=self.tr_kspacing.value(),
            fermi_kspacing=self.fs_kspacing.value(),
            transport_multiplier=self.tr_multiplier.value(),
            transport_window_ev=self.tr_window.value(),
            transport_temperatures=self._temperatures(self.tr_temperatures),
            solvent_model=self.solvent_model.currentData(),
            solvent_permittivity=self.solvent_permittivity.value(),
            solvent_surface_tension=None if fitted else self.solvent_tension.value(),
            solvent_pressure=None if fitted else self.solvent_pressure.value(),
            solvent_relax=self.solvent_relax.isChecked(),
            tddfpt_itermax=self.td_itermax.value(),
            tddfpt_wmax_ev=self.td_wmax.value(),
            tddfpt_step_ev=self.td_step.value(),
            tddfpt_smear_ev=self.td_smear.value(),
            eels_q=(self.eels_q[0].value(), self.eels_q[1].value(), self.eels_q[2].value()),
            wannier_mode=self.w90_mode.currentData(),
            wannier_num_wann=self.w90_num_wann.value() or None,
            wannier_kspacing=self.w90_kspacing.value(),
            wannier_fit=self.w90_fit.isChecked(),
            wannier_mu_ev=self.w90_mu.value(),
            wannier_sigma_ev=self.w90_sigma.value(),
            wannier_projections=tuple(
                s.strip() for s in self.w90_projections.text().split(";") if s.strip()
            ),
        )

    def workflow(self) -> Workflow | None:
        """The workflow Run would start (None without properties or a study). Raises PwguiError
        for one that cannot be planned."""
        options = self.options()
        if not options.properties and options.study is None:
            return None
        name = self.title_edit.text() or self.structure.label or self.structure.formula
        return plan_from_options(self.calculation(), options, name)

    def _on_occupations_changed(self) -> None:
        smearing = self.occupations.currentData() == "smearing"
        self.smearing.setEnabled(smearing)
        self.degauss.setEnabled(smearing)

    def _on_kmode_changed(self) -> None:
        mode = self.kmode.currentData()
        if mode == "mesh" and self.kspacing.isEnabled():  # start from the spacing's mesh
            for spin, n in zip(self.kmesh_spins, self.kmesh(), strict=True):
                spin.setValue(n)
        self.kspacing.setEnabled(mode == "spacing")
        self.kmesh_row.setEnabled(mode == "mesh")

    def kmesh(self) -> tuple[int, int, int]:
        """The mesh of the k-point spacing (what "From the k-point spacing" uses)."""
        return mesh_from_spacing(self.structure.cell, self.kspacing.value(), self.structure.pbc)

    def kpoints(self) -> KPoints | None:
        """Explicit k-points for the mode, or None (from the spacing)."""
        mode = self.kmode.currentData()
        if mode == "mesh":
            n = tuple(spin.value() for spin in self.kmesh_spins)
            shift = tuple(int(c) for c in self.kshift.currentData())
            return KMesh((n[0], n[1], n[2]), (shift[0], shift[1], shift[2]))
        if mode == "gamma":
            return KGamma()
        if mode == "list":
            return self._klist
        return None

    def selected_pseudos(self) -> dict[str, PseudoInfo | None]:
        """Element → selected pseudopotential (None if none is available)."""
        result: dict[str, PseudoInfo | None] = {}
        for el, combo in getattr(self, "pseudo_combos", {}).items():
            info = combo.currentData()
            result[el] = info if isinstance(info, PseudoInfo) else None
        return result

    def pseudos(self) -> dict[str, str]:
        return {el: p.filename if p else "" for el, p in self.selected_pseudos().items()}

    def options(self) -> CalcOptions:
        """The settings as core options (eV, Å, fs, GPa): the dialog is a view of them."""
        overrides: dict[str, dict[str, Any]] = {}
        for (namelist, name), value in self.overrides.items():
            overrides.setdefault(namelist, {})[name] = value
        return CalcOptions(
            kpoints=self.kpoints(),
            hubbard=self.hubbard_spec(),
            per_kind={var: dict(values) for var, values in self.per_kind.items()},
            calculation=self._calculation(),  # type: ignore[arg-type]
            study=self.study(),
            scan=self.scan_options(),
            precision=self.precision.currentData(),
            title=self.title_edit.text(),
            prefix=self.prefix_edit.text() or DEFAULT_PREFIX,
            ecutwfc_ry=self.ecutwfc.value(),
            ecutrho_ry=self.ecutrho.value(),
            kspacing=self.kspacing.value(),
            functional=self.functional.currentData() or None,
            pseudo_family=self.family.currentData() or None,
            spin=self.spin.currentData(),
            occupations=self.occupations.currentData(),
            smearing=self.smearing.currentData(),
            degauss_ev=self.degauss.value(),
            vdw=self.vdw.currentData() or None,
            charge=self.charge.value(),
            dipole_correction=self.dipole.currentData(),
            scf=ScfOptions(
                conv_thr_ev=self._edited_value(self.conv_thr),
                mixing_beta=self.mixing_beta.value(),
                mixing_mode=self.mixing_mode.currentData(),
                max_steps=self.maxstep.value(),
                diagonalization=self.diago.currentData(),
            ),
            relax=RelaxOptions(
                fmax_ev_ang=self.fmax.value(),
                energy_ev=self._edited_value(self.energy_thr),
                algorithm=self.ion_dynamics.currentData(),
                cell=self.cell_dofree.currentData(),
                press_gpa=self.press.value(),
                max_steps=self.relax_steps.value(),
            ),
            md=MdOptions(
                dt_fs=self.dt.value(),
                steps=self.nstep.value(),
                thermostat=self.thermostat.currentData(),
                temperature_k=self.tempw.value(),
                coupling_fs=self.coupling.value(),
            ),
            post=self.post_options(),
            properties=self.properties(),
            overrides=overrides,
        )

    # ------------------------------------------------------------------ the inverse: show options
    @staticmethod
    def _select(combo: QComboBox, value: Any) -> None:
        """Select ``value`` by item data (case-insensitive for text); unknown text is added."""
        index = combo.findData(value)
        if index < 0 and isinstance(value, str):
            matches = [
                i for i in range(combo.count()) if str(combo.itemData(i)).lower() == value.lower()
            ]
            index = matches[0] if matches else -1
            if index < 0:
                combo.addItem(value, value)
                index = combo.count() - 1
        if index >= 0:
            combo.setCurrentIndex(index)

    @staticmethod
    def _number_text(value: float) -> str:
        text = f"{value:g}"
        return text if float(text) == value else repr(value)

    def set_options(self, options: CalcOptions) -> None:
        """Show ``options``: the inverse of :meth:`options` (``set_options(options())`` keeps
        the dialog as it is). Pseudopotentials are set separately (:meth:`set_calculation`)."""
        self._select(self.calc_type, options.study or options.calculation)
        scan = self._scan = options.scan
        for parameter, check in self.scan_checks.items():
            check.setChecked(parameter in scan.convergence)
        if options.study in EQUILIBRIUM_STUDIES:
            self._select(self.study_start, options.calculation)
        if options.study == "neb":
            self._select(self.neb_ends, options.calculation)
        self.neb_images.setValue(scan.neb.images)
        self.neb_climbing.setChecked(scan.neb.climbing)
        self._select(self.neb_interpolation, scan.neb.interpolation)
        self.neb_fmax.setValue(scan.neb.fmax_ev_ang)
        self.neb_steps.setValue(scan.neb.max_steps)
        self.neb_keep_order.setChecked(scan.neb_keep_order)
        if scan.neb_final is not None:
            self.set_final_structure(scan.neb_final)
        self.phonon_auto.setChecked(scan.phonon_supercell is None)
        self.phonon_width.setValue(scan.phonon_width)
        self.phonon_displacement.setValue(scan.phonon_displacement)
        self.conductivity_displacement.setValue(scan.conductivity_displacement)
        self.conductivity_runs.setValue(scan.conductivity_runs or 0)
        for repeat, n in zip(self.phonon_repeats, scan.phonon_supercell or (), strict=False):
            repeat.setValue(n)
        self.eos_range.setValue(scan.volume_range * 100)
        self.eos_points.setValue(scan.volume_points)
        ions = "auto" if scan.relax_ions is None else "yes" if scan.relax_ions else "no"
        self._select(self.study_relax, ions)
        key = _strain_key(scan.strain_magnitudes)
        if self.strains.findData(key) < 0:
            text = ", ".join(f"±{m * 100:g} %" for m in scan.strain_magnitudes)
            self.strains.addItem(text, key)
        self.strains.setCurrentIndex(self.strains.findData(key))
        self._select(self.precision, options.precision)  # applies the level's values
        self.title_edit.setText(options.title)
        self.prefix_edit.setText(options.prefix)
        self._select(self.functional, options.functional or "")
        self._set_family(options.pseudo_family)  # keeps the pseudopotentials chosen so far
        self._family_by_hand = True
        self._apply_precision_level()  # level values for every field ``options`` leaves to it
        selected = {el: p for el, p in self.selected_pseudos().items() if p is not None}
        ecutwfc, ecutrho, _ = cutoffs(selected, options)
        self.ecutwfc.setValue(ecutwfc)
        self.ecutrho.setValue(ecutrho)
        self.kspacing.setValue(
            options.kspacing if options.kspacing is not None else options.level.kspacing
        )
        self._set_kpoints(options.kpoints)
        self._select(self.spin, options.spin)
        self._select(self.occupations, options.occupations)
        self._select(self.smearing, options.smearing)
        self.degauss.setValue(options.degauss_ev)
        self._select(self.vdw, options.vdw or "")
        self.charge.setValue(options.charge)
        self._select(self.dipole, options.dipole_correction)
        scf = options.scf
        if scf.conv_thr_ev is not None:
            self.conv_thr.setText(self._number_text(scf.conv_thr_ev))
        self.mixing_beta.setValue(scf.mixing_beta)
        self._select(self.mixing_mode, scf.mixing_mode)
        self.maxstep.setValue(scf.max_steps)
        self._select(self.diago, scf.diagonalization)
        relax = options.relax
        if relax.fmax_ev_ang is not None:
            self.fmax.setValue(relax.fmax_ev_ang)
        if relax.energy_ev is not None:
            self.energy_thr.setText(self._number_text(relax.energy_ev))
        self._select(self.ion_dynamics, relax.algorithm)
        self.relax_steps.setValue(relax.max_steps)
        self._select(self.cell_dofree, relax.cell)
        self.press.setValue(relax.press_gpa)
        md = options.md
        self.dt.setValue(md.dt_fs)
        self.nstep.setValue(md.steps)
        self._select(self.thermostat, md.thermostat)
        self.tempw.setValue(md.temperature_k)
        self.coupling.setValue(md.coupling_fs)
        self._set_hubbard(options.hubbard)
        post = options.post
        self._post = post
        self.path_edit.setText(post.path or "")
        self.path_density.setValue(post.path_density)
        self.nscf_kspacing.setValue(post.nscf_kspacing or 0.0)
        self._select(self.nscf_occupations, post.nscf_occupations)
        self.dos_broadening.setValue(post.dos_broadening_ev or 0.0)
        self.dos_step.setValue(post.dos_step_ev or 0.0)
        axis = post.work_function_axis
        self._select(self.wf_axis, "" if axis is None else str(axis))
        self.hp_q_spacing.setValue(post.hp_q_spacing)
        if self.hp_conv_thr_chi.findData(post.hp_conv_thr_chi) < 0:
            self.hp_conv_thr_chi.addItem(f"{post.hp_conv_thr_chi:g}", post.hp_conv_thr_chi)
        self._select(self.hp_conv_thr_chi, post.hp_conv_thr_chi)
        self.optics_kspacing.setValue(post.optics_kspacing)
        self.optics_wmax.setValue(post.optics_wmax_ev)
        self.optics_nw.setValue(post.optics_nw)
        self.optics_smear.setValue(post.optics_smear_ev)
        self.optics_nbnd.setValue(post.optics_nbnd or 0)
        self.ph_qspacing.setValue(post.phonon_qspacing)
        self.ph_dos_qspacing.setValue(post.phonon_dos_qspacing)
        if self.ph_tr2.findData(post.phonon_tr2) < 0:
            self.ph_tr2.addItem(f"{post.phonon_tr2:g}", post.phonon_tr2)
        self._select(self.ph_tr2, post.phonon_tr2)
        self.ph_mixing.setValue(post.phonon_mixing or PH_MIXING)
        self._select(self.ph_asr, post.phonon_asr)
        self.gw_kspacing.setValue(post.gw_kspacing)
        self.gw_nbnd.setValue(post.gw_nbnd or 0)
        self.gw_block.setValue(post.gw_block_ry)
        self.gw_valence.setValue(post.gw_valence)
        self.gw_conduction.setValue(post.gw_conduction)
        self.gw_terminator.setChecked(post.gw_terminator)
        self.gw_check.setChecked(post.gw_check)
        self._select(self.mob_carriers, post.mobility_carriers)
        self.mob_temperatures.setText(format_temperatures(post.mobility_temperatures))
        self.mob_fine.setValue(post.mobility_fine_kspacing)
        self.mob_window.setValue(post.mobility_window_ev)
        self.mob_density.setText(f"{post.mobility_concentration_cm3:.10g}")
        self.mob_sheet.setText(f"{post.mobility_sheet_cm2:.10g}")
        self._select(self.mob_hall, post.mobility_hall)
        self.mob_impurities.setText(f"{post.mobility_impurities_cm3:.10g}")
        self.mob_charge.setValue(post.mobility_impurity_charge)
        self.sc_muc.setValue(post.supercond_muc)
        self._select(self.sc_gap, post.supercond_gap)
        self.sc_temperatures.setText(format_temperatures(post.supercond_temperatures))
        self.sc_fine_k.setValue(post.supercond_fine_kspacing)
        self.sc_fine_q.setValue(post.supercond_fine_qspacing)
        self.sc_smearing.setValue(post.supercond_smearing_ev)
        self.sc_window.setValue(post.supercond_window_ev)
        self.bse_valence.setValue(post.bse_valence)
        self.bse_conduction.setValue(post.bse_conduction)
        self._select(self.bse_solver, post.bse_solver)
        self.bse_wmax.setValue(post.bse_wmax_ev)
        self.bse_broadening.setValue(post.bse_broadening_ev)
        self.tr_kspacing.setValue(post.transport_kspacing)
        self.fs_kspacing.setValue(post.fermi_kspacing)
        self.tr_multiplier.setValue(post.transport_multiplier)
        self.tr_window.setValue(post.transport_window_ev)
        self.tr_temperatures.setText(format_temperatures(post.transport_temperatures))
        self._select(self.solvent_model, post.solvent_model)
        self.solvent_permittivity.setValue(post.solvent_permittivity)
        self.solvent_fitted.setChecked(
            post.solvent_surface_tension is None and post.solvent_pressure is None
        )
        self.solvent_tension.setValue(post.solvent_surface_tension or 0.0)
        self.solvent_pressure.setValue(post.solvent_pressure or 0.0)
        self.solvent_relax.setChecked(post.solvent_relax)
        self.td_itermax.setValue(post.tddfpt_itermax)
        self.td_wmax.setValue(post.tddfpt_wmax_ev)
        self.td_step.setValue(post.tddfpt_step_ev)
        self.td_smear.setValue(post.tddfpt_smear_ev)
        for box, value in zip(self.eels_q, post.eels_q, strict=True):
            box.setValue(value)
        self._select(self.w90_mode, post.wannier_mode)
        self.w90_num_wann.setValue(post.wannier_num_wann or 0)
        self.w90_kspacing.setValue(post.wannier_kspacing)
        self.w90_fit.setChecked(post.wannier_fit)
        self.w90_mu.setValue(post.wannier_mu_ev)
        self.w90_sigma.setValue(post.wannier_sigma_ev)
        self.w90_projections.setText("; ".join(post.wannier_projections))
        for prop, check in self.property_checks.items():
            check.setChecked(prop in options.properties)
        self.overrides = {}
        for namelist, values in options.overrides.items():
            for name, value in values.items():
                var = self.schema.find(name.split("(", 1)[0], namelist) if self.schema else None
                base = var.name if var is not None else name
                key_name = base + name[len(base) :] if "(" in name else base
                self.overrides[(namelist.lower(), key_name)] = value
        self.per_kind = {var: dict(values) for var, values in options.per_kind.items()}
        self._fill_overrides_table()
        self.refresh()

    def _set_kpoints(self, kpoints: KPoints | None) -> None:
        list_index = self.kmode.findData("list")
        if isinstance(kpoints, KList):
            self._klist = kpoints
            if list_index < 0:
                self.kmode.addItem("", "list")
                list_index = self.kmode.count() - 1
            self.kmode.setItemText(
                list_index, f"As in the original input ({len(kpoints.weights)} points)"
            )
            self.kmode.setCurrentIndex(list_index)
            return
        if isinstance(kpoints, KGamma):
            self._select(self.kmode, "gamma")
        elif isinstance(kpoints, KMesh):
            self._select(self.kmode, "mesh")  # first: switching fills the spins from the spacing
            for spin, n in zip(self.kmesh_spins, kpoints.mesh, strict=True):
                spin.setValue(n)
            shift = "".join(str(v) for v in kpoints.shift)
            if self.kshift.findData(shift) < 0:
                self.kshift.addItem(f"Offset {' '.join(shift)}", shift)
            self._select(self.kshift, shift)
        else:
            self._select(self.kmode, "spacing")
        self._on_kmode_changed()

    def _set_hubbard(self, hubbard: HubbardSpec | None) -> None:
        self.hubbard_table.setRowCount(0)
        self.hubbard_box.setChecked(hubbard is not None and bool(hubbard.u))
        if hubbard is None:
            return
        self._select(self.hubbard_projector, hubbard.projector)
        for (kind, manifold), u in sorted(hubbard.u.items()):
            self.add_hubbard_row(kind, manifold, float(u))

    def set_calculation(
        self,
        calc: PwCalculation,
        source: str = "",
        notes: Sequence[str] = (),
        options: CalcOptions | None = None,
    ) -> list[str]:
        """Start from an existing calculation's settings: its pseudopotentials (by element)
        and :func:`~pwgui.core.qe.options.options_from` its parameters. The structure stays the
        dialog's own (e.g. a relaxed one). ``options``: those that built ``calc``, with the
        properties or study after it. Returns the notes shown above the sections."""
        kinds = calc.structure.kind_table()
        for kind, info in calc.pseudos.items():
            combo = self.pseudo_combos.get(kinds.get(kind, info.element))
            if combo is None:
                continue
            index = next(
                (
                    i
                    for i in range(combo.count())
                    if isinstance(d := combo.itemData(i), PseudoInfo)
                    and (d.path == info.path or (d.filename == info.filename and d.md5 == info.md5))
                ),
                -1,
            )
            if index < 0:  # e.g. a deck's own pseudo/ directory: offer it as it is
                combo.addItem(info.filename, info)
                combo.setItemData(combo.count() - 1, str(info.path), Qt.ItemDataRole.ToolTipRole)
                index = combo.count() - 1
            combo.setCurrentIndex(index)  # counts as chosen by hand: a functional change keeps it
        option_notes: list[str] = []
        if options is None:
            options, option_notes = options_from(calc)
        self.set_options(options)
        shown = self.options()
        complete = with_leftovers(calc, shown)  # what the fields cannot show exactly
        if complete.overrides != shown.overrides or complete.per_kind != shown.per_kind:
            self.set_options(complete)
        all_notes = [*notes, *option_notes]
        lines = [f"Settings from {source}." if source else "Settings from an existing calculation."]
        lines += [f"Note: {n}" for n in all_notes]
        self.origin.setText("\n".join(lines))
        self.origin.show()
        return all_notes

    def set_retry(
        self, job: WorkflowJob, workflow: Workflow, found: Sequence[tuple[str, Diagnosis]] = ()
    ) -> None:
        """Change the settings of a stopped workflow: Run then replaces it in its directory. The
        dialog starts from its settings with what the diagnoses ``found`` suggest already filled
        in, and says which steps are kept."""
        spec = spec_from_dict(job.info())
        options, notes = workflow_options(workflow)
        fix = suggested_fix([d for _, d in found], options, spec)
        self._retry = (job, workflow)
        self.setWindowTitle(f"Retry with changes: {workflow.name}")
        self.run_button.setText("Retry")
        self.export_button.hide()
        remote = job if isinstance(job, RemoteJob) else None
        target = "local" if remote is None else f"cluster:{remote.profile.name}"
        self._retry_target = target
        self._select(self.target, target)
        self.target.setEnabled(False)
        self.target.setToolTip("The finished steps are there")
        self.set_run_spec(fix.spec)
        self.set_calculation(
            rebuild(workflow.root, fix.options), workflow.name, notes, options=fix.options
        )
        lines = [f"{step} failed: {d.message}" for step, d in found]
        lines += [f"Filled in: {note}" for note in fix.notes]
        if found and not fix.notes:
            lines += [d.suggestion for _, d in found]
        lines += [f"Note: {note}" for note in notes]
        self.origin.setText("\n".join(lines))
        self.origin.setVisible(bool(lines))
        self.refresh()

    def _refresh_retry(self, workflow: Workflow | None) -> None:
        """Work out what the retry keeps with the settings shown."""
        if self._retry is None:
            return
        job, current = self._retry
        self.retry_plan, self.retry_error = None, ""
        if workflow is None:
            self.retry_error = (
                "The workflow has no steps left, or they cannot be planned: see Issues."
            )
        elif self.target.currentData() != self._retry_target:
            self.retry_error = "The cluster with its files is not set up here."
        else:
            try:
                self.retry_plan = retry_plan(job, workflow, self.run_spec(), current)
            except PwguiError as exc:
                self.retry_error = str(exc)
        plan = self.retry_plan
        if plan is not None and not plan.again:
            self.retry_error = "Every step has finished with these settings: change one first."
        self.retry_note.setText(
            "\n".join(plan_lines(plan)) if plan is not None else f"Error: {self.retry_error}"
        )
        self.retry_note.setProperty("role", "" if plan is not None else "issue-error")
        self.retry_note.style().unpolish(self.retry_note)
        self.retry_note.style().polish(self.retry_note)
        self.retry_note.show()

    def set_run_spec(self, spec: RunSpec) -> None:
        self._time_limit_s = spec.timeout_s
        if spec.timeout_s is not None and self._target_cluster_name() is not None:
            self.time_limit.setText(format_slurm_time(spec.timeout_s))
        self.nprocs.setValue(spec.nprocs)
        self.npool.setValue(spec.npool or 1)
        self.threads.setValue(spec.omp_threads or 1)

    def calculation(self) -> PwCalculation:
        """The core calculation for the current settings (validated by ``validate()``)."""
        selected = {el: p for el, p in self.selected_pseudos().items() if p is not None}
        return build_pw(
            self.structure,
            pseudos_by_kind(self.structure, selected),
            self.options(),
            qe_version=self.schema.qe_version if self.schema is not None else None,
        )

    def parameters(self) -> dict[str, dict[str, Any]]:
        """``{namelist: {variable: value}}`` as pw.x reads them (Ry, bohr)."""
        return self.calculation().params()

    def _choose_default_pseudos(self) -> None:
        """Select the core default for every element the user has not chosen by hand."""
        options = CalcOptions(functional=self.functional.currentData() or None)
        functional = pseudo_functional(options, default=DEFAULT_PSEUDO_FUNCTIONAL)
        prefer_nc = prefer_norm_conserving(options)
        family = self.selected_family()
        if not self._family_by_hand or (
            family is not None and family.spec.functional.lower() != functional.lower()
        ):  # core's default: a family of this functional that covers every element
            self._family_by_hand = False
            family = default_family(self.library, self.elements, functional, prefer_nc)
            self._set_family(family.spec.key if family is not None else None)
        self._choosing = True
        try:
            for el, combo in self.pseudo_combos.items():
                if el in self._pseudos_by_hand:
                    continue
                best = family_file(self.library, family, el) if family is not None else None
                if best is not None:
                    best = next(
                        (
                            d
                            for i in range(combo.count())
                            if isinstance(d := combo.itemData(i), PseudoInfo)
                            and d.path == best.path
                        ),
                        None,
                    )
                if best is None:
                    best = self.library.choose(el, functional=functional, prefer_nc=prefer_nc)
                if best is not None:
                    combo.setCurrentIndex(combo.findData(best))
        finally:
            self._choosing = False
        self._update_pseudo_details()
        if hasattr(self, "fmax"):  # the precision page exists
            self._apply_precision_level()

    def _on_pseudo_changed(self, element: str) -> None:
        if not self._choosing:
            self._pseudos_by_hand.add(element)
        self._update_pseudo_details()
        if not self._choosing:
            self._apply_precision_level()

    def _update_pseudo_details(self) -> None:
        for row, el in enumerate(self.elements):
            info = self.selected_pseudos().get(el)
            item = self.pseudo_table.item(row, 2)
            if item is None:
                continue
            if info is None:
                item.setText("")
                item.setToolTip("")
                continue
            family = self.family.currentData() if hasattr(self, "family") else None
            found = recommended_cutoffs(info, family)
            if found is None:
                item.setText(info.describe())
                item.setToolTip(str(info.path))
                continue
            spec, entry = found
            # the family's tested cutoffs, not the header's hints
            item.setText(f"{with_recommended_cutoffs(info, family).describe()} · {spec.name}")
            item.setToolTip(
                f"{info.path}\nIn {spec.label} (md5 {entry.md5}): tested cutoffs "
                f"{entry.ecutwfc_ry:g} / {entry.ecutrho_ry:g} Ry"
            )

    # ================================================================== expert overrides
    def _on_expert_variable(self, var: Variable | None) -> None:
        self.expert_feedback.hide()
        if var is None:
            self.expert_target.setText("Select a variable")
            self.expert_value.setEnabled(False)
            self.expert_set.setEnabled(False)
            return
        self.expert_target.setText(f"&{var.namelist} {var.name} =")
        reason = None
        if is_managed(var.name):
            reason = f"{var.name} is computed by PWGui from the structure and pseudopotentials."
        elif var.kind != "scalar":
            reason = f"{var.name} is an array; it is set in its section (per kind), not here."
        settable = reason is None
        self.expert_value.setEnabled(settable)
        self.expert_set.setEnabled(settable)
        current = self.overrides.get(((var.namelist or "").lower(), var.name))
        self.expert_value.setText("" if current is None else format_value(current))
        self.expert_value.setPlaceholderText(
            f"default: {var.default_text}" if var.default_text else ""
        )
        if reason is not None:
            self._expert_message("info", reason)

    def _expert_message(self, level: str, text: str) -> None:
        prefix = {"error": "Error", "warning": "Warning", "info": "Note"}[level]
        self.expert_feedback.setText(f"{prefix}: {text}")
        self.expert_feedback.setProperty("role", "muted" if level == "info" else f"issue-{level}")
        self.expert_feedback.style().unpolish(self.expert_feedback)
        self.expert_feedback.style().polish(self.expert_feedback)
        self.expert_feedback.show()

    def set_override(self, name: str, text: str) -> bool:
        """Parse ``text`` for pw.x variable ``name`` and store it as an override.

        Returns False (and shows the reason under the value field) if it is not acceptable.
        """
        if self.schema is None:
            return False
        var = self.schema.find(name)
        if var is None or var.namelist is None:
            self._expert_message("error", f"{name} is not a pw.x namelist variable.")
            return False
        if is_managed(var.name) or var.kind != "scalar":
            self._expert_message("error", f"{var.name} cannot be overridden here.")
            return False
        try:
            value = var.parse_value(text)
        except SchemaError as exc:
            self._expert_message("error", str(exc))
            return False
        self.overrides[(var.namelist.lower(), var.name)] = value
        self.expert_feedback.hide()
        self._fill_overrides_table()
        self._timer.start()
        return True

    def _set_override(self) -> None:
        var = self.expert_browser.current()
        if var is not None:
            self.set_override(var.name, self.expert_value.text())

    def _fill_overrides_table(self) -> None:
        table = self.overrides_table
        table.setRowCount(0)
        rows: list[tuple[str, tuple[str, str], str]] = []
        for (namelist, name), value in sorted(self.overrides.items()):
            text = "(not written: pw.x default)" if value is None else format_value(value)
            rows.append((f"&{namelist.upper()} {name}", (namelist, name), text))
        for var, values in sorted(self.per_kind.items()):
            text = ", ".join(f"{k}: {format_value(float(v), 'REAL')}" for k, v in values.items())
            rows.append((f"{var} (per kind)", ("per_kind", var), text or "(not written)"))
        for label, key_data, text in rows:
            row = table.rowCount()
            table.insertRow(row)
            key = QTableWidgetItem(label)
            key.setData(Qt.ItemDataRole.UserRole, key_data)
            table.setItem(row, 0, key)
            table.setItem(row, 1, QTableWidgetItem(text))
        table.resizeColumnToContents(0)

    def _selected_override(self) -> tuple[str, str] | None:
        row = self.overrides_table.currentRow()
        item = self.overrides_table.item(row, 0) if row >= 0 else None
        key = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
        return (str(key[0]), str(key[1])) if key else None

    def _remove_override(self) -> None:
        key = self._selected_override()
        if key is not None:
            if key[0] == "per_kind":
                self.per_kind.pop(key[1], None)
            else:
                self.overrides.pop(key, None)
            self._fill_overrides_table()
            self._timer.start()

    def _edit_override(self, _row: int, _column: int) -> None:
        key = self._selected_override()
        if key is not None and key[0] != "per_kind":
            self.expert_browser.select(key[1], key[0])
            self.expert_value.setFocus()

    # ------------------------------------------------------------------ cluster target
    def _on_target_changed(self, _index: int = 0) -> None:
        name = self._target_cluster_name()
        if name == self._cluster_name:
            return
        self._cluster_name = name
        self.cluster_box.setVisible(name is not None)
        if name is None:
            self.nprocs.setRange(1, self._local_cpus)
            self.threads.setRange(1, self._local_cpus)
            return
        profile = self.config.cluster(name)
        self.nprocs.setRange(1, 1_000_000)
        self.threads.setRange(1, 1024)
        self.nprocs.setValue(profile.ranks_per_node)
        self.time_limit.setText(profile.time_limit)
        self.partition.setText(profile.partition or "")
        self.account.setText(profile.account or "")
        self.qos.setText(profile.qos or "")
        self.nodes.setValue(0)

    def _target_cluster_name(self) -> str | None:
        data = self.target.currentData()
        return (
            data.removeprefix("cluster:")
            if isinstance(data, str) and data.startswith("cluster:")
            else None
        )

    def cluster_profile(self) -> ClusterProfile | None:
        """The selected cluster's profile with the Slurm settings as entered, or None for a
        local or export target (or when a setting is invalid: ``_cluster_issues`` says which)."""
        name = self._target_cluster_name()
        if name is None:
            return None
        try:
            return dataclasses.replace(
                self.config.cluster(name),
                time_limit=self.time_limit.text().strip(),
                partition=self.partition.text().strip() or None,
                account=self.account.text().strip() or None,
                qos=self.qos.text().strip() or None,
            )
        except (ConfigError, RemoteError):
            return None

    def _cluster_issues(self) -> list[Issue]:
        if self._target_cluster_name() is None:
            return []
        try:
            parse_slurm_time(self.time_limit.text())
        except RemoteError as exc:
            return [Issue("error", "resources.time_limit", str(exc), "resources.time_limit")]
        return []

    def _batch_script_text(self) -> str | None:
        """The batch script that Run would submit (None for a local target or a bad setting)."""
        profile = self.cluster_profile()
        if profile is None or self._cluster_issues():
            return None
        if self._package_digest is None:
            self._package_digest = package_hash()
        script = batch_script(
            profile,
            self.run_spec(),
            self._package_digest,
            "<remote run directory>",
            name=self.structure.label or self.structure.formula,
            nodes=self.nodes.value() or None,
        )
        return "# Submitted with sbatch after the job directory is uploaded.\n" + script

    def _show_script_tab(self) -> None:
        self._drop_script_tab()
        text = self._batch_script_text()
        if text is not None:
            self._script_tab = self._preview_text("Slurm batch script")
            self._script_tab.setPlainText(text)
            self.preview_tabs.addTab(self._script_tab, "job.sh")

    def command(self) -> str:
        n, k = self.nprocs.value(), self.npool.value()
        profile = self.cluster_profile()
        if profile is not None:
            pools = f" -nk {k}" if k > 1 else ""
            return f"{profile.launcher} {profile.launcher_flag} {n} pw.x{pools} -in pw.in > pw.out"
        exe = self.config.find_executable("pw.x")
        program = str(exe) if exe else "pw.x"
        mpirun = self.config.mpirun
        launcher = (
            shlex.join([mpirun, *self.config.mpirun_args, "-np", str(n)]) + " "
            if (mpirun and n > 1)
            else ""
        )
        pools = f" -nk {k}" if k > 1 else ""
        return f"{launcher}{shlex.quote(program)}{pools} -in pw.in > pw.out"

    def refresh(self) -> None:
        self.command_label.setText(self.command())
        calc = self.calculation()
        self.kmesh_label.setText(kpoints_text(calc.kpoints))
        self.preview.setPlainText(calc.to_text(force=True))
        self.dipole_note.setText(self._dipole_text(calc))
        issues = self._bad_numbers() + calc.validate()
        family = self.selected_family()
        if family is not None:
            issues += family_issues(calc, family)
        for k, issue in enumerate(issues):
            if issue.code == "schema.namelist_not_read":  # only possible through overrides
                issues[k] = dataclasses.replace(issue, where="expert.overrides")
        if self.npool.value() > self.nprocs.value():
            issues.append(
                Issue(
                    "error",
                    "resources.npool_exceeds_nprocs",
                    "k-point pools cannot exceed the number of MPI processes.",
                    "resources.npool",
                )
            )
        issues += self._cluster_issues()
        if (
            self.nprocs.value() > 1
            and not self.config.mpirun
            and self._target_cluster_name() is None
        ):
            issues.append(
                Issue(
                    "warning",
                    "resources.no_mpi_launcher",
                    "No MPI launcher is configured, so pw.x would run serially. Set the launcher "
                    "matching your QE build in Preferences → Quantum ESPRESSO.",
                    "resources.nprocs",
                )
            )
        issues += self._refresh_workflow(calc)
        self.current_issues = issues
        self._show_issues(issues)
        self._update_run_button()
        self._update_export_button()

    def _dipole_text(self, calc: PwCalculation) -> str:
        """What the dipole correction does here: where its sawtooth falls, or why it is off."""
        saw = dipole.sawtooth_from(calc.params())
        if saw is not None:
            where = (
                f"Sawtooth drop at {saw.emaxpos:g}–{saw.emaxpos + saw.eopreg:g} of cell vector "
                f"{saw.edir}"
            )
            if self.dipole.currentData() != "auto":
                return where + "."
            why = (  # the physical reason first: a work function alone needs it less
                "the two surfaces differ"
                if dipole.sides_differ(self.structure)
                else "a work function is computed"
            )
            return f"On: {why}. {where}, in the vacuum."
        if self.dipole.currentData() != "auto":
            return ""
        if dipole.slab_axis(self.structure) is None:
            return "Off: not a slab (vacuum along one cell vector only)."
        return "Off: both surfaces are the same, so the slab has no dipole."

    # ------------------------------------------------------------------ properties (workflow)
    def _refresh_workflow(self, calc: PwCalculation) -> list[Issue]:
        """Availability of the properties, the band path, one preview tab per step, and the
        steps' issues (keyed by property)."""
        unavailable: dict[Property, str] = dict(unavailable_properties(calc))
        if self.study() is not None:
            scan = "a scan or path is a calculation of its own; compute properties separately."
            unavailable = dict.fromkeys(PROPERTIES, scan)
        for prop, check in self.property_checks.items():
            reason = unavailable.get(prop)
            check.setEnabled(reason is None)
            note = self._unavailable_labels[prop]
            missing = self._missing_programs.get(prop)
            if reason is not None:
                note.setText(f"Not available: {reason}")
            elif missing is not None:  # a deck can still run it elsewhere (decision D8)
                note.setText(f"Export only: {missing}")
            note.setVisible(reason is not None or missing is not None)
        self._on_properties_changed()
        self._show_path()
        self._show_q_mesh()
        issues: list[Issue] = []
        self.rendered = {}
        options = self.options()
        workflow = None
        if options.properties or options.study is not None:
            try:
                workflow = self.workflow()
                assert workflow is not None
                self.rendered = render_all(workflow)
            except PwguiError as exc:
                where = "study" if options.study else f"property.{options.properties[0]}"
                issues.append(Issue("error", "workflow.invalid", str(exc), where))
        for name, rendered in self.rendered.items():
            step = rendered.step
            if workflow is None or step is workflow.root_step:
                continue  # the calculation's own issues are already listed
            served = [p for p in step_properties(step) if p in options.properties]
            if options.study is not None:
                target = "study"
            else:
                target = f"property.{(served or list(options.properties))[0]}"
            for issue in rendered.issues:
                where = "post.path" if issue.where == "path" else target
                message = f"{name} step ({step.program}): {issue.message}"
                issues.append(dataclasses.replace(issue, message=message, where=where))
        if workflow is not None and workflow.root is not calc:
            # what runs: e.g. hp.x's SCF lists the Hubbard atoms first
            self.preview.setPlainText(workflow.root.to_text(force=True))
        self._show_step_previews(workflow)
        self._refresh_retry(workflow)
        return issues

    def _show_q_mesh(self) -> None:
        nq = q_mesh(self.structure, self.hp_q_spacing.value())
        self.hp_q_mesh.setText("×".join(map(str, nq)))

    def _show_path(self) -> None:
        if not self.property_checks["bands"].isChecked():
            self.path_label.setText("")
            return
        try:
            path = kpath(
                self.structure, self.path_density.value(), self.path_edit.text().strip() or None
            )
        except KPathError as exc:
            self.path_label.setText(str(exc))
            return
        segments = " | ".join("–".join(pretty_label(v) for v in seg) for seg in path.segments)
        self.path_label.setText(f"{segments} ({len(path.kpoints())} points)")

    def _show_step_previews(self, workflow: Workflow | None) -> None:
        self._drop_script_tab()
        self._show_step_tabs(workflow)
        self._show_script_tab()

    def _drop_script_tab(self) -> None:
        if self._script_tab is not None:
            index = self.preview_tabs.indexOf(self._script_tab)
            if index >= 0:
                self.preview_tabs.removeTab(index)
            self._script_tab.deleteLater()
            self._script_tab = None

    def _show_step_tabs(self, workflow: Workflow | None) -> None:
        names = [s.name for s in workflow.steps[1:]] if workflow is not None else []
        if names != list(self._step_previews):
            while self.preview_tabs.count() > 1:
                widget = self.preview_tabs.widget(1)
                self.preview_tabs.removeTab(1)
                if widget is not None:
                    widget.deleteLater()
            self._step_previews = {}
            for name in names:
                text = self._preview_text(f"Input preview of step {name}")
                self._step_previews[name] = text
                self.preview_tabs.addTab(text, name)
        root = workflow.root_step.name if workflow is not None else "pw.x"
        self.preview_tabs.setTabText(0, root)
        for index, name in enumerate(names, start=1):
            rendered = self.rendered[name]
            self.preview_tabs.setTabToolTip(index, f"{rendered.step.program}: {name}")
            self._step_previews[name].setPlainText(self._step_text(rendered))

    @staticmethod
    def _step_text(rendered: RenderedStep) -> str:
        if rendered.text is None:
            reasons = "\n".join(f"#   {i.message}" for i in rendered.issues)
            return f"# This step's input cannot be written:\n{reasons}\n"
        if rendered.provisional:
            return (
                "# Written when the relaxation finishes, on its final structure.\n"
                "# The settings are these; the structure shown is the starting one.\n\n"
                + rendered.text
            )
        extra = "".join(f"\n! ---- {name} ----\n{text}" for name, text in rendered.files)
        return rendered.text + extra

    def _run_blocker(self) -> str | None:
        """Why Run is unavailable (None if it is available)."""
        if self.retry_error:
            return self.retry_error
        if self.target.currentData() == "export":
            return "Run on is set to export only."
        if self._target_cluster_name() is not None:
            if self.cluster_profile() is None or self._cluster_issues():
                return "Fix the Slurm settings under Resources first."
            if has_errors(self.current_issues):
                return "Fix the errors listed under Issues first."
            return None
        programs = ["pw.x", *sorted({r.step.program for r in self.rendered.values()} - {"pw.x"})]
        missing = missing_programs(self.config, programs)
        if missing:
            return " ".join(missing.values()) + " Export a deck to run it elsewhere."
        without = [el for el, info in self.selected_pseudos().items() if info is None]
        if without and not self._for_batch:
            return (
                f"No pseudopotential for {', '.join(without)}. Press Get Pseudopotentials… in the "
                "Pseudopotentials section."
            )
        if has_errors(self.current_issues):
            return "Fix the errors listed under Issues first."
        return None

    def _export_blocker(self) -> str | None:
        if has_errors(self.current_issues):
            return "Fix the errors listed under Issues first."
        if self.properties() and any(r.provisional for r in self.rendered.values()):
            return (
                "A deck writes every input when it is exported, and the steps after a "
                "relaxation need its final structure. Export the relaxation alone, or run the "
                "workflow here."
            )
        return None

    def _update_export_button(self) -> None:
        blocker = self._export_blocker()
        self.export_button.setEnabled(blocker is None)
        what = "each step's input" if self.properties() else "pw.in"
        self.export_button.setToolTip(
            blocker
            or f"Write {what}, the pseudopotentials, run.sh and a Slurm template to a directory"
        )

    def show_export(self) -> None:
        """Set Run on to export only and focus Export Deck (File → Export Input Deck)."""
        self.target.setCurrentIndex(self.target.findData("export"))
        self.show_run_page()
        self.export_button.setDefault(True)
        self.export_button.setFocus(Qt.FocusReason.OtherFocusReason)

    def _choose_export_dir(self) -> None:
        self.refresh()
        if self._export_blocker() is not None:
            return
        chosen = ask_export_directory(self)
        if chosen is not None:
            self.export_to(chosen[0], overwrite=chosen[1])

    def export_to(
        self, dest: Path, overwrite: bool = False, on_done: Callable[[Path], None] | None = None
    ) -> None:
        """Write the deck in the background; report the outcome in a message box."""
        spec = self.run_spec()
        what: PwCalculation | Workflow = self.workflow() or self.calculation()
        self.export_button.setEnabled(False)

        def written(deck: Path) -> None:
            self.last_export = deck
            if on_done is not None:
                on_done(deck)

        export_in_background(
            self,
            what,
            dest,
            spec,
            self.config,
            overwrite=overwrite,
            on_written=written,
            report=on_done is None,
            on_finished=self._update_export_button,
        )

    def _update_run_button(self) -> None:
        blocker = self._run_blocker()
        self.run_button.setEnabled(blocker is None)
        shown = blocker is not None and self.target.currentData() != "export"
        self.run_note.setText(f"Run is not available: {blocker}" if shown else "")
        self.run_note.setVisible(shown)
        steps = len(self.rendered)
        if self._for_batch:
            self.run_button.setToolTip(blocker or "Go back to the list of structures")
            return
        what = f"the {steps} steps" if steps else "pw.x"
        if self.retry_plan is not None:
            what = ", ".join(self.retry_plan.again)
        self.run_button.setToolTip(
            blocker
            or (
                f"Submit {what} to cluster {self._cluster_name} with sbatch (this logs in if "
                "needed); progress and results appear in the Jobs panel."
                if self._cluster_name
                else f"Run {what} on this computer; progress and results appear in the Jobs panel."
            )
        )

    def run_spec(self) -> RunSpec:
        nprocs = self.nprocs.value()
        npool = self.npool.value()
        timeout = self._time_limit_s
        if self._target_cluster_name() is not None:
            try:
                timeout = parse_slurm_time(self.time_limit.text())
            except RemoteError:
                timeout = None  # reported as an issue; Run stays disabled
        return RunSpec(
            nprocs=nprocs,
            npool=npool if 1 < npool <= nprocs else None,
            omp_threads=self.threads.value(),
            timeout_s=timeout,
        )

    def show_properties(self, properties: Sequence[str] = ()) -> None:
        """Tick ``properties`` and select the Properties section (Calculation → Workflows)."""
        for prop in properties:
            self.property_checks[prop].setChecked(True)  # type: ignore[index]
        self._show_section("Properties")
        self.refresh()

    def _show_section(self, title: str) -> None:
        for row in range(self.nav.count()):
            if self.nav.item(row).text() == title:
                self.nav.setCurrentRow(row)

    def set_batch(self) -> None:
        """The settings are for several structures, this one being an example: Run hands them
        back (``gui/dialogs/batch.py``) and no deck is written."""
        self._for_batch = True
        self.setWindowTitle(f"Settings for the batch, shown for {self.structure.label or 'one'}")
        self.run_button.setText("Use These Settings")
        self.export_button.hide()
        self.get_pseudos_button.hide()  # the list of structures holds the library
        self.buttons.button(QDialogButtonBox.StandardButton.Help).hide()
        self.title_edit.setEnabled(False)  # each run is named after its structure
        self._update_run_button()

    def set_resources_only(self) -> None:
        """Offer only the pseudopotentials and how to run: the rest is a custom workflow's."""
        self.set_batch()
        self.setWindowTitle(
            f"Resources and pseudopotentials, shown for {self.structure.label or 'one structure'}"
        )
        for row in range(self.nav.count()):
            item = self.nav.item(row)
            item.setHidden(item.text() not in ("Pseudopotentials", "Resources"))
        self._show_section("Resources")

    def choose_pseudos(self, files: Mapping[str, Path]) -> None:
        """Select these files (by element) where the library has them."""
        for element, path in files.items():
            combo = self.pseudo_combos.get(element)
            for i in range(combo.count() if combo is not None else 0):
                info = combo.itemData(i) if combo is not None else None
                if combo is not None and isinstance(info, PseudoInfo) and info.path == path:
                    combo.setCurrentIndex(i)

    def show_run_page(self) -> None:
        """Select the Resources section and focus Run (or the reason it is unavailable)."""
        self._show_section("Resources")
        self.refresh()
        self.run_button.setDefault(True)
        self.run_button.setFocus(Qt.FocusReason.OtherFocusReason)

    def _request_run(self) -> None:
        self.refresh()
        if self._run_blocker() is not None:
            return
        self.run_cluster = self.cluster_profile()
        self.run_nodes = (self.nodes.value() or None) if self.run_cluster is not None else None
        self.run_request = (self.calculation(), self.run_spec())
        self.workflow_request = self.workflow()
        self.accept()

    def _show_issues(self, issues: list[Issue]) -> None:
        for label in self._issue_labels.values():
            label.hide()
        self.issues.clear()
        shown: dict[str, int] = {}  # label key → severity of the issue it shows
        for issue in issues:
            text = f"{LEVEL_PREFIX[issue.level]}: {issue.message}"
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, issue.where)
            self.issues.addItem(item)
            where = "pseudos" if (issue.where or "").startswith("kind:") else (issue.where or "")
            target = self._issue_labels.get(where)
            severity = _SEVERITY[issue.level]
            if target is not None and severity > shown.get(where, -1):  # most severe wins
                shown[where] = severity
                target.setText(text)
                target.setProperty("role", f"issue-{issue.level}")
                target.style().unpolish(target)
                target.style().polish(target)
                target.show()
        if not issues:
            self.issues.addItem("No issues found.")
        self.copy_button.setToolTip(
            "Copy the previewed input" + (" (has errors)" if has_errors(issues) else "")
        )

    def _jump_to_issue(self, item: QListWidgetItem) -> None:
        """Activate the issue's field: switch to its tab and focus it."""
        where = item.data(Qt.ItemDataRole.UserRole) or ""
        label = self._issue_labels.get("pseudos" if where.startswith("kind:") else where)
        if label is None:
            return
        page = label.parentWidget()
        while page is not None and self.pages.indexOf(page) < 0:
            page = page.parentWidget()
        if page is not None:
            self.nav.setCurrentRow(self.pages.indexOf(page))
        holder = label.parentWidget()
        layout = holder.layout() if holder is not None else None
        first = layout.itemAt(0) if layout is not None else None
        field = first.widget() if first is not None else None
        if field is not None:
            field.setFocus(Qt.FocusReason.OtherFocusReason)

    def _copy_input(self) -> None:
        """Copy the input shown in the preview's current tab."""
        current = self.preview_tabs.currentWidget()
        text = current if isinstance(current, QPlainTextEdit) else self.preview
        QGuiApplication.clipboard().setText(text.toPlainText())


__all__ = ["CalculationSetupDialog"]
