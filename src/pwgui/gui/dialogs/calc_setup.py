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
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QDoubleValidator, QGuiApplication, QStandardItemModel
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pwgui.config import Config
from pwgui.core.qe.fortran import format_value
from pwgui.core.qe.kpoints import mesh_from_spacing
from pwgui.core.qe.options import (
    DEFAULT_DEGAUSS_EV,
    PRECISION_LEVELS,
    CalcOptions,
    MdOptions,
    RelaxOptions,
    ScfOptions,
    build_pw,
    cutoffs,
    prefer_norm_conserving,
    pseudo_functional,
)
from pwgui.core.qe.pseudos import (
    PseudoInfo,
    PseudoLibrary,
    default_cache_path,
    suggested_cutoffs,
)
from pwgui.core.qe.pw_input import DEFAULT_PREFIX, PwCalculation, pseudos_by_kind
from pwgui.core.qe.pw_rules import is_managed
from pwgui.core.qe.schema.model import ProgramSchema, Variable
from pwgui.core.qe.schema.registry import load_schema
from pwgui.core.qe.validate import LEVEL_PREFIX, Issue, has_errors
from pwgui.core.run.export import export_deck
from pwgui.core.run.local import RunSpec
from pwgui.core.structure.model import Structure
from pwgui.errors import SchemaError
from pwgui.gui.theme import monospace_font
from pwgui.gui.widgets.variable_browser import VariableBrowser
from pwgui.gui.workers import run_in_background
from pwgui.units import RY_EV

# (value, label, milestone). A milestone marks an entry that is shown but not available yet.
CALCULATION_TYPES: list[tuple[str, str, str | None]] = [
    ("scf", "Single point energy (scf)", None),
    ("relax", "Geometry optimization (relax)", None),
    ("vc-relax", "Geometry + cell optimization (vc-relax)", None),
    ("md", "Molecular dynamics (md)", None),
    ("vc-md", "Variable-cell molecular dynamics (vc-md)", None),
    ("bands", "Band structure", "M2"),
    ("dos", "Density of states / PDOS", "M2"),
    ("convergence", "Convergence test (cutoff, k-points)", "M5"),
    ("eos", "Equation of state", "M5"),
    ("elastic", "Elastic constants", "M5"),
    ("phonons", "Phonons (DFPT)", "M6"),
    ("neb", "Transition state (NEB)", "M6"),
]
RELAX_TYPES = {"relax", "vc-relax"}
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


class CalculationSetupDialog(QDialog):
    def __init__(
        self,
        structure: Structure,
        config: Config,
        parent: QWidget | None = None,
        qe_version: str | None = None,
        library: PseudoLibrary | None = None,
    ) -> None:
        super().__init__(parent)
        self.structure = structure
        label = structure.label or structure.formula
        self.config = config
        self.schema: ProgramSchema | None
        try:
            self.schema = load_schema("pw", qe_version)
        except SchemaError:
            self.schema = None
        #: Expert overrides: (namelist lower case, variable name) -> value; they win over sections
        self.overrides: dict[tuple[str, str], Any] = {}
        #: text a precision level last put in a number field (left to core until edited)
        self._level_text: dict[QLineEdit, str] = {}
        #: elements whose pseudopotential the user picked (functional changes keep them)
        self._pseudos_by_hand: set[str] = set()
        self._choosing = False
        if library is None:
            library = PseudoLibrary(config.effective_pseudo_dirs(), cache=default_cache_path())
            library.refresh()
        self.library = library
        self.current_issues: list[Issue] = []
        self.elements = structure.elements
        self.setWindowTitle(f"New pw.x calculation: {label}")
        self.resize(1260, 780)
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
        #: set when the user presses Run: what the main window should queue
        self.run_request: tuple[PwCalculation, RunSpec] | None = None
        self.buttons.addButton(self.copy_button, QDialogButtonBox.ButtonRole.ActionRole)
        self.buttons.addButton(self.export_button, QDialogButtonBox.ButtonRole.ActionRole)
        self.buttons.addButton(self.run_button, QDialogButtonBox.ButtonRole.AcceptRole)
        self.buttons.addButton(QDialogButtonBox.StandardButton.Close)
        self.buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(splitter, 1)
        layout.addWidget(self.buttons)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(150)
        self._timer.timeout.connect(self.refresh)
        self._connect_all()
        self._apply_precision_level()
        self._on_calc_type_changed()
        self._on_occupations_changed()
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
    def _page(*widgets: QWidget | QFormLayout) -> QWidget:
        # Forms keep a readable width instead of stretching across wide dialogs.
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
        return page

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
        self.title_edit = QLineEdit(label)
        self._field(form, "Title", self.title_edit)
        self.prefix_edit = QLineEdit("pwgui")
        self._field(form, "Prefix", self.prefix_edit, "control.prefix")
        return self._page(
            form,
            self._note(
                "Workflows that chain several QE programs (bands, DOS, phonons, …) are listed but "
                "not "
                "available yet; the milestone in which each arrives is shown."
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
        self.hubbard = QCheckBox("DFT+U (Hubbard corrections)")
        self.hubbard.setEnabled(False)
        self.hubbard.setToolTip("HUBBARD card editor and hp.x linear response arrive with M1/M5.")
        return self._page(form, self.hubbard)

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
        self.kspacing = _dspin(0.03, 1.5, 0.20, 0.01, 3, self)
        self._field(form, "k-point spacing (1/Å, incl. 2π)", self.kspacing)
        self.kmesh_label = QLabel()
        self._field(form, "k-point mesh", self.kmesh_label, "kpoints")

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
        self.degauss = _dspin(0, 3.0, round(DEFAULT_DEGAUSS_EV, 3), 0.01, 3, self)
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
        self.mixing_beta = _dspin(0.01, 1.0, defaults.mixing_beta, 0.05, 2, self)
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
        self.fmax = _dspin(1e-4, 5.0, CalcOptions().level.fmax_ev_ang, 0.005, 4, self)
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
        self.dt = _dspin(0.01, 20, md_defaults.dt_fs, 0.1, 2, self)
        self._field(md, "Time step (fs)", self.dt, "control.dt")
        self.nstep = _ispin(1, 1_000_000, md_defaults.steps, self)
        self._field(md, "Number of steps", self.nstep)
        self.thermostat = _combo(
            [
                ("not_controlled", "None (NVE)"),
                ("svr", "Stochastic velocity rescaling"),
                ("berendsen", "Berendsen"),
                ("andersen", "Andersen"),
            ],
            self,
        )
        self._field(md, "Thermostat", self.thermostat)
        self.tempw = _dspin(0, 10000, md_defaults.temperature_k, 10, 1, self)
        self._field(md, "Temperature (K)", self.tempw)
        self.md_box = QGroupBox("Molecular dynamics")
        self.md_box.setLayout(md)
        return self._page(self.relax_box, self.md_box)

    def _tab_properties(self) -> QWidget:
        box = QGroupBox("Post-processing after the SCF")
        column = QVBoxLayout(box)
        for text, milestone in [
            ("Band structure (automatic high-symmetry path)", "M2"),
            ("Density of states", "M2"),
            ("Projected DOS / Löwdin charges", "M2"),
            ("Charge and spin density", "M2"),
            ("Electron localization function", "M2"),
            ("Work function (slabs)", "M2"),
        ]:
            check = QCheckBox(f"{text}  (planned, {milestone})")
            check.setEnabled(False)
            column.addWidget(check)
        return self._page(box)

    def _tab_pseudos(self) -> QWidget:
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
            candidates = self.library.for_element(el)
            if not candidates:
                combo.addItem("— none found —", None)
            for info in candidates:
                combo.addItem(info.filename, info)
                combo.setItemData(
                    combo.count() - 1,
                    f"{info.path}\n{info.describe()}",
                    Qt.ItemDataRole.ToolTipRole,
                )
            combo.currentIndexChanged.connect(lambda _i, el=el: self._on_pseudo_changed(el))
            self.pseudo_combos[el] = combo
            self.pseudo_table.setCellWidget(row, 1, combo)
            self.pseudo_table.setItem(row, 2, QTableWidgetItem())
        self._choose_default_pseudos()
        dirs = ", ".join(str(d) for d in self.library.dirs) or "(none)"
        issue = QLabel()
        issue.setWordWrap(True)
        issue.hide()
        self._issue_labels["pseudos"] = issue
        return self._page(
            self.pseudo_table,
            issue,
            self._note(
                f"Library: {dirs} ({len(self.library)} files). Defaults prefer files of the "
                f"selected functional ({DEFAULT_PSEUDO_FUNCTIONAL} if it comes from the "
                "pseudopotentials) with suggested cutoffs, PAW before ultrasoft before "
                "norm-conserving. Hybrids (PBE0, HSE) use their parent functional's files and "
                "prefer norm-conserving ones. Change the directories in Preferences."
            ),
        )

    def _tab_resources(self) -> QWidget:
        form = QFormLayout()
        self.target = _combo(
            [("local", "This computer"), ("export", "Export only (run elsewhere)")], self
        )
        self._field(form, "Run on", self.target)
        cpus = os.cpu_count() or 1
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
        return self._page(form)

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
        heading = QLabel("Input preview (pw.x)")
        heading.setProperty("role", "heading")
        self.preview = QPlainTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setFont(monospace_font())
        self.preview.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.preview.setAccessibleName("Input preview")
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
        column.addWidget(self.preview, 1)
        column.addWidget(issues_heading)
        column.addWidget(self.issues)
        column.addWidget(
            self._note(
                "Written by PWGui's pw.x writer. Inputs with errors are shown for reference but "
                "cannot be exported or run."
            )
        )
        return pane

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
        self.calc_type.currentIndexChanged.connect(self._on_calc_type_changed)
        self.precision.currentIndexChanged.connect(self._apply_precision_level)
        self.functional.currentIndexChanged.connect(self._choose_default_pseudos)
        self.occupations.currentIndexChanged.connect(self._on_occupations_changed)

    def _apply_precision_level(self) -> None:
        """Set the fields a precision level controls (core values; the user may edit them)."""
        options = CalcOptions(precision=self.precision.currentData())
        level = options.level
        selected = {el: p for el, p in self.selected_pseudos().items() if p is not None}
        ecutwfc, ecutrho, _missing = cutoffs(selected, options)
        self.ecutwfc.setValue(ecutwfc)
        self.ecutrho.setValue(ecutrho)
        base = suggested_cutoffs(selected.values())
        text = f"Suggested by the pseudopotentials: {base.ecutwfc:.0f} / {base.ecutrho:.0f} Ry"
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
        self.relax_box.setEnabled(calc in RELAX_TYPES)
        self.md_box.setEnabled(calc in MD_TYPES)
        self.cell_dofree.setEnabled(calc in CELL_TYPES)
        self.press.setEnabled(calc in CELL_TYPES)

    def _on_occupations_changed(self) -> None:
        smearing = self.occupations.currentData() == "smearing"
        self.smearing.setEnabled(smearing)
        self.degauss.setEnabled(smearing)

    def kmesh(self) -> tuple[int, int, int]:
        return mesh_from_spacing(self.structure.cell, self.kspacing.value(), self.structure.pbc)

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
            calculation=self.calc_type.currentData(),
            precision=self.precision.currentData(),
            title=self.title_edit.text(),
            prefix=self.prefix_edit.text() or DEFAULT_PREFIX,
            ecutwfc_ry=self.ecutwfc.value(),
            ecutrho_ry=self.ecutrho.value(),
            kspacing=self.kspacing.value(),
            functional=self.functional.currentData() or None,
            spin=self.spin.currentData(),
            occupations=self.occupations.currentData(),
            smearing=self.smearing.currentData(),
            degauss_ev=self.degauss.value(),
            vdw=self.vdw.currentData() or None,
            charge=self.charge.value(),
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
            ),
            overrides=overrides,
        )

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
        self._choosing = True
        try:
            for el, combo in self.pseudo_combos.items():
                if el in self._pseudos_by_hand:
                    continue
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
            if item is not None:
                item.setText(info.describe() if info else "")
                item.setToolTip(str(info.path) if info else "")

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
        for (namelist, name), value in sorted(self.overrides.items()):
            row = table.rowCount()
            table.insertRow(row)
            key = QTableWidgetItem(f"&{namelist.upper()} {name}")
            key.setData(Qt.ItemDataRole.UserRole, (namelist, name))
            table.setItem(row, 0, key)
            table.setItem(row, 1, QTableWidgetItem(format_value(value)))
        table.resizeColumnToContents(0)

    def _selected_override(self) -> tuple[str, str] | None:
        row = self.overrides_table.currentRow()
        item = self.overrides_table.item(row, 0) if row >= 0 else None
        key = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
        return (str(key[0]), str(key[1])) if key else None

    def _remove_override(self) -> None:
        key = self._selected_override()
        if key is not None:
            self.overrides.pop(key, None)
            self._fill_overrides_table()
            self._timer.start()

    def _edit_override(self, _row: int, _column: int) -> None:
        key = self._selected_override()
        if key is not None:
            self.expert_browser.select(key[1], key[0])
            self.expert_value.setFocus()

    def command(self) -> str:
        n, k = self.nprocs.value(), self.npool.value()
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
        mesh = self.kmesh()
        self.kmesh_label.setText(f"{mesh[0]} × {mesh[1]} × {mesh[2]}  (Γ-centered)")
        self.command_label.setText(self.command())
        calc = self.calculation()
        self.preview.setPlainText(calc.to_text(force=True))
        issues = self._bad_numbers() + calc.validate()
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
        if self.nprocs.value() > 1 and not self.config.mpirun:
            issues.append(
                Issue(
                    "warning",
                    "resources.no_mpi_launcher",
                    "No MPI launcher is configured, so pw.x would run serially. Set the launcher "
                    "matching your QE build in Preferences → Quantum ESPRESSO.",
                    "resources.nprocs",
                )
            )
        self.current_issues = issues
        self._show_issues(issues)
        self._update_run_button()
        self._update_export_button()

    def _run_blocker(self) -> str | None:
        """Why Run is unavailable (None if it is available)."""
        if self.target.currentData() != "local":
            return "Run on is set to export only."
        if self.config.find_executable("pw.x") is None:
            return "pw.x was not found: set the QE directory in Preferences → Quantum ESPRESSO."
        if has_errors(self.current_issues):
            return "Fix the errors listed under Issues first."
        return None

    def _update_export_button(self) -> None:
        errors = has_errors(self.current_issues)
        self.export_button.setEnabled(not errors)
        self.export_button.setToolTip(
            "Fix the errors listed under Issues first."
            if errors
            else "Write pw.in, the pseudopotentials, run.sh and a Slurm template to a directory"
        )

    def show_export(self) -> None:
        """Set Run on to export only and focus Export Deck (File → Export Input Deck)."""
        self.target.setCurrentIndex(self.target.findData("export"))
        self.show_run_page()
        self.export_button.setDefault(True)
        self.export_button.setFocus(Qt.FocusReason.OtherFocusReason)

    def _choose_export_dir(self) -> None:
        self.refresh()
        if has_errors(self.current_issues):
            return
        start = str(Path.home())
        chosen = QFileDialog.getExistingDirectory(self, "Export Input Deck To", start)
        if not chosen:
            return
        dest = Path(chosen)
        overwrite = False
        if any(dest.iterdir()):
            answer = QMessageBox.question(
                self,
                "Directory not empty",
                f"{dest} is not empty. Write the deck into it anyway? Files with the same names "
                "are replaced; other files are kept.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
            overwrite = True
        self.export_to(dest, overwrite=overwrite)

    def export_to(
        self, dest: Path, overwrite: bool = False, on_done: Callable[[Path], None] | None = None
    ) -> None:
        """Write the deck in the background; report the outcome in a message box."""
        calc, spec, config = self.calculation(), self.run_spec(), self.config
        self.export_button.setEnabled(False)

        def done(deck: Path) -> None:
            self.last_export = deck
            self._update_export_button()
            log.info("Input deck written to %s", deck)
            if on_done is not None:
                on_done(deck)
            else:
                QMessageBox.information(
                    self,
                    "Deck exported",
                    f"The input deck was written to\n{deck}\n\nRun it there with:  bash run.sh\n"
                    "For Slurm, edit job.slurm (lines marked EDIT) and submit it with sbatch.",
                )

        def failed(exc: BaseException) -> None:
            self._update_export_button()
            QMessageBox.warning(self, "Export failed", str(exc))

        run_in_background(
            lambda: export_deck(calc, dest, run_spec=spec, config=config, overwrite=overwrite),
            done,
            failed,
            owner=self,
        )

    def _update_run_button(self) -> None:
        blocker = self._run_blocker()
        self.run_button.setEnabled(blocker is None)
        self.run_button.setToolTip(
            blocker or "Run pw.x on this computer; progress and results appear in the Jobs panel."
        )

    def run_spec(self) -> RunSpec:
        nprocs = self.nprocs.value()
        npool = self.npool.value()
        return RunSpec(
            nprocs=nprocs,
            npool=npool if 1 < npool <= nprocs else None,
            omp_threads=self.threads.value(),
        )

    def show_run_page(self) -> None:
        """Select the Resources section and focus Run (or the reason it is unavailable)."""
        for row in range(self.nav.count()):
            if self.nav.item(row).text() == "Resources":
                self.nav.setCurrentRow(row)
        self.refresh()
        self.run_button.setDefault(True)
        self.run_button.setFocus(Qt.FocusReason.OtherFocusReason)

    def _request_run(self) -> None:
        self.refresh()
        if self._run_blocker() is not None:
            return
        self.run_request = (self.calculation(), self.run_spec())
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
        QGuiApplication.clipboard().setText(self.preview.toPlainText())


__all__ = ["CalculationSetupDialog"]
