# SPDX-License-Identifier: GPL-3.0-or-later
"""Builder dialogs (Build menu): a form beside a live 3D preview of the result.

Each dialog is a view of a core builder (:mod:`pwgui.core.structure.build`, ``surface``,
``sites``): :meth:`BuilderDialog.structure` is the core result for the current fields and
:meth:`BuilderDialog.issues` the core issues, shown inline under their field (keyed by the
issue's ``where``, most severe wins) and in the issues list. Build is enabled when there are no
errors; after ``exec()`` the result is :attr:`BuilderDialog.built`.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Any

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pwgui.config import Config
from pwgui.core.codes.detect import missing_message
from pwgui.core.qe.validate import LEVEL_PREFIX, Issue
from pwgui.core.structure import build, interface, packing, sites, surface, tightbinding
from pwgui.core.structure.io import read_structure
from pwgui.core.structure.model import Structure
from pwgui.errors import PwguiError
from pwgui.gui.help_viewer import leave_help_usable
from pwgui.gui.viewer3d.structure_view import StructureView
from pwgui.gui.workers import run_in_background

_SEVERITY = {"info": 0, "warning": 1, "error": 2}
REFRESH_MS = 150
FORM_WIDTH = 420


def _spin(low: int, high: int, value: int) -> QSpinBox:
    box = QSpinBox()
    box.setRange(low, high)
    box.setValue(value)
    return box


def _dspin(
    low: float, high: float, value: float, decimals: int = 3, suffix: str = ""
) -> QDoubleSpinBox:
    box = QDoubleSpinBox()
    box.setRange(low, high)
    box.setDecimals(decimals)
    box.setValue(value)
    if suffix:
        box.setSuffix(suffix)
    return box


class BuilderDialog(QDialog):
    """Base: subclasses add fields with :meth:`field`, and implement :meth:`compute`, which
    returns the issues and the structure (None when there are errors)."""

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        leave_help_usable(self)
        self.setWindowTitle(title)
        self.built: Structure | None = None
        self._structure: Structure | None = None
        self._issues: list[Issue] = []
        self._issue_labels: dict[str, QLabel] = {}
        self._shown_cell: Any = None
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(REFRESH_MS)
        self._timer.timeout.connect(self.refresh)

        form_pane = QWidget(self)
        form_pane.setMaximumWidth(FORM_WIDTH + 40)
        column = QVBoxLayout(form_pane)
        column.setContentsMargins(0, 0, 0, 0)
        self.form = QFormLayout()
        self.form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        column.addLayout(self.form)
        column.addStretch(1)
        self.summary = QLabel()
        self.summary.setProperty("role", "muted")
        self.summary.setWordWrap(True)
        column.addWidget(self.summary)
        heading = QLabel("Issues")
        heading.setProperty("role", "heading")
        column.addWidget(heading)
        self.issue_list = QListWidget()
        self.issue_list.setAccessibleName("Issues")
        self.issue_list.setWordWrap(True)
        self.issue_list.setMaximumHeight(110)
        column.addWidget(self.issue_list)

        self.preview = StructureView(Structure.from_ase(_placeholder_atoms()).to_ase(), self)
        self.finished.connect(lambda _code: self.preview.dispose())
        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.addWidget(form_pane)
        splitter.addWidget(self.preview)
        splitter.setStretchFactor(1, 1)
        splitter.setChildrenCollapsible(False)

        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.build_button = self.buttons.addButton("Build", QDialogButtonBox.ButtonRole.AcceptRole)
        for button in self.buttons.buttons():
            if isinstance(button, QPushButton):
                button.setAutoDefault(False)  # Enter builds; Cancel must not grab it with focus
        self.build_button.setDefault(True)
        self.buttons.accepted.connect(self._accept)
        self.buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.addWidget(splitter, 1)
        layout.addWidget(self.buttons)
        self.resize(1000, 620)

    # ------------------------------------------------------------------ fields
    def field(
        self, label: str, widget: QWidget, where: str | None = None, tip: str = ""
    ) -> QWidget:
        """Add a form row; issues whose ``where`` is ``where`` appear under it."""
        if tip:
            widget.setToolTip(tip)
        if where is None:
            self.form.addRow(label, widget)
            return widget
        holder = QWidget()
        box = QVBoxLayout(holder)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(2)
        box.addWidget(widget)
        issue = QLabel()
        issue.setWordWrap(True)
        issue.hide()
        box.addWidget(issue)
        self._issue_labels[where] = issue
        self.form.addRow(label, holder)
        return widget

    def changed(self, *_args: object) -> None:
        """A field changed: refresh soon (edits come in bursts)."""
        self._timer.start()

    def watch(self, *widgets: QWidget) -> None:
        for w in widgets:
            for signal in ("valueChanged", "textChanged", "currentIndexChanged", "toggled"):
                if hasattr(w, signal):
                    getattr(w, signal).connect(self.changed)
                    break

    # ------------------------------------------------------------------ results
    def compute(self) -> tuple[list[Issue], Structure | None]:
        raise NotImplementedError

    def structure(self) -> Structure | None:
        """The result for the current fields (None with errors)."""
        return self._structure

    def issues(self) -> list[Issue]:
        return list(self._issues)

    def refresh(self) -> None:
        self._timer.stop()
        try:
            issues, result = self.compute()
        except PwguiError as exc:
            issues, result = [Issue("error", "build.failed", str(exc))], None
        if any(i.level == "error" for i in issues):
            result = None
        self._issues, self._structure = issues, result
        self._show_issues(issues)
        self.build_button.setEnabled(result is not None)
        if result is not None:
            reset = self._shown_cell is None or not _same_cell(self._shown_cell, result.cell)
            self._shown_cell = result.cell
            self.preview.set_atoms(result.to_ase(), reset_camera=reset)
            self.preview.set_selection(self.highlight(result))
            self.summary.setText(self.describe(result))
        else:
            self.summary.setText("")

    def highlight(self, result: Structure) -> list[int]:
        """Atoms to highlight in the preview (e.g. a new adsorbate)."""
        return []

    def describe(self, result: Structure) -> str:
        a, b, c, alpha, beta, gamma = result.cellpar()
        return (
            f"{result.label or result.formula}: {result.formula}, {result.nat} atoms. "
            f"a = {a:.3f}, b = {b:.3f}, c = {c:.3f} Å, α = {alpha:.1f}°, β = {beta:.1f}°, "
            f"γ = {gamma:.1f}°."
        )

    def _show_issues(self, issues: list[Issue]) -> None:
        for label in self._issue_labels.values():
            label.hide()
        self.issue_list.clear()
        shown: dict[str, int] = {}
        for issue in issues:
            text = f"{LEVEL_PREFIX[issue.level]}: {issue.message}"
            self.issue_list.addItem(QListWidgetItem(text))
            where = (issue.where or "").split(".")[0] if issue.where else ""
            for key in (issue.where or "", where):
                target = self._issue_labels.get(key)
                if target is None:
                    continue
                severity = _SEVERITY[issue.level]
                if severity > shown.get(key, -1):
                    shown[key] = severity
                    target.setText(text)
                    target.setProperty("role", f"issue-{issue.level}")
                    target.style().unpolish(target)
                    target.style().polish(target)
                    target.show()
                break
        if not issues:
            self.issue_list.addItem("No issues found.")

    def _accept(self) -> None:
        self.refresh()
        if self._structure is not None:
            self.built = self._structure
            self.accept()


def _placeholder_atoms() -> Any:
    from ase import Atoms

    return Atoms("H", cell=[3, 3, 3], pbc=True)


def _same_cell(a: Any, b: Any) -> bool:
    import numpy as np

    return bool(np.allclose(a, b, atol=1e-6))


def _fraction(text: str) -> float:
    return float(Fraction(text.strip()))


# =========================================================================== molecule
class MoleculeDialog(BuilderDialog):
    """A gas molecule in a cubic box: the reference runs of phase diagrams (Γ point)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Molecule in a Box", parent)
        from ase.collections import g2

        self.name = QComboBox()
        self.name.setEditable(True)
        common = ["O2", "H2", "N2", "CO", "CO2", "H2O", "NH3", "CH4", "F2", "Cl2"]
        self.name.addItems(common + [n for n in sorted(g2.names) if n not in common])
        self.field(
            "Molecule",
            self.name,
            "name",
            "A molecule of ASE's g2 set. O2 starts as a triplet.",
        )
        self.vacuum = _dspin(1.0, 50.0, build.MIN_BOX_VACUUM, 1, " Å")
        self.field("Vacuum", self.vacuum, "vacuum", "Space between the molecule and the box walls.")
        self.watch(self.name, self.vacuum)
        self.name.editTextChanged.connect(self.changed)
        self.refresh()

    def set_molecule(self, name: str, vacuum: float | None = None) -> None:
        self.name.setCurrentText(name)
        if vacuum is not None:
            self.vacuum.setValue(vacuum)
        self.refresh()

    def compute(self) -> tuple[list[Issue], Structure | None]:
        name, vacuum = self.name.currentText().strip(), self.vacuum.value()
        issues = build.molecule_issues(name, vacuum)
        if any(i.level == "error" for i in issues):
            return issues, None
        return issues, build.molecule_in_box(name, vacuum)


# =========================================================================== crystal
class CrystalDialog(BuilderDialog):
    """A crystal from its space group, free lattice parameters and asymmetric unit."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Crystal from Space Group", parent)
        self.spacegroup = QComboBox()
        self.spacegroup.setEditable(True)
        for n in range(1, 231):
            self.spacegroup.addItem(f"{n}  {build.spacegroup_symbol(n)}", n)
        self.spacegroup.setCurrentIndex(224)
        self.field(
            "Space group",
            self.spacegroup,
            "spacegroup",
            "Number or Hermann–Mauguin symbol (Fm-3m, P6_3mc). Monoclinic groups use the unique "
            "axis b; rhombohedral groups hexagonal axes.",
        )
        self.lattice: dict[str, QDoubleSpinBox] = {}
        for name in build.PARAMETERS:
            length = name in ("a", "b", "c")
            box = _dspin(
                0.0,
                100.0 if length else 179.99,
                3.61 if length else 90.0,
                4 if length else 2,
                " Å" if length else "°",
            )
            self.lattice[name] = box
            self.field(
                {"alpha": "α", "beta": "β", "gamma": "γ"}.get(name, name), box, f"lattice.{name}"
            )
        self.field("", QLabel(), "lattice")
        self.sites = QTableWidget(0, 6)
        self.sites.setHorizontalHeaderLabels(["Element", "x", "y", "z", "Kind", "μB"])
        header = self.sites.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        header.setMinimumSectionSize(36)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        for column, tip in enumerate(
            [
                "Chemical symbol",
                "Fractional x",
                "Fractional y",
                "Fractional z",
                "QE species label (optional)",
                "Initial moment in μB (optional)",
            ]
        ):
            item = self.sites.horizontalHeaderItem(column)
            if item is not None:
                item.setToolTip(tip)
        self.sites.setMinimumHeight(140)
        self.field("Sites", self.sites, "sites", "Fractional coordinates; fractions like 1/3 work.")
        buttons = QWidget()
        row = QHBoxLayout(buttons)
        row.setContentsMargins(0, 0, 0, 0)
        add, remove = QPushButton("Add Site"), QPushButton("Remove Site")
        for button in (add, remove):
            button.setAutoDefault(False)  # Enter builds
        add.clicked.connect(lambda: self.add_site("H", (0, 0, 0)))
        remove.clicked.connect(self._remove_site)
        row.addWidget(add)
        row.addWidget(remove)
        row.addStretch(1)
        self.form.addRow("", buttons)
        self.label = QLineEdit()
        self.label.setPlaceholderText("Formula and space group")
        self.field("Name", self.label)
        self.add_site("Cu", (0, 0, 0))
        self.watch(self.spacegroup, self.label, *self.lattice.values())
        self.spacegroup.editTextChanged.connect(self.changed)
        self.sites.itemChanged.connect(self.changed)
        self.refresh()

    def add_site(
        self, element: str, position: tuple[float | str, ...], kind: str = "", moment: str = ""
    ) -> None:
        row = self.sites.rowCount()
        self.sites.insertRow(row)
        for col, value in enumerate([element, *(str(p) for p in position), kind, moment]):
            self.sites.setItem(row, col, QTableWidgetItem(str(value)))
        self.changed()

    def _remove_site(self) -> None:
        rows = sorted({i.row() for i in self.sites.selectedIndexes()}, reverse=True) or [
            self.sites.rowCount() - 1
        ]
        for row in rows:
            if row >= 0:
                self.sites.removeRow(row)
        self.changed()

    def set_spacegroup(self, text: str) -> None:
        self.spacegroup.setEditText(text)
        self.refresh()

    def _cell_text(self, row: int, column: int) -> str:
        item = self.sites.item(row, column)
        return item.text() if item is not None else ""

    def _spacegroup_text(self) -> str:
        text = self.spacegroup.currentText().strip()
        return text.split()[0] if text.split() and text.split()[0].isdigit() else text

    def compute(self) -> tuple[list[Issue], Structure | None]:
        text = self._spacegroup_text()
        try:
            free = build.free_parameters(text)
        except PwguiError:
            free = build.PARAMETERS
        for name, box in self.lattice.items():
            box.setEnabled(name in free)
        try:  # show the parameters the space group fixes
            derived = build.cell_parameters(text, {n: self.lattice[n].value() for n in free})
        except PwguiError:
            derived = None
        if derived is not None:
            for name, value in zip(build.PARAMETERS, derived, strict=True):
                box = self.lattice[name]
                if name not in free and abs(box.value() - value) > 1e-9:
                    box.blockSignals(True)
                    box.setValue(value)
                    box.blockSignals(False)
        crystal_sites = []
        issues: list[Issue] = []
        for row in range(self.sites.rowCount()):
            cells = [self._cell_text(row, c) for c in range(6)]
            try:
                position = (_fraction(cells[1]), _fraction(cells[2]), _fraction(cells[3]))
                moment = _fraction(cells[5]) if cells[5].strip() else None
            except (ValueError, ZeroDivisionError):
                issues.append(
                    Issue(
                        "error",
                        "build.position",
                        f"Site {row + 1}: coordinates and moments must be numbers or fractions.",
                        "sites",
                    )
                )
                continue
            crystal_sites.append(
                build.CrystalSite(cells[0].strip(), position, cells[4].strip(), moment)
            )
        spec = build.CrystalSpec(
            text,
            tuple(crystal_sites),
            {n: self.lattice[n].value() for n in free},
            self.label.text().strip(),
        )
        issues += build.crystal_issues(spec)
        if any(i.level == "error" for i in issues):
            return issues, None
        return issues, build.build_crystal(spec)


# =========================================================================== supercell
class SupercellDialog(BuilderDialog):
    """Supercells and integer transforms, or the standardized primitive/conventional cell."""

    def __init__(self, structure: Structure, parent: QWidget | None = None) -> None:
        super().__init__("Supercell / Transform", parent)
        self.parent_structure = structure
        modes = QWidget()
        row = QHBoxLayout(modes)
        row.setContentsMargins(0, 0, 0, 0)
        self.mode = QButtonGroup(self)
        self.mode_buttons: dict[str, QRadioButton] = {}
        for name, text in [
            ("supercell", "Supercell"),
            ("primitive", "Primitive"),
            ("conventional", "Conventional"),
        ]:
            button = QRadioButton(text)
            self.mode.addButton(button)
            self.mode_buttons[name] = button
            row.addWidget(button)
            button.toggled.connect(self.changed)
        self.mode_buttons["supercell"].setChecked(True)
        self.field("Cell", modes)
        grid = QWidget()
        rows = QVBoxLayout(grid)
        rows.setContentsMargins(0, 0, 0, 0)
        self.matrix: list[list[QSpinBox]] = []
        for i in range(3):
            line = QHBoxLayout()
            boxes = [_spin(-20, 20, 2 if i == j else 0) for j in range(3)]
            for box in boxes:
                line.addWidget(box)
                box.valueChanged.connect(self.changed)
            rows.addLayout(line)
            self.matrix.append(boxes)
        self.field(
            "Matrix",
            grid,
            "matrix",
            "Rows are the new lattice vectors in units of the current ones (diagonal: repeats).",
        )
        self.symprec = _dspin(1e-5, 0.5, 1e-5, 5, " Å")
        self.field("Symmetry tolerance", self.symprec, "symprec")
        self.symprec.valueChanged.connect(self.changed)
        self.refresh()

    def set_mode(self, mode: str) -> None:
        self.mode_buttons[mode].setChecked(True)
        self.refresh()

    def set_matrix(self, values: list[list[int]]) -> None:
        for i in range(3):
            for j in range(3):
                self.matrix[i][j].setValue(values[i][j])
        self.refresh()

    def compute(self) -> tuple[list[Issue], Structure | None]:
        s = self.parent_structure
        supercell = self.mode_buttons["supercell"].isChecked()
        for line in self.matrix:
            for box in line:
                box.setEnabled(supercell)
        self.symprec.setEnabled(not supercell)
        if supercell:
            m = [[box.value() for box in line] for line in self.matrix]
            issues = build.supercell_issues(s, m)
            ok = not any(i.level == "error" for i in issues)
            return issues, _keep_label(s, build.supercell(s, m)) if ok else None
        issues = build.standardize_issues(s, self.symprec.value())
        make = (
            build.primitive_cell
            if self.mode_buttons["primitive"].isChecked()
            else build.conventional_cell
        )
        ok = not any(i.level == "error" for i in issues)
        return issues, _keep_label(s, make(s, self.symprec.value())) if ok else None


def _keep_label(parent: Structure, result: Structure) -> Structure:
    return dataclasses.replace(result, label=parent.label) if parent.label else result


# =========================================================================== slab
class SlabDialog(BuilderDialog):
    """A surface slab: Miller indices, atomic layers, vacuum, termination, fixed layers."""

    def __init__(self, structure: Structure, parent: QWidget | None = None) -> None:
        super().__init__("Surface Slab", parent)
        self.bulk = structure
        self._terminations: list[surface.Termination] = []
        self._key: tuple[Any, ...] | None = None
        self.miller = QLineEdit("111")
        self.field(
            "Miller indices", self.miller, "miller", "Of the conventional cell: 111, 1,1,0 or 0001."
        )
        self.layers = _spin(1, 60, 4)
        self.field("Layers", self.layers, "layers", "Atomic layers (planes of atoms).")
        self.vacuum = _dspin(0.0, 100.0, surface.DEFAULT_VACUUM, 2, " Å")
        self.field(
            "Vacuum", self.vacuum, "vacuum", "The gap between the slab and its periodic image."
        )
        self.termination_list = QListWidget()
        self.termination_list.setMinimumHeight(90)
        self.termination_list.currentRowChanged.connect(self.changed)
        self.field("Termination", self.termination_list, "termination")
        self.symmetric_only = QCheckBox("Symmetric slabs only")
        self.symmetric_only.toggled.connect(self._fill_terminations)
        self.field("", self.symmetric_only)
        self.fix_bottom = _spin(0, 59, 0)
        self.field("Fix bottom layers", self.fix_bottom, "fix_bottom", "Frozen in relaxations.")
        self.watch(self.miller, self.layers, self.vacuum, self.fix_bottom)
        self.refresh()

    def spec(self) -> surface.SlabSpec:
        item = self.termination_list.currentItem()
        index = int(item.data(Qt.ItemDataRole.UserRole)) if item is not None else 0
        try:
            miller: tuple[int, ...] = surface.miller_indices(self.miller.text())
        except PwguiError:
            miller = (0, 0, 0)
        return surface.SlabSpec(
            miller,
            layers=self.layers.value(),
            vacuum=self.vacuum.value(),
            termination=index,
            fix_bottom=self.fix_bottom.value(),
        )

    def terminations(self) -> list[surface.Termination]:
        return list(self._terminations)

    def _fill_terminations(self) -> None:
        current = self.termination_list.currentItem()
        keep = int(current.data(Qt.ItemDataRole.UserRole)) if current is not None else 0
        self.termination_list.blockSignals(True)
        self.termination_list.clear()
        for t in self._terminations:
            if self.symmetric_only.isChecked() and not t.symmetric:
                continue
            item = QListWidgetItem(f"{t.index + 1}. {t.description}, {t.structure.nat} atoms")
            item.setData(Qt.ItemDataRole.UserRole, t.index)
            self.termination_list.addItem(item)
            if t.index == keep:
                self.termination_list.setCurrentItem(item)
        if self.termination_list.currentItem() is None and self.termination_list.count():
            self.termination_list.setCurrentRow(0)
        self.termination_list.blockSignals(False)
        self.changed()

    def select_termination(self, index: int) -> None:
        for row in range(self.termination_list.count()):
            if self.termination_list.item(row).data(Qt.ItemDataRole.UserRole) == index:
                self.termination_list.setCurrentRow(row)
        self.refresh()

    def compute(self) -> tuple[list[Issue], Structure | None]:
        spec = self.spec()
        key = (spec.miller, spec.layers, spec.tolerance)
        errors = [
            i
            for i in surface.slab_issues(
                self.bulk, dataclasses.replace(spec, termination=0, fix_bottom=0)
            )
            if i.level == "error"
        ]
        if key != self._key:
            self._key = key
            self._terminations = [] if errors else surface.terminations(self.bulk, spec)
            self._fill_terminations()
            spec = self.spec()
        if self.termination_list.count() == 0 and not errors:
            return [
                Issue(
                    "error",
                    "slab.termination",
                    "No termination is symmetric: untick Symmetric slabs only.",
                    "termination",
                )
            ], None
        issues = surface.slab_issues(self.bulk, spec)
        if any(i.level == "error" for i in issues):
            return issues, None
        return issues, surface.build_slab(self.bulk, spec)

    def highlight(self, result: Structure) -> list[int]:
        assert result.fixed is not None
        return [int(i) for i in result.fixed.any(axis=1).nonzero()[0]]

    def describe(self, result: Structure) -> str:
        text = super().describe(result)
        n = self.fix_bottom.value()
        if n:
            text += f" The {n} fixed bottom layer{'s are' if n > 1 else ' is'} highlighted."
        return text


# =========================================================================== interfaces
class InterfaceDialog(BuilderDialog):
    """Another slab or layer on top of this one, in a cell that fits both."""

    def __init__(
        self,
        structure: Structure,
        films: Sequence[tuple[str, Structure]] = (),
        parent: QWidget | None = None,
    ) -> None:
        super().__init__("Interface", parent)
        self.substrate = structure
        self._matches: list[interface.Match] = []
        self._key: tuple[Any, ...] | None = None
        name = QLabel(structure.label or structure.formula)
        name.setWordWrap(True)
        self.field("Substrate", name, "substrate", "The structure the dialog was opened for.")
        chooser = QWidget()
        row = QHBoxLayout(chooser)
        row.setContentsMargins(0, 0, 0, 0)
        self.film = QComboBox()
        self.film.setAccessibleName("Film")
        self.film.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        for label, film in films:
            self.film.addItem(label, film)
        self.file_button = QPushButton("File…")
        self.file_button.setAutoDefault(False)
        self.file_button.clicked.connect(self._open_film)
        row.addWidget(self.film, 1)
        row.addWidget(self.file_button)
        self.field("Film", chooser, "film", "The slab or layer that goes on top.")
        self.flip = QCheckBox("Turn the film upside down")
        self.field("", self.flip)
        self.max_area = _dspin(1.0, 600.0, interface.DEFAULT_MAX_AREA, 0, " Å²")
        self.field("Largest area", self.max_area, "max_area", "Of the common surface cell.")
        self.max_strain = _dspin(0.01, 15.0, 100 * interface.DEFAULT_MAX_STRAIN, 2, " %")
        self.field("Largest strain", self.max_strain, "max_strain", "In any direction.")
        self.match_list = QListWidget()
        self.match_list.setAccessibleName("Common cells")
        self.match_list.setMinimumHeight(130)
        self.match_list.currentRowChanged.connect(self.changed)
        self.field("Common cell", self.match_list, "match")
        self.strained = QComboBox()
        for label, value in (("Film", "film"), ("Substrate", "substrate"), ("Both, half", "both")):
            self.strained.addItem(label, value)
        self.field("Strained", self.strained, None, "Which lattice adapts to the common cell.")
        self.distance = _dspin(0.0, 10.0, 0.0, 2, " Å")
        self.distance.setSpecialValueText("Automatic (covalent contact)")
        self.field("Distance", self.distance, "distance", "Between the facing layers.")
        shift = QWidget()
        row = QHBoxLayout(shift)
        row.setContentsMargins(0, 0, 0, 0)
        self.shift = [_dspin(-1.0, 1.0, 0.0, 3), _dspin(-1.0, 1.0, 0.0, 3)]
        for box, axis in zip(self.shift, "ab", strict=True):
            box.setSingleStep(0.05)
            box.setAccessibleName(f"Shift along {axis}")
            row.addWidget(box)
        self.field("Shift film", shift, None, "In fractions of the substrate's a and b.")
        self.vacuum = _dspin(0.0, 100.0, surface.DEFAULT_VACUUM, 2, " Å")
        self.field("Vacuum", self.vacuum, "vacuum")
        self.superlattice = QCheckBox("Superlattice: no vacuum, the slabs alternate")
        self.superlattice.toggled.connect(self.vacuum.setDisabled)
        self.field("", self.superlattice)
        self.watch(
            self.film, self.flip, self.max_area, self.max_strain, self.strained, self.distance,
            *self.shift, self.vacuum, self.superlattice,
        )  # fmt: skip
        self.resize(1050, 760)
        self.refresh()

    def film_structure(self) -> Structure | None:
        film = self.film.currentData()
        return film if isinstance(film, Structure) else None

    def ask_file(self) -> str:
        """A structure file for the film (tests patch this)."""
        path, _ = QFileDialog.getOpenFileName(self, "Film")
        return path

    def _open_film(self) -> None:
        path = self.ask_file()
        if not path:
            return
        try:
            film = read_structure(path)
        except (PwguiError, OSError) as exc:
            QMessageBox.warning(self, "Cannot read the film", str(exc))
            return
        self.film.addItem(film.label or film.formula, film)
        self.film.setCurrentIndex(self.film.count() - 1)
        self.refresh()

    def matches(self) -> list[interface.Match]:
        return list(self._matches)

    def select_match(self, index: int) -> None:
        self.match_list.setCurrentRow(index)
        self.refresh()

    def spec(self) -> interface.InterfaceSpec:
        return interface.InterfaceSpec(
            match=max(self.match_list.currentRow(), 0),
            max_area=self.max_area.value(),
            max_strain=self.max_strain.value() / 100,
            strained=self.strained.currentData(),
            distance=self.distance.value() or None,
            shift=(self.shift[0].value(), self.shift[1].value()),
            flip=self.flip.isChecked(),
            vacuum=self.vacuum.value(),
            superlattice=self.superlattice.isChecked(),
        )

    def _fill_matches(self) -> None:
        self.match_list.blockSignals(True)
        self.match_list.clear()
        self.match_list.addItems([f"{m.index + 1}. {m.description}" for m in self._matches])
        for row, match in enumerate(self._matches):
            self.match_list.item(row).setToolTip(match.description)
        self.match_list.setCurrentRow(0 if self._matches else -1)
        self.match_list.blockSignals(False)

    def compute(self) -> tuple[list[Issue], Structure | None]:
        film = self.film_structure()
        if film is None:
            text = "Open the slab that goes on top, or choose its file."
            return [Issue("error", "interface.film", text, "film")], None
        spec = self.spec()
        issues = interface.spec_issues(self.substrate, film, spec)
        if any(i.level == "error" for i in issues):
            self._key, self._matches = None, []
            self._fill_matches()
            return issues, None
        key = (film.id, spec.max_area, spec.max_strain, spec.flip)
        if key != self._key:
            self._key = key
            self._matches = interface.find_matches(
                self.substrate, film, spec.max_area, spec.max_strain, spec.flip
            )
            self._fill_matches()
            spec = self.spec()
        issues = interface.interface_issues(self.substrate, film, spec, self._matches)
        if any(i.level == "error" for i in issues):
            return issues, None
        return issues, interface.build_interface(self.substrate, film, spec, self._matches)


# =========================================================================== adsorbates
class AdsorbateDialog(BuilderDialog):
    """An atom or molecule on a site of a slab's top or bottom surface."""

    def __init__(self, structure: Structure, parent: QWidget | None = None) -> None:
        super().__init__("Adsorbate", parent)
        self.slab = structure
        self._sites: list[sites.AdsorptionSite] = []
        self._key: tuple[Any, ...] | None = None
        self.adsorbate = QComboBox()
        self.adsorbate.setEditable(True)
        self.adsorbate.addItems(list(sites.ADSORBATES))
        self.adsorbate.setCurrentText("O")
        self.field("Adsorbate", self.adsorbate, "adsorbate", "An element or a small molecule.")
        self.side = QComboBox()
        self.side.addItem("Top surface", "top")
        self.side.addItem("Bottom surface", "bottom")
        self.field("Surface", self.side)
        cells = QWidget()
        row = QHBoxLayout(cells)
        row.setContentsMargins(0, 0, 0, 0)
        self.repeat = [_spin(1, 10, 1), _spin(1, 10, 1)]
        row.addWidget(self.repeat[0])
        row.addWidget(QLabel("×"))
        row.addWidget(self.repeat[1])
        row.addStretch(1)
        self.field("In-plane cells", cells, "matrix", "A larger surface cell lowers the coverage.")
        self.site_list = QListWidget()
        self.site_list.setMinimumHeight(110)
        self.site_list.currentRowChanged.connect(self.changed)
        self.field("Site", self.site_list, "site")
        self.height_box = _dspin(0.0, 10.0, 0.0, 3, " Å")
        self.height_box.setSpecialValueText("Automatic (bond length)")
        self.field(
            "Height", self.height_box, "height", "Of the binding atom above the surface layer."
        )
        self.rotation = _dspin(-180.0, 180.0, 0.0, 1, "°")
        self.field("Rotation", self.rotation, None, "About the surface normal.")
        self.watch(self.adsorbate, self.side, self.height_box, self.rotation, *self.repeat)
        self.adsorbate.editTextChanged.connect(self.changed)
        self.refresh()

    def surface_cell(self) -> Structure:
        n, m = (box.value() for box in self.repeat)
        return self.slab if n == m == 1 else build.supercell(self.slab, [n, m, 1])

    def adsorption_sites(self) -> list[sites.AdsorptionSite]:
        return list(self._sites)

    def select_site(self, label: str) -> None:
        for row, site in enumerate(self._sites):
            if site.label == label:
                self.site_list.setCurrentRow(row)
        self.refresh()

    def spec(self) -> sites.AdsorbateSpec:
        return sites.AdsorbateSpec(
            self.adsorbate.currentText().strip(),
            max(self.site_list.currentRow(), 0),
            self.side.currentData(),
            self.height_box.value() or None,
            self.rotation.value(),
        )

    def compute(self) -> tuple[list[Issue], Structure | None]:
        slab = self.surface_cell()
        key = (slab.id, self.side.currentData())
        if key != self._key:
            self._key = key
            try:
                self._sites = sites.adsorption_sites(slab, self.side.currentData())
            except PwguiError:
                self._sites = []
            keep = self.site_list.currentRow()
            self.site_list.blockSignals(True)
            self.site_list.clear()
            for site in self._sites:
                self.site_list.addItem(f"{site.label}  ×{site.multiplicity}")
            self.site_list.setCurrentRow(min(max(keep, 0), self.site_list.count() - 1))
            self.site_list.blockSignals(False)
        issues = sites.adsorbate_issues(slab, self.spec())
        if any(i.level == "error" for i in issues):
            return issues, None
        result = sites.add_adsorbate(slab, self.spec())
        if slab is not self.slab:  # the parent is the slab the user opened
            result = dataclasses.replace(
                result,
                provenance={
                    **result.provenance,
                    "parent": self.slab.id,
                    "params": {
                        **result.provenance["params"],
                        "surface_cell": [box.value() for box in self.repeat],
                    },
                },
            )
        return issues, result

    def highlight(self, result: Structure) -> list[int]:
        return list(range(self.surface_cell().nat, result.nat))

    def describe(self, result: Structure) -> str:
        try:
            per_cell = sites.coverage(self.surface_cell(), self.side.currentData())
        except PwguiError:
            return super().describe(result)
        coverage = "1 ML" if per_cell == 1 else f"1/{per_cell} ML"
        return f"{super().describe(result)} Coverage {coverage} (one adsorbate per surface cell)."


# =========================================================================== defects
class DefectDialog(BuilderDialog):
    """A vacancy or substitution on one of the inequivalent sites, optionally in a supercell."""

    def __init__(self, structure: Structure, parent: QWidget | None = None) -> None:
        super().__init__("Point Defect", parent)
        self.host = structure
        self._orbits: list[sites.SiteOrbit] = []
        self._key: str | None = None
        modes = QWidget()
        row = QHBoxLayout(modes)
        row.setContentsMargins(0, 0, 0, 0)
        self.vacancy = QRadioButton("Vacancy")
        self.substitution = QRadioButton("Substitution")
        self.vacancy.setChecked(True)
        for button in (self.vacancy, self.substitution):
            row.addWidget(button)
            button.toggled.connect(self.changed)
        row.addStretch(1)
        self.field("Defect", modes)
        cells = QWidget()
        line = QHBoxLayout(cells)
        line.setContentsMargins(0, 0, 0, 0)
        self.repeat = [_spin(1, 10, 1) for _ in range(3)]
        for i, box in enumerate(self.repeat):
            if i:
                line.addWidget(QLabel("×"))
            line.addWidget(box)
            box.valueChanged.connect(self.changed)
        line.addStretch(1)
        self.field("Supercell", cells, "structure", "Repeat the cell first: defects need room.")
        self.site_list = QListWidget()
        self.site_list.setMinimumHeight(110)
        self.site_list.currentRowChanged.connect(self.changed)
        self.field("Site", self.site_list, "site", "One site per set of symmetry-equivalent sites.")
        self.element = QLineEdit()
        self.element.setPlaceholderText("e.g. P")
        self.field("New element", self.element, "element")
        self.element.textChanged.connect(self.changed)
        self.refresh()

    def cell(self) -> Structure:
        n = [box.value() for box in self.repeat]
        return self.host if n == [1, 1, 1] else build.supercell(self.host, n)

    def orbits(self) -> list[sites.SiteOrbit]:
        return list(self._orbits)

    def compute(self) -> tuple[list[Issue], Structure | None]:
        cell = self.cell()
        self.element.setEnabled(self.substitution.isChecked())
        if cell.id != self._key:
            self._key = cell.id
            self._orbits = sites.inequivalent_sites(cell)
            keep = self.site_list.currentRow()
            self.site_list.blockSignals(True)
            self.site_list.clear()
            for orbit in self._orbits:
                self.site_list.addItem(orbit.description)
            self.site_list.setCurrentRow(min(max(keep, 0), self.site_list.count() - 1))
            self.site_list.blockSignals(False)
        issues = sites.defect_issues(cell)
        row = self.site_list.currentRow()
        if row < 0:
            return issues, None
        index = self._orbits[row].index
        if self.vacancy.isChecked():
            result = sites.vacancy(cell, index)
        else:
            element = self.element.text().strip()
            if not element:
                return [
                    *issues,
                    Issue("error", "defect.element", "Give the new element.", "element"),
                ], None
            try:
                result = sites.substitution(cell, index, element)
            except PwguiError as exc:
                return [*issues, Issue("error", "defect.element", str(exc), "element")], None
        if cell is not self.host:
            result = dataclasses.replace(
                result,
                provenance={
                    **result.provenance,
                    "parent": self.host.id,
                    "params": {
                        **result.provenance["params"],
                        "supercell": [b.value() for b in self.repeat],
                    },
                },
            )
        return issues, result

    def highlight(self, result: Structure) -> list[int]:
        row = self.site_list.currentRow()
        if self.substitution.isChecked() and 0 <= row < len(self._orbits):
            return [self._orbits[row].index]
        return []


__all__ = [
    "AdsorbateDialog",
    "BuilderDialog",
    "CrystalDialog",
    "DefectDialog",
    "InterfaceDialog",
    "MoleculeDialog",
    "SlabDialog",
    "SupercellDialog",
]


# =========================================================================== with a program
class ProgramDialog(BuilderDialog):
    """A builder whose result comes from a program: the fields only describe the run, a button
    starts it in the background, and Build takes the result while it still fits the fields.

    Subclasses give :meth:`spec` (compared with ``==``), :meth:`check` and :meth:`work`."""

    progress = Signal(object)  # from the worker's thread

    def __init__(self, title: str, program: str, run_text: str, cfg: Config, parent: Any) -> None:
        super().__init__(title, parent)
        self.cfg = cfg
        self.program = program
        self._run = 0  # the current run; an older one's result is dropped
        self.running = False
        self._stop: list[bool] = [False]
        self._done: tuple[Any, list[Issue], Structure | None] | None = None
        self.run_button = QPushButton(run_text)
        self.stop_button = QPushButton("Stop")
        for button in (self.run_button, self.stop_button):
            button.setAutoDefault(False)
        self.run_button.clicked.connect(self.start)
        self.stop_button.clicked.connect(self.stop)
        self.progress.connect(self.show_progress)
        self.finished.connect(lambda _code: self.stop())

    def add_run_row(self) -> None:
        """The buttons, below the fields."""
        row = QWidget()
        box = QHBoxLayout(row)
        box.setContentsMargins(0, 0, 0, 0)
        box.addWidget(self.run_button)
        box.addWidget(self.stop_button)
        box.addStretch(1)
        self.form.addRow("", row)

    def spec(self) -> Any:
        raise NotImplementedError

    def check(self, spec: Any) -> list[Issue]:
        raise NotImplementedError

    def work(self, spec: Any, stopped: Callable[[], bool]) -> tuple[list[Issue], Structure]:
        """The run, off the GUI thread."""
        raise NotImplementedError

    def show_progress(self, value: object) -> None:
        """A message of the running program (GUI thread)."""

    def compute(self) -> tuple[list[Issue], Structure | None]:
        spec = self.spec()
        issues = self.check(spec)
        if self.cfg.find_executable(self.program) is None:
            text = missing_message(self.cfg, self.program)
            issues = [*issues, Issue("error", "codes.missing", text)]
        ready = not any(i.level == "error" for i in issues)
        self.run_button.setEnabled(ready and not self.running)
        self.stop_button.setEnabled(self.running)
        if ready and self._done is not None and self._done[0] == spec:
            return [*issues, *self._done[1]], self._done[2]
        return issues, None

    def start(self) -> None:
        self.refresh()
        if not self.run_button.isEnabled():
            return
        spec, stop = self.spec(), [False]
        self._run += 1
        run, self._stop, self.running, self._done = self._run, stop, True, None

        def done(result: tuple[list[Issue], Structure]) -> None:
            self._finish(run, (spec, result[0], result[1]))

        def failed(exc: BaseException) -> None:
            self._finish(run, (spec, [Issue("error", f"{self.program}.failed", str(exc))], None))

        run_in_background(lambda: self.work(spec, lambda: stop[0]), done, failed, owner=self)
        self.refresh()
        self.summary.setText("Running…")

    def _finish(self, run: int, outcome: tuple[Any, list[Issue], Structure | None]) -> None:
        if run != self._run:
            return
        self.running, self._done = False, outcome
        self.refresh()

    def stop(self) -> None:
        """End the run and forget it."""
        self._stop[0] = True
        if self.running:
            self._run += 1
            self.running = False
            if self.isVisible():
                self.refresh()


class PackDialog(ProgramDialog):
    """Molecules in a box of their own or in the space around a structure (Packmol)."""

    MODES = (
        ("New box, from the density", "density"),
        ("New box, from its edges", "box"),
        ("Around the current structure", "around"),
    )

    def __init__(self, cfg: Config, around: Structure | None, parent: QWidget | None = None):
        super().__init__("Fill with Molecules", "packmol", "Pack", cfg, parent)
        from ase.collections import g2

        self.around = around
        self._names = ["H2O", *(n for n in sorted(g2.names) if n != "H2O")]
        self._molecules: dict[str, Structure] = {}
        self.table = QTableWidget(0, 2)
        self.table.setAccessibleName("Molecules")
        self.table.setHorizontalHeaderLabels(["Molecule", "Number"])
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.setFixedHeight(120)
        self.field("Molecules", self.table, "components")
        row = QWidget()
        box = QHBoxLayout(row)
        box.setContentsMargins(0, 0, 0, 0)
        self.add_button = QPushButton("Add")
        self.file_button = QPushButton("File…")
        self.remove_button = QPushButton("Remove")
        for button, slot in (
            (self.add_button, lambda: self.add_molecule("H2O", 1)),
            (self.file_button, self._open_molecule),
            (self.remove_button, self._remove),
        ):
            button.setAutoDefault(False)
            button.clicked.connect(slot)
            box.addWidget(button)
        self.file_button.setToolTip("A molecule from a file, e.g. XYZ")
        self.form.addRow("", row)
        self.mode = QComboBox()
        for text, value in self.MODES:
            if value != "around" or around is not None:
                self.mode.addItem(text, value)
        self.mode.currentIndexChanged.connect(self._show_mode)
        self.field("Where", self.mode, "around")
        self.density = _dspin(0.001, 30.0, 1.0, 3, " g/cm³")
        self.field("Density", self.density, "density", "Water: 1. The box is a cube.")
        edges = QWidget()
        box = QHBoxLayout(edges)
        box.setContentsMargins(0, 0, 0, 0)
        self.edges = [_dspin(1.0, 200.0, 10.0, 2, " Å") for _ in range(3)]
        for spin, axis in zip(self.edges, "abc", strict=True):
            spin.setAccessibleName(f"Edge {axis}")
            box.addWidget(spin)
        self.field("Edges", edges, "box")
        heights = QWidget()
        box = QHBoxLayout(heights)
        box.setContentsMargins(0, 0, 0, 0)
        top = 10.0 if around is None else float(around.cell[2, 2])
        self.heights = [_dspin(0.0, 500.0, 0.0, 2, " Å"), _dspin(0.0, 500.0, top, 2, " Å")]
        for spin, name in zip(self.heights, ("Lowest", "Highest"), strict=True):
            spin.setAccessibleName(f"{name} height")
            box.addWidget(spin)
        self.field("Heights", heights, "z_range", "Molecules stay between these heights along z.")
        self._top = self.heights[1].value()
        self.tolerance = _dspin(0.5, 10.0, packing.DEFAULT_TOLERANCE, 2, " Å")
        self.field(
            "Shortest distance",
            self.tolerance,
            "tolerance",
            "Between atoms of different molecules.",
        )
        self.seed = _spin(1, 999999, 1)
        self.field("Arrangement", self.seed, None, "Each number gives another random arrangement.")
        self.add_run_row()
        self.watch(self.mode, self.density, *self.edges, *self.heights, self.tolerance, self.seed)
        self.add_molecule("H2O", 16)
        self._show_mode()
        self.resize(1050, 720)
        self.refresh()

    def _show_mode(self, *_args: object) -> None:
        mode = self.mode.currentData()
        self.density.setEnabled(mode == "density")
        for spin in self.edges:
            spin.setEnabled(mode == "box")
        for spin in self.heights:
            spin.setEnabled(mode == "around")

    def add_molecule(self, name: str, count: int, molecule: Structure | None = None) -> None:
        row = self.table.rowCount()
        self.table.insertRow(row)
        names = QComboBox()
        names.setAccessibleName(f"Molecule {row + 1}")
        names.addItems(self._names)
        if molecule is not None:
            self._molecules[name] = molecule
            names.insertItem(0, name)
        names.setCurrentText(name)
        number = _spin(0, 9999, count)
        number.setAccessibleName(f"Number of molecule {row + 1}")
        self.table.setCellWidget(row, 0, names)
        self.table.setCellWidget(row, 1, number)
        self.watch(names, number)
        self.changed()

    def _remove(self) -> None:
        row = self.table.currentRow()
        self.table.removeRow(row if row >= 0 else self.table.rowCount() - 1)
        self.changed()

    def ask_file(self) -> str:
        """A file with one molecule (tests patch this)."""
        path, _ = QFileDialog.getOpenFileName(self, "Molecule")
        return path

    def _open_molecule(self) -> None:
        path = self.ask_file()
        if not path:
            return
        try:
            molecule = packing.molecule_from_file(path)
        except (PwguiError, OSError) as exc:
            QMessageBox.warning(self, "Cannot read the molecule", str(exc))
            return
        self.add_molecule(packing.Component(molecule, 1).name, 1, molecule)

    def _molecule(self, name: str) -> Structure:
        if name not in self._molecules:
            self._molecules[name] = packing.molecule(name)
        return self._molecules[name]

    def spec(self) -> packing.PackSpec:
        parts = []
        for row in range(self.table.rowCount()):
            names, number = self.table.cellWidget(row, 0), self.table.cellWidget(row, 1)
            assert isinstance(names, QComboBox)
            assert isinstance(number, QSpinBox)
            parts.append(packing.Component(self._molecule(names.currentText()), number.value()))
        mode = self.mode.currentData()
        low, high = (spin.value() for spin in self.heights)
        whole = low == 0 and high == self._top
        a, b, c = (spin.value() for spin in self.edges)
        return packing.PackSpec(
            tuple(parts),
            box=(a, b, c) if mode == "box" else None,
            density=self.density.value() if mode == "density" else None,
            around=self.around if mode == "around" else None,
            z_range=(low, high) if mode == "around" and not whole else None,
            tolerance=self.tolerance.value(),
            seed=self.seed.value(),
        )

    def check(self, spec: Any) -> list[Issue]:
        return packing.pack_issues(spec)

    def work(self, spec: Any, stopped: Callable[[], bool]) -> tuple[list[Issue], Structure]:
        return [], packing.pack(spec, self.cfg, cancelled=stopped)

    def describe(self, result: Structure) -> str:
        return f"{super().describe(result)} Density: {packing.density(result):.3f} g/cm³."


class XtbDialog(ProgramDialog):
    """A quick relaxation with GFN-xTB before DFT. No energy is shown: it is not a DFT energy."""

    def __init__(self, cfg: Config, structure: Structure, parent: QWidget | None = None) -> None:
        super().__init__("Quick Relaxation (xTB)", "tblite", "Relax", cfg, parent)
        self.start_structure = structure
        self._moved = 0.0
        name = QLabel(structure.label or structure.formula)
        name.setWordWrap(True)
        self.field("Structure", name)
        self.method = QComboBox()
        for value, text in tightbinding.METHODS.items():
            self.method.addItem(text, value)
        self.method.setCurrentIndex(self.method.findData(tightbinding.XtbOptions().method))
        self.field("Method", self.method)
        self.charge = _spin(-20, 20, 0)
        self.field("Charge", self.charge, "charge")
        odd = int(sum(structure.numbers)) % 2
        self.unpaired = _spin(0, 200, odd)
        self.field("Unpaired electrons", self.unpaired, "unpaired")
        self.fmax = _dspin(0.001, 5.0, tightbinding.XtbOptions().fmax_ev_ang, 3, " eV/Å")
        self.field("Largest force", self.fmax, "fmax", "The relaxation ends below this.")
        self.steps = _spin(1, 10000, tightbinding.XtbOptions().max_steps)
        self.field("Most steps", self.steps, "steps")
        note = QLabel(
            "The cell and fixed atoms stay. The result is a start for a DFT relaxation, and "
            "replaces none."
        )
        note.setWordWrap(True)
        note.setProperty("role", "muted")
        self.form.addRow("", note)
        self.add_run_row()
        self.watch(self.method, self.charge, self.unpaired, self.fmax, self.steps)
        self.preview.set_atoms(structure.to_ase())
        self.refresh()

    def spec(self) -> tightbinding.XtbOptions:
        return tightbinding.options_for(
            self.cfg,
            method=self.method.currentData(),
            charge=self.charge.value(),
            unpaired=self.unpaired.value(),
            fmax_ev_ang=self.fmax.value(),
            max_steps=self.steps.value(),
        )

    def check(self, spec: Any) -> list[Issue]:
        return tightbinding.xtb_issues(self.start_structure, spec)

    def work(self, spec: Any, stopped: Callable[[], bool]) -> tuple[list[Issue], Structure]:
        result = tightbinding.relax(
            self.start_structure, spec, self.cfg, self.progress.emit, stopped
        )
        self._moved = result.largest_move
        return result.issues(), result.structure

    def show_progress(self, value: object) -> None:
        if self.running and isinstance(value, tightbinding.XtbProgress):
            self.summary.setText(
                f"Running… step {value.step}, largest force {value.fmax_ev_ang:.2f} eV/Å"
            )

    def describe(self, result: Structure) -> str:
        return f"{super().describe(result)} An atom moved by up to {self._moved:.2f} Å."
