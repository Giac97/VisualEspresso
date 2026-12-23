# SPDX-License-Identifier: GPL-3.0-or-later
"""Phase diagram from finished runs (M5 WP6a): choose phases, reservoirs and ranges, then read the
stable phase at every point.

The document is a view of core ``pwgui.core.thermo``: ``spec()`` is the form as a
:class:`PhaseDiagramSpec`, ``compute()`` builds the system (``build``, the project's runs), shows
core ``check`` issues and plots ``evaluate``. Tests read ``plot``/``map`` (``curves()``,
``regions()``), ``crossings()`` and ``issues()``, never pixels.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import cast

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pwgui.core.project.store import DiagramRecord
from pwgui.core.qe.validate import Issue
from pwgui.core.thermo.compat import check
from pwgui.core.thermo.diagram import EV_ANG2_TO_JM2, Diagram, evaluate
from pwgui.core.thermo.export import write_csv
from pwgui.core.thermo.gases import load_gases
from pwgui.core.thermo.phases import (
    AxisSpec,
    Candidate,
    PhaseDiagramSpec,
    PhaseSpec,
    ReservoirSpec,
    System,
    ThermoError,
)
from pwgui.gui.plots import Curve, CurvesPlot, RegionMapPlot
from pwgui.gui.theme import series_color

NO_AXIS = "(none: lines)"
NORMS = {"area": "Area (surface free energy)", "cell": "Per cell"}


def axis_title(variable: str) -> str:
    kind, _, species = variable.partition(".")
    return {"T": "T (K)", "p": f"log10 p({species}) (bar)", "dmu": f"Δμ({species}) (eV)"}[kind]


class PhaseDiagramDocument(QWidget):
    """The setup form (phases, reservoirs, axes) above the diagram it computes."""

    save_requested = Signal(object)  # PhaseDiagramSpec
    computed = Signal()
    references_requested = Signal(object)  # PhaseDiagramSpec

    def __init__(
        self,
        candidates: Sequence[Candidate],
        build: Callable[[PhaseDiagramSpec], System],
        spec: PhaseDiagramSpec | None = None,
        parent: QWidget | None = None,
        saved: Sequence[DiagramRecord] = (),
        diagram_id: str | None = None,
        refresh: Callable[[], Sequence[Candidate]] | None = None,
    ) -> None:
        super().__init__(parent)
        self._refresh = refresh
        self.reference_pool = list(candidates)
        #: species → calculation queued as its reference, not finished yet
        self.pending_references: dict[str, str] = {}
        self.diagram_id = diagram_id
        self.saved = list(saved)
        self.candidates = list(candidates)
        self._build = build
        self.diagram: Diagram | None = None
        self._issues: list[Issue] = []
        self.title = QLabel("Phase diagram", self)
        self.title.setProperty("role", "heading")
        self.name = QLineEdit("Phase diagram", self)
        self.name.setAccessibleName("Name")

        self.phases = QTableWidget(len(self.candidates), 6, self)
        self.phases.setHorizontalHeaderLabels(
            ["Phase", "Formula", "E (eV)", "Surfaces", "Correction (eV)", "Bound"]
        )
        self.phases.verticalHeader().setVisible(False)
        self.phases.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.phases.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.phases.horizontalHeader().setStretchLastSection(True)
        self._surfaces: list[QSpinBox] = []
        self._corrections: list[QDoubleSpinBox] = []
        for row, c in enumerate(self.candidates):
            use = QTableWidgetItem(c.label)
            use.setFlags(use.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            use.setCheckState(Qt.CheckState.Unchecked)
            self.phases.setItem(row, 0, use)
            self.phases.setItem(row, 1, QTableWidgetItem(c.formula))
            energy = QTableWidgetItem(f"{c.energy_ev:.6f}")
            energy.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.phases.setItem(row, 2, energy)
            surfaces = QSpinBox(self.phases)
            surfaces.setRange(0, 2)
            surfaces.setToolTip(
                "Surfaces of a slab: 2 symmetric, 1 with a dipole correction, 0 not a slab"
            )
            surfaces.setAccessibleName(f"Surfaces of {c.label}")
            self.phases.setCellWidget(row, 3, surfaces)
            surfaces.valueChanged.connect(lambda _=0: self._surfaces_changed())
            self._surfaces.append(surfaces)
            corr = QDoubleSpinBox(self.phases)
            corr.setRange(-1000.0, 1000.0)
            corr.setDecimals(4)
            corr.setSingleStep(0.01)
            corr.setToolTip("Added to the cell's energy (e.g. a zero-point energy)")
            corr.setAccessibleName(f"Correction of {c.label}")
            self.phases.setCellWidget(row, 4, corr)
            self._corrections.append(corr)
            bound = QTableWidgetItem("")
            bound.setFlags(bound.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            bound.setCheckState(Qt.CheckState.Unchecked)
            bound.setToolTip("A bulk phase whose formation bounds the stability window")
            self.phases.setItem(row, 5, bound)
        self.phases.itemChanged.connect(self._on_phases_changed)

        self.reservoirs = QTableWidget(0, 5, self)
        self.reservoirs.setHorizontalHeaderLabels(
            ["Species", "Reservoir", "Reference run", "Shift (eV)", "Fixed at"]
        )
        self.reservoirs.verticalHeader().setVisible(False)
        self.reservoirs.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.reservoirs.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        self.reservoirs.horizontalHeader().setStretchLastSection(True)

        self.temperature = QDoubleSpinBox(self)
        self.temperature.setRange(1.0, 6000.0)
        self.temperature.setValue(300.0)
        self.temperature.setSuffix(" K")
        self.temperature.setAccessibleName("Temperature")
        self.norm = QComboBox(self)
        for key, text in NORMS.items():
            self.norm.addItem(text, key)
        self.vibrations = QCheckBox("Add the harmonic free energy of the phonons", self)
        self.vibrations.setToolTip(
            "F_vib(T), zero-point energy included, of the phases, bulk references and bounds "
            "whose workflow computed phonons"
        )
        self.x_axis, self.y_axis = QComboBox(self), QComboBox(self)
        self.x_axis.setAccessibleName("Horizontal axis")
        self.y_axis.setAccessibleName("Vertical axis")
        self._ranges: dict[str, tuple[QDoubleSpinBox, QDoubleSpinBox, QSpinBox]] = {}
        for name in ("x", "y"):
            lo, hi, n = QDoubleSpinBox(self), QDoubleSpinBox(self), QSpinBox(self)
            for box in (lo, hi):
                box.setRange(-1e6, 1e6)
                box.setDecimals(4)
            n.setRange(2, 1000)
            n.setValue(60 if name == "x" else 40)
            lo.setAccessibleName(f"{name} start")
            hi.setAccessibleName(f"{name} stop")
            n.setAccessibleName(f"{name} points")
            self._ranges[name] = (lo, hi, n)
        self.x_axis.currentIndexChanged.connect(lambda _=0: self._axis_changed("x"))
        self.y_axis.currentIndexChanged.connect(lambda _=0: self._axis_changed("y"))

        self.compute_button = QPushButton("Compute", self)
        self.compute_button.setDefault(False)
        self.compute_button.setAutoDefault(False)
        self.compute_button.clicked.connect(self.compute)
        self.save_button = QPushButton("Save to Project", self)
        self.save_button.setAutoDefault(False)
        self.save_button.clicked.connect(lambda: self.save_requested.emit(self.spec()))
        self.references_button = QPushButton("Run Missing References…", self)
        self.references_button.setAutoDefault(False)
        self.references_button.setToolTip(
            "Queue the gas molecule or element bulk runs that a reservoir lacks, with the "
            "settings of the first ticked phase"
        )
        self.references_button.clicked.connect(lambda: self.references_requested.emit(self.spec()))
        self.csv_button = QPushButton("Export CSV…", self)
        self.csv_button.setAutoDefault(False)
        self.csv_button.setEnabled(False)
        self.csv_button.clicked.connect(self._export_csv)

        self.issue_label = QLabel("", self)
        self.issue_label.setWordWrap(True)
        self.issue_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.plot = CurvesPlot("Grand potential", "", "", self, legend=True, legend_corner="bottom")
        self.map = RegionMapPlot("Stable phase", "", "", self)
        self.legend = QTableWidget(0, 2, self)
        self.legend.setHorizontalHeaderLabels(["Phase", "Share of diagram"])
        self.legend.verticalHeader().setVisible(False)
        self.legend.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.legend.horizontalHeader().setStretchLastSection(True)
        self.legend.setMaximumWidth(260)
        map_page = QWidget(self)
        map_row = QHBoxLayout(map_page)
        map_row.setContentsMargins(0, 0, 0, 0)
        map_row.addWidget(self.map, 1)
        map_row.addWidget(self.legend)
        self.stack = QStackedWidget(self)
        self.stack.addWidget(self.plot)
        self.stack.addWidget(map_page)
        self.table = QTableWidget(0, 4, self)
        self.table.setHorizontalHeaderLabels(["Boundary", "Value", "Other axis", "Ω"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setStretchLastSection(True)
        self._crossings: list[tuple[str, str, float, float]] = []

        form = QFormLayout()
        self.saved_combo = QComboBox(self)
        self.saved_combo.setAccessibleName("Saved diagrams")
        self.saved_combo.addItem("New diagram", None)
        for rec in self.saved:
            self.saved_combo.addItem(rec.name or rec.id[:8], rec.id)
        self.saved_combo.setVisible(bool(self.saved))
        self.saved_combo.currentIndexChanged.connect(self._load_saved)
        form.addRow("Saved", self.saved_combo)
        form.addRow("Name", self.name)
        form.addRow("Temperature (fixed)", self.temperature)
        form.addRow("Normalise Ω", self.norm)
        form.addRow("Vibrations", self.vibrations)
        axes = QHBoxLayout()
        for combo, key in ((self.x_axis, "x"), (self.y_axis, "y")):
            lo, hi, n = self._ranges[key]
            axes.addWidget(QLabel("X" if key == "x" else "Y", self))
            axes.addWidget(combo, 2)
            axes.addWidget(lo)
            axes.addWidget(QLabel("to", self))
            axes.addWidget(hi)
            axes.addWidget(n)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(self.references_button)
        buttons.addWidget(self.save_button)
        buttons.addWidget(self.csv_button)
        buttons.addWidget(self.compute_button)
        setup = QWidget(self)
        column = QVBoxLayout(setup)
        column.setContentsMargins(0, 0, 0, 0)
        column.addLayout(form)
        for text, widget in (
            ("Phases (finished runs)", self.phases),
            ("Reservoirs", self.reservoirs),
        ):
            caption = QLabel(text, self)
            caption.setProperty("role", "heading")
            column.addWidget(caption)
            widget.setMinimumHeight(110)
            column.addWidget(widget)
        column.addLayout(axes)
        column.addLayout(buttons)
        results = QWidget(self)
        rcol = QVBoxLayout(results)
        rcol.setContentsMargins(0, 0, 0, 0)
        rcol.addWidget(self.issue_label)
        rcol.addWidget(self.stack, 3)
        rcol.addWidget(self.table, 1)
        splitter = QSplitter(Qt.Orientation.Vertical, self)
        splitter.addWidget(setup)
        splitter.addWidget(results)
        splitter.setStretchFactor(1, 2)
        outer = QVBoxLayout(self)
        outer.addWidget(self.title)
        outer.addWidget(splitter, 1)

        self._rows: dict[str, dict[str, QWidget]] = {}
        self._refresh_reservoirs()
        if spec is not None:
            self.set_spec(spec)
        else:
            self._axes_from_reservoirs()

    # ------------------------------------------------------------------ the form
    def checked(self) -> list[int]:
        return [
            r
            for r in range(self.phases.rowCount())
            if (it := self.phases.item(r, 0)) is not None
            and it.checkState() == Qt.CheckState.Checked
        ]

    def set_phase(self, label_or_id: str, checked: bool = True, **kw: float) -> None:
        """Tick (or untick) a phase by label or calculation id (tests and ``set_spec``)."""
        for r, c in enumerate(self.candidates):
            if label_or_id in (c.id, c.label):
                it = self.phases.item(r, 0)
                assert it is not None
                it.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
                if "surfaces" in kw:
                    self._surfaces[r].setValue(int(kw["surfaces"]))
                if "correction" in kw:
                    self._corrections[r].setValue(kw["correction"])
                return
        raise KeyError(label_or_id)

    def set_bound(self, label_or_id: str, bound: bool = True) -> None:
        for r, c in enumerate(self.candidates):
            if label_or_id in (c.id, c.label):
                it = self.phases.item(r, 5)
                assert it is not None
                it.setCheckState(Qt.CheckState.Checked if bound else Qt.CheckState.Unchecked)

    def _on_phases_changed(self, item: QTableWidgetItem) -> None:
        if item.column() == 0:
            self._refresh_reservoirs()

    def _species(self) -> list[str]:
        """Species that need a reservoir: those of the ticked phases, and the other elements of
        the gases chosen for them (μ of O from H₂O needs one for H)."""
        out: set[str] = set()
        for r in self.checked():
            out |= set(self.candidates[r].composition)
        gases = load_gases()
        todo = sorted(out)
        while todo:
            species = todo.pop()
            kind = self._widgets(species)[0].currentData() if species in self._rows else None
            extra = set(gases[kind].elements) - out if kind in gases else set()
            out |= extra
            todo += sorted(extra)
        return sorted(out)

    def _slab_ids(self) -> set[str]:
        """Ticked phases that are slabs: their energy per atom is no bulk reference."""
        return {self.candidates[r].id for r in self.checked() if self._surfaces[r].value() > 0}

    def _references_for(self, species: str, kind: str, gas: str | None) -> list[Candidate]:
        slabs = self._slab_ids()
        pool = [c for c in self.reference_pool if c.id not in slabs]
        if kind == "gas" and gas is not None:
            want = dict(load_gases()[gas].elements)
            return [c for c in pool if dict(c.composition) == want]
        return [c for c in pool if set(c.composition) == {species}]

    def _surfaces_changed(self) -> None:
        for species in self._rows:
            ref = self._widgets(species)[1]
            keep = ref.currentData()
            self._kind_changed(species)
            if keep is not None and ref.findData(keep) >= 0:
                ref.setCurrentIndex(ref.findData(keep))

    def _refresh_reservoirs(self) -> None:
        species = self._species()
        keep = {s: self.reservoir_spec(s) for s in self._rows}
        self.reservoirs.setRowCount(len(species))
        self._rows = {}
        gases = load_gases()
        for row, sp in enumerate(species):
            self.reservoirs.setItem(row, 0, QTableWidgetItem(sp))
            kind = QComboBox(self.reservoirs)
            kind.setAccessibleName(f"Reservoir of {sp}")
            kind.addItem("Solid (element bulk)", "solid")
            kind.addItem("Free chemical potential", "free")
            for name, g in gases.items():
                if sp in g.elements:
                    kind.addItem(f"Gas {name}", name)
            ref = QComboBox(self.reservoirs)
            ref.setAccessibleName(f"Reference run for {sp}")
            shift = QDoubleSpinBox(self.reservoirs)
            shift.setRange(-100.0, 100.0)
            shift.setDecimals(4)
            shift.setSingleStep(0.01)
            shift.setToolTip(
                "Correction of the reference energy per molecule (e.g. the O₂ overbinding)"
            )
            shift.setAccessibleName(f"Shift of {sp}")
            fixed = QDoubleSpinBox(self.reservoirs)
            fixed.setRange(-1000.0, 1000.0)
            fixed.setDecimals(4)
            fixed.setAccessibleName(f"Fixed value of {sp}")
            for col, w in enumerate((kind, ref, shift, fixed), start=1):
                self.reservoirs.setCellWidget(row, col, w)
            self._rows[sp] = {"kind": kind, "ref": ref, "shift": shift, "fixed": fixed}
            kind.currentIndexChanged.connect(lambda _=0, s=sp: self._kind_chosen(s))
            ref.currentIndexChanged.connect(lambda _=0: self._axes_from_reservoirs())
            old = keep.get(sp)
            if old is not None:
                self._apply_reservoir(old)
            else:
                self._kind_changed(sp)
        self._axes_from_reservoirs()

    def _widgets(self, species: str) -> tuple[QComboBox, QComboBox, QDoubleSpinBox, QDoubleSpinBox]:
        w = self._rows[species]
        return (
            cast(QComboBox, w["kind"]),
            cast(QComboBox, w["ref"]),
            cast(QDoubleSpinBox, w["shift"]),
            cast(QDoubleSpinBox, w["fixed"]),
        )

    def _kind_chosen(self, species: str) -> None:
        self._kind_changed(species)
        if self._species() != list(self._rows):  # a gas brings in (or drops) another element
            self._refresh_reservoirs()

    def _kind_changed(self, species: str) -> None:
        kind, ref, _, fixed = self._widgets(species)
        data = kind.currentData()
        gas = None if data in ("solid", "free") else str(data)
        ref.blockSignals(True)
        ref.clear()
        for c in self._references_for(species, "gas" if gas else "solid", gas):
            ref.addItem(f"{c.label} ({c.formula}, {c.energy_ev:.4f} eV)", c.id)
        ref.blockSignals(False)
        fixed.setEnabled(data != "solid")
        fixed.setSuffix(" log10(p/bar)" if gas else " eV" if data == "free" else "")
        self._axes_from_reservoirs()

    def _apply_reservoir(self, r: ReservoirSpec) -> None:
        if r.species not in self._rows:
            return
        kind, ref, shift, fixed = self._widgets(r.species)
        wanted = r.gas if r.kind == "gas" else r.kind
        kind.blockSignals(True)
        kind.setCurrentIndex(max(kind.findData(wanted), 0))
        kind.blockSignals(False)
        self._kind_changed(r.species)
        if r.reference:  # a run that is gone leaves the choice empty, never another run
            ref.setCurrentIndex(ref.findData(r.reference))
        shift.setValue(r.shift_ev)
        fixed.setValue(r.fixed or 0.0)

    def reservoir_spec(self, species: str) -> ReservoirSpec:
        kind, ref, shift, fixed = self._widgets(species)
        data = kind.currentData()
        gas = None if data in ("solid", "free") else str(data)
        reference = ref.currentData() or self.pending_references.get(species)
        return ReservoirSpec(
            species,
            "gas" if gas else str(data),  # type: ignore[arg-type]
            None if reference is None else str(reference),
            gas,
            shift.value(),
            fixed.value() if data != "solid" else None,
        )

    def set_reservoir(
        self, species: str, kind: str, reference: str | None = None, shift_ev: float = 0.0,
        fixed: float | None = None,
    ) -> None:  # fmt: skip
        """Set a species' reservoir (``kind``: a gas name, "solid" or "free"; reference by id
        or label)."""
        k, ref, shift, f = self._widgets(species)
        index = k.findData(kind)
        if index < 0:
            raise KeyError(kind)
        k.setCurrentIndex(index)
        if reference is not None:
            for c in self.candidates:
                if reference in (c.id, c.label):
                    ref.setCurrentIndex(max(ref.findData(c.id), 0))
        shift.setValue(shift_ev)
        if fixed is not None:
            f.setValue(fixed)
        self._axes_from_reservoirs()

    def _variables(self) -> list[str]:
        out = ["T"]
        for sp in self._rows:
            data = self._widgets(sp)[0].currentData()
            if data == "free":
                out.append(f"dmu.{sp}")
            elif data != "solid":
                out.append(f"p.{sp}")
        return out

    def _axes_from_reservoirs(self) -> None:
        if not hasattr(self, "y_axis"):
            return
        variables = self._variables()
        for combo, with_none in ((self.x_axis, False), (self.y_axis, True)):
            current = combo.currentData()
            combo.blockSignals(True)
            combo.clear()
            if with_none:
                combo.addItem(NO_AXIS, None)
            for v in variables:
                combo.addItem(axis_title(v), v)
            index = combo.findData(current) if current is not None else -1
            combo.setCurrentIndex(max(index, 0))
            combo.blockSignals(False)
        if self.x_axis.currentData() is None and variables:
            self.x_axis.setCurrentIndex(0)
        self._axis_changed("x")
        self._axis_changed("y")

    def _axis_changed(self, which: str) -> None:
        combo = self.x_axis if which == "x" else self.y_axis
        lo, hi, n = self._ranges[which]
        variable = combo.currentData()
        for w in (lo, hi, n):
            w.setEnabled(variable is not None)
        self.temperature.setEnabled(
            not any(c.currentData() == "T" for c in (self.x_axis, self.y_axis))
        )
        if variable is None:
            return
        defaults = {"T": (300.0, 1000.0), "p": (-12.0, 2.0), "dmu": (-3.0, 0.5)}
        d_lo, d_hi = defaults[str(variable).partition(".")[0]]
        if (lo.value(), hi.value()) in ((0.0, 0.0), *defaults.values()):
            lo.setValue(d_lo)
            hi.setValue(d_hi)

    def set_axis(
        self,
        which: str,
        variable: str | None,
        start: float = 0.0,
        stop: float = 1.0,
        points: int = 40,
    ) -> None:
        combo = self.x_axis if which == "x" else self.y_axis
        index = combo.findData(variable)
        if index < 0:
            raise KeyError(variable)
        combo.setCurrentIndex(index)
        lo, hi, n = self._ranges[which]
        lo.setValue(start)
        hi.setValue(stop)
        n.setValue(points)

    def spec(self) -> PhaseDiagramSpec:
        rows = self.checked()
        phases = tuple(
            PhaseSpec(
                self.candidates[r].id,
                self.candidates[r].label,
                self._surfaces[r].value(),
                self._corrections[r].value(),
            )
            for r in rows
            if (it := self.phases.item(r, 5)) is None or it.checkState() != Qt.CheckState.Checked
        )
        limits = tuple(
            self.candidates[r].id
            for r in rows
            if (it := self.phases.item(r, 5)) is not None
            and it.checkState() == Qt.CheckState.Checked
        )
        axes = []
        for which, combo in (("x", self.x_axis), ("y", self.y_axis)):
            variable = combo.currentData()
            if variable is not None:
                lo, hi, n = self._ranges[which]
                axes.append(AxisSpec(str(variable), lo.value(), hi.value(), n.value()))
        return PhaseDiagramSpec(
            self.name.text() or "Phase diagram",
            phases,
            tuple(self.reservoir_spec(sp) for sp in self._rows),
            tuple(axes),
            temperature=self.temperature.value(),
            norm=str(self.norm.currentData()),
            limits=limits,
            vibrations=self.vibrations.isChecked(),
        )

    def set_spec(self, spec: PhaseDiagramSpec) -> None:
        """Make the form show a saved spec; runs that no longer exist are skipped (a reservoir
        without its reference is reported by ``compute``)."""
        self.name.setText(spec.name)
        ids = {c.id: c for c in self.candidates}
        for cid in ids:
            self.set_phase(cid, False, surfaces=0, correction=0.0)
            self.set_bound(cid, False)
        for p in spec.phases:
            if p.id in ids:
                self.set_phase(p.id, True, surfaces=p.surfaces, correction=p.correction_ev)
        for lid in spec.limits:
            if lid in ids:
                self.set_phase(lid, True)
                self.set_bound(lid)
        for r in spec.reservoirs:
            self._apply_reservoir(r)
        if self._species() != list(self._rows):
            self._refresh_reservoirs()
            for r in spec.reservoirs:
                self._apply_reservoir(r)
        self._axes_from_reservoirs()
        self.temperature.setValue(spec.temperature)
        self.vibrations.setChecked(spec.vibrations)
        self.norm.setCurrentIndex(max(self.norm.findData(spec.norm), 0))
        for which, axis in zip(("x", "y"), spec.axes, strict=False):
            if self.x_axis.findData(axis.variable) >= 0:
                self.set_axis(which, axis.variable, axis.start, axis.stop, axis.points)
        if len(spec.axes) < 2:
            self.y_axis.setCurrentIndex(0)

    def _load_saved(self) -> None:
        wanted = self.saved_combo.currentData()
        if wanted is None:  # "New diagram": the form stays, saving makes another diagram
            self.diagram_id = None
        for rec in self.saved:
            if rec.id == wanted:
                self.diagram_id = rec.id
                self.set_spec(PhaseDiagramSpec.from_dict(rec.spec))

    # ------------------------------------------------------------------ the diagram
    def issues(self) -> list[Issue]:
        return list(self._issues)

    def crossings(self) -> list[tuple[str, str, float, float]]:
        """(phase below, phase above, axis value, Ω) of the one-axis diagram."""
        return list(self._crossings)

    def refresh_references(self) -> None:
        """Re-read the project's finished runs for the reference lists: a queued reference
        that has finished becomes selectable (and stops being pending)."""
        if self._refresh is None:
            return
        self.reference_pool = list(self._refresh())
        for species in self._rows:
            ref = self._widgets(species)[1]
            keep = ref.currentData() or self.pending_references.get(species)
            self._kind_changed(species)
            if keep is not None and ref.findData(keep) >= 0:
                ref.setCurrentIndex(ref.findData(keep))
                self.pending_references.pop(species, None)

    def compute(self) -> None:
        if self.pending_references:
            self.refresh_references()
        self.diagram = None
        self._crossings = []
        self.csv_button.setEnabled(False)
        spec = self.spec()
        try:
            system = self._build(spec)
            issues = check(system)
        except ThermoError as exc:
            issues = [Issue("error", exc.code, str(exc))]
            system = None
        self._issues = issues
        self.issue_label.setText("\n".join(str(i) for i in issues))
        self.issue_label.setProperty(
            "role", "issue-error" if any(i.level == "error" for i in issues) else "issue-warning"
        )
        self.issue_label.style().unpolish(self.issue_label)
        self.issue_label.style().polish(self.issue_label)
        self.table.setRowCount(0)
        if system is None or any(i.level == "error" for i in issues):
            return
        try:
            self.diagram = evaluate(system)
        except ThermoError as exc:
            self._issues.append(Issue("error", exc.code, str(exc)))
            self.issue_label.setText("\n".join(str(i) for i in self._issues))
            return
        self._show(self.diagram)
        self.csv_button.setEnabled(True)
        self.computed.emit()

    def _unit(self, spec: PhaseDiagramSpec) -> str:
        return "eV/Å²" if spec.norm == "area" else "eV"

    def _show(self, d: Diagram) -> None:
        spec = d.system.spec
        unit = self._unit(spec)
        labels = [p.label for p in d.system.phases]
        names = {p.id: p.label for p in d.system.phases}
        if len(d.axes) == 1:
            self.stack.setCurrentIndex(0)
            self.plot.set_title(f"Grand potential per {'area' if spec.norm == 'area' else 'cell'}")
            self.plot.getPlotItem().setLabel("bottom", axis_title(d.axes[0]))
            self.plot.getPlotItem().setLabel("left", f"Ω ({unit})")
            x = d.grids[0]
            self.plot.set_curves(
                [Curve(lab, x, d.omega[k], color=k) for k, lab in enumerate(labels)]
            )
            self._crossings = [
                (names[c.below], names[c.above], c.value, c.omega) for c in d.crossings
            ]
            self.plot.set_points(
                "crossings",
                [(c.value, c.omega) for c in d.crossings],
                [f"{c.value:.3g}" for c in d.crossings],
            )
            self.table.setHorizontalHeaderLabels(
                ["Crossing", axis_title(d.axes[0]), "", f"Ω ({unit})"]
            )
            self.table.setRowCount(len(d.crossings))
            for row, (a, b, v, om) in enumerate(self._crossings):
                for col, text in enumerate((f"{a} → {b}", f"{v:.5g}", "", f"{om:.5f}")):
                    self.table.setItem(row, col, QTableWidgetItem(text))
        else:
            self.stack.setCurrentIndex(1)
            self.map.set_title("Stable phase")
            self.map.getPlotItem().setLabel("bottom", axis_title(d.axes[0]))
            self.map.getPlotItem().setLabel("left", axis_title(d.axes[1]))
            outside = None if not d.system.limits else ~d.window
            self.map.set_map(list(d.grids[0]), list(d.grids[1]), d.stable, labels, outside)
            points = [(float(p[0]), float(p[1])) for b in d.boundaries for p in b.points]
            self.map.set_boundaries(points)
            regions = self.map.regions()
            total = d.stable.size
            self.legend.setRowCount(len(labels) + (1 if self.map.outside_cells() else 0))
            for k, lab in enumerate(labels):
                item = QTableWidgetItem(f"■ {lab}")
                item.setForeground(_color(k))
                self.legend.setItem(k, 0, item)
                self.legend.setItem(k, 1, QTableWidgetItem(f"{100.0 * regions[lab] / total:.1f} %"))
            if self.map.outside_cells():
                row = len(labels)
                self.legend.setItem(row, 0, QTableWidgetItem("Outside the window"))
                self.legend.setItem(
                    row, 1, QTableWidgetItem(f"{100.0 * self.map.outside_cells() / total:.1f} %")
                )
            self.table.setHorizontalHeaderLabels(
                ["Boundary", axis_title(d.axes[0]), axis_title(d.axes[1]), "points"]
            )
            self.table.setRowCount(len(d.boundaries))
            for row, bd in enumerate(d.boundaries):
                mid = bd.points[len(bd.points) // 2]
                cells = (
                    f"{names[bd.phase_a]} | {names[bd.phase_b]}",
                    f"{mid[0]:.4g}",
                    f"{mid[1]:.4g}",
                    str(len(bd.points)),
                )
                for col, text in enumerate(cells):
                    self.table.setItem(row, col, QTableWidgetItem(text))
        if spec.norm == "area":
            self.table.setToolTip(f"1 eV/Å² = {EV_ANG2_TO_JM2:.3f} J/m²")

    def _export_csv(self) -> None:
        if self.diagram is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Phase Diagram", "phase_diagram.csv", "CSV (*.csv)"
        )
        if path:
            write_csv(self.diagram, Path(path))


def _color(index: int):  # type: ignore[no-untyped-def]
    from PySide6.QtGui import QColor

    return QColor(series_color(index))


__all__ = ["NO_AXIS", "PhaseDiagramDocument", "axis_title"]
