# SPDX-License-Identifier: GPL-3.0-or-later
"""Project explorer dock.

Without a project the tree lists the open documents (session mode). With a project it shows the
project as a tree: each structure with its calculations, workflows and derived structures, each
workflow with its steps, and each calculation with the final structure it produced (a
relaxation's result, also when the relaxation is a workflow step). Calculations and workflows
carry a status icon *and* the status as text, so meaning never depends on color. The main window
rebuilds the tree with :meth:`ProjectExplorer.show_project` after every change, and carries out
the actions the context menus emit as signals.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import cache

from PySide6.QtCore import QModelIndex, QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QIcon,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QStandardItem,
    QStandardItemModel,
)
from PySide6.QtWidgets import QAbstractItemView, QMenu, QTreeView, QVBoxLayout, QWidget

from pwgui.core.project.store import (
    ACTIVE,
    CalculationRecord,
    StructureRecord,
    WorkflowRecord,
)
from pwgui.gui import theme

DOC_ID_ROLE = Qt.ItemDataRole.UserRole + 1
STRUCTURE_ID_ROLE = Qt.ItemDataRole.UserRole + 2
CALC_ID_ROLE = Qt.ItemDataRole.UserRole + 3
STATUS_ROLE = Qt.ItemDataRole.UserRole + 4
WORKFLOW_ID_ROLE = Qt.ItemDataRole.UserRole + 5  # workflows and their steps

STATUS_TEXT = {
    "draft": "not run",
    "queued": "queued",
    "running": "running",
    "finished": "done",
    "failed": "failed",
    "cancelled": "cancelled",
    "skipped": "skipped",  # a workflow step whose parent did not finish
}


def calculation_text(calc: CalculationRecord) -> str:
    text = f"{calc.label}  ·  {STATUS_TEXT.get(calc.status, calc.status)}"
    if calc.energy_ev is not None:
        text += f"  ·  E = {calc.energy_ev:.4f} eV"
    return text


def step_text(calc: CalculationRecord) -> str:
    """A workflow step under its workflow: the step's name says what it is."""
    text = f"{calc.step or calc.label}  ·  {STATUS_TEXT.get(calc.status, calc.status)}"
    if calc.energy_ev is not None:
        text += f"  ·  E = {calc.energy_ev:.4f} eV"
    return text


def workflow_text(wf: WorkflowRecord) -> str:
    n = len(wf.step_names)
    status = STATUS_TEXT.get(wf.status, wf.status)
    return f"{wf.label}  ·  workflow, {n} step{'s' if n != 1 else ''}  ·  {status}"


@cache
def _status_icon(status: str, dark: bool) -> QIcon:
    """A distinct shape per status (the text says it too): ✓ done, ✗ failed, ▶ running,
    ◉ queued, ○ not run, ■ cancelled, ⊘ skipped."""
    t = theme.DARK if dark else theme.LIGHT
    color = {
        "finished": t.success,
        "failed": t.error,
        "running": t.accent,
        "cancelled": t.warning,
    }.get(status, t.text_muted)
    size = 16
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen = QPen(QColor(color), 2.0)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    box = QRectF(3, 3, 10, 10)
    if status == "finished":
        path = QPainterPath(QPointF(3, 8.5))
        path.lineTo(6.5, 12)
        path.lineTo(13, 4.5)
        painter.drawPath(path)
    elif status == "failed":
        painter.drawLine(QPointF(4, 4), QPointF(12, 12))
        painter.drawLine(QPointF(12, 4), QPointF(4, 12))
    elif status == "running":
        path = QPainterPath(QPointF(4.5, 3))
        path.lineTo(13, 8)
        path.lineTo(4.5, 13)
        path.closeSubpath()
        painter.setBrush(QColor(color))
        painter.drawPath(path)
    elif status == "cancelled":
        painter.setBrush(QColor(color))
        painter.drawRect(QRectF(4, 4, 8, 8))
    elif status == "skipped":
        painter.drawEllipse(box)
        painter.drawLine(QPointF(4.5, 11.5), QPointF(11.5, 4.5))
    elif status == "queued":
        painter.drawEllipse(box)
        painter.setBrush(QColor(color))
        painter.drawEllipse(QRectF(6.5, 6.5, 3, 3))
    else:
        painter.drawEllipse(box)
    painter.end()
    return QIcon(pixmap)


def status_icon(status: str) -> QIcon:
    return _status_icon(status, theme.tokens().dark)


class ProjectExplorer(QWidget):
    #: Emitted with the document id when a structure node is activated (double-click / Enter).
    structure_activated = Signal(str)
    #: Emitted with the structure id when a project structure is activated.
    project_structure_activated = Signal(str)
    #: Emitted with the calculation id when a project calculation is activated.
    calculation_activated = Signal(str)
    #: Emitted with the calculation id for "Clone Settings…" (a new calculation like it).
    clone_requested = Signal(str)
    #: Emitted with the structure id for "New Calculation…".
    new_calculation_requested = Signal(str)
    #: Emitted with the calculation id for "Open Work Directory".
    open_workdir_requested = Signal(str)
    #: Emitted with the workflow id when a workflow is activated, and for its work directory.
    workflow_activated = Signal(str)
    workflow_workdir_requested = Signal(str)
    workflow_resume_requested = Signal(str)
    workflow_retry_requested = Signal(str)
    #: Emitted with ("structure" | "calculation" | "workflow", id) for Rename… and Delete…
    rename_requested = Signal(str, str)
    delete_requested = Signal(str, str)
    #: The current item changed: ("structure" | "calculation" | "workflow", id), or ("", "").
    selection_changed = Signal(str, str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.model = QStandardItemModel(self)
        self.model.setHorizontalHeaderLabels(["Session"])
        self.project_name: str | None = None
        self.structures = self._root("Structures")
        self.tree = QTreeView(self)
        self.tree.setModel(self.model)
        self.tree.setHeaderHidden(True)
        self.tree.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tree.setAccessibleName("Project explorer")
        self.tree.expandAll()
        self.tree.activated.connect(self._on_activated)
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._context_menu)
        self.tree.selectionModel().currentChanged.connect(self._on_current_changed)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.tree)

    def _root(self, title: str) -> QStandardItem:
        item = QStandardItem(title)
        item.setSelectable(False)
        font = item.font()
        font.setBold(True)
        item.setFont(font)
        self.model.appendRow(item)
        return item

    def add_structure(self, doc_id: str, label: str, tooltip: str = "") -> None:
        item = QStandardItem(label)
        item.setData(doc_id, DOC_ID_ROLE)
        item.setToolTip(tooltip)
        self.structures.appendRow(item)
        self.tree.expand(self.structures.index())

    def remove_structure(self, doc_id: str) -> None:
        for row in range(self.structures.rowCount()):
            if self.structures.child(row).data(DOC_ID_ROLE) == doc_id:
                self.structures.removeRow(row)
                return

    # ------------------------------------------------------------------ project mode
    def show_session(self) -> None:
        """Back to session mode (no project): an empty tree that open documents fill."""
        self.project_name = None
        self.model.setHorizontalHeaderLabels(["Session"])
        self.structures.removeRows(0, self.structures.rowCount())

    def show_project(
        self,
        name: str,
        structures: Sequence[StructureRecord],
        calculations: Sequence[CalculationRecord],
        workflows: Sequence[WorkflowRecord] = (),
    ) -> None:
        """Rebuild the tree: structures with their calculations, workflows and derived
        structures, workflows with their steps (in run order), and calculations with their
        final structures. The current item is kept when it still exists."""
        current = self.current()
        self.project_name = name
        self.model.setHorizontalHeaderLabels([name])
        self.structures.removeRows(0, self.structures.rowCount())
        s_items: dict[str, QStandardItem] = {}
        c_items: dict[str, QStandardItem] = {}
        for record in structures:
            item = QStandardItem(f"{record.label or record.formula}  ·  {record.formula}")
            item.setData(record.id, STRUCTURE_ID_ROLE)
            item.setToolTip(f"{record.nat} atoms, added {record.created_at}\nid {record.id[:12]}")
            s_items[record.id] = item
        w_items: dict[str, QStandardItem] = {}
        step_order: dict[str, int] = {}  # step calculation → its place in its workflow
        for wf in workflows:
            item = QStandardItem(status_icon(wf.status), workflow_text(wf))
            item.setData(wf.id, WORKFLOW_ID_ROLE)
            item.setData(wf.status, STATUS_ROLE)
            item.setToolTip(f"Steps: {', '.join(wf.step_names)}\n{wf.workdir}")
            w_items[wf.id] = item
        names = {wf.id: wf.step_names for wf in workflows}
        produced: dict[str, str] = {}  # final structure → the calculation that produced it
        for calc in calculations:
            in_workflow = calc.workflow_id in w_items
            text = step_text(calc) if in_workflow else calculation_text(calc)
            item = QStandardItem(status_icon(calc.status), text)
            item.setData(calc.id, CALC_ID_ROLE)
            item.setData(calc.structure_id, STRUCTURE_ID_ROLE)
            item.setData(calc.status, STATUS_ROLE)
            summary = (calc.results or {}).get("summary", "")
            item.setToolTip(f"{calc.program} · {summary or calc.status}\n{calc.workdir}")
            if in_workflow and calc.workflow_id is not None:
                item.setData(calc.workflow_id, WORKFLOW_ID_ROLE)
                steps = names[calc.workflow_id]
                step_order[calc.id] = steps.index(calc.step) if calc.step in steps else len(steps)
            c_items[calc.id] = item
            final = (calc.results or {}).get("final_structure_id")
            if isinstance(final, str) and final != calc.structure_id:
                produced.setdefault(final, calc.id)
        parents: dict[str, str] = {}  # "s:<id>" / "c:<id>" / "w:<id>" → parent key
        for wf in workflows:
            if wf.structure_id in s_items:
                parents[f"w:{wf.id}"] = f"s:{wf.structure_id}"
        for calc in calculations:
            if calc.workflow_id in w_items:
                parents[f"c:{calc.id}"] = f"w:{calc.workflow_id}"
            elif calc.structure_id in s_items:
                parents[f"c:{calc.id}"] = f"s:{calc.structure_id}"
        for record in structures:
            key = f"s:{record.id}"
            if record.id in produced:
                parents[key] = f"c:{produced[record.id]}"
            elif record.parent_id in s_items:
                parents[key] = f"s:{record.parent_id}"
            if self._cycle(key, parents):  # cannot happen with sane data: show it at the top
                parents.pop(key)
        created = {f"s:{r.id}": r.created_at for r in structures}
        created.update({f"c:{c.id}": c.created_at for c in calculations})
        created.update({f"w:{w.id}": w.created_at for w in workflows})
        items = {f"s:{k}": v for k, v in s_items.items()}
        items.update({f"c:{k}": v for k, v in c_items.items()})
        items.update({f"w:{k}": v for k, v in w_items.items()})
        order = {key: i for i, key in enumerate(items)}
        for calc_id, place in step_order.items():  # steps in run order, not by creation time
            created[f"c:{calc_id}"] = ""
            order[f"c:{calc_id}"] = place

        for key in sorted(items, key=lambda k: (created[k] or "", order[k])):
            parent = parents.get(key)
            (items[parent] if parent else self.structures).appendRow(items[key])
        self.tree.expandAll()
        if current[0]:
            self.select(*current)

    @staticmethod
    def _cycle(key: str, parents: dict[str, str]) -> bool:
        seen = {key}
        while (key := parents.get(key, "")) != "":
            if key in seen:
                return True
            seen.add(key)
        return False

    def _items(self, root: QStandardItem | None = None) -> list[QStandardItem]:
        root = root or self.structures
        out: list[QStandardItem] = []
        for row in range(root.rowCount()):
            child = root.child(row)
            out.append(child)
            out.extend(self._items(child))
        return out

    def item_texts(self, root: QStandardItem) -> list[str]:
        """Texts of all items under ``root``, depth first, indented by depth (for tests and
        accessibility)."""
        out: list[str] = []
        for row in range(root.rowCount()):
            child = root.child(row)
            out.append(child.text())
            out.extend("  " + t for t in self.item_texts(child))
        return out

    def calculation_texts(self) -> list[str]:
        """Texts of the calculations, wherever they are in the tree (depth first)."""
        return [i.text() for i in self._items() if i.data(CALC_ID_ROLE)]

    def find_item(self, kind: str, ident: str) -> QStandardItem | None:
        role = {"calculation": CALC_ID_ROLE, "workflow": WORKFLOW_ID_ROLE}.get(
            kind, STRUCTURE_ID_ROLE
        )
        for item in self._items():
            if item.data(role) == ident and (kind == "calculation" or not item.data(CALC_ID_ROLE)):
                return item
        return None

    def select(self, kind: str, ident: str) -> bool:
        item = self.find_item(kind, ident)
        if item is None:
            return False
        self.tree.setCurrentIndex(item.index())
        return True

    def current(self) -> tuple[str, str]:
        """("structure" | "calculation", id) of the current item, or ("", "")."""
        index = self.tree.currentIndex()
        if not index.isValid():
            return "", ""
        if index.data(CALC_ID_ROLE):
            return "calculation", str(index.data(CALC_ID_ROLE))
        if index.data(WORKFLOW_ID_ROLE):
            return "workflow", str(index.data(WORKFLOW_ID_ROLE))
        if index.data(STRUCTURE_ID_ROLE):
            return "structure", str(index.data(STRUCTURE_ID_ROLE))
        return "", ""

    # ------------------------------------------------------------------ context menus
    def calculation_menu(self, calc_id: str) -> QMenu:
        """The context menu of a calculation (built on demand; tests trigger its actions)."""
        item = self.find_item("calculation", calc_id)
        workflow_id = item.data(WORKFLOW_ID_ROLE) if item is not None else None
        if workflow_id:
            return self._step_menu(calc_id, str(workflow_id))
        active = item is not None and item.data(STATUS_ROLE) in ACTIVE
        menu = QMenu(self)
        menu.addAction("Open", lambda: self.calculation_activated.emit(calc_id))
        clone = menu.addAction("Clone Settings…", lambda: self.clone_requested.emit(calc_id))
        clone.setToolTip("Set up a new calculation of the same structure with these settings")
        menu.addAction("Open Work Directory", lambda: self.open_workdir_requested.emit(calc_id))
        menu.addSeparator()
        menu.addAction("Rename…", lambda: self.rename_requested.emit("calculation", calc_id))
        delete = menu.addAction(
            "Delete…", lambda: self.delete_requested.emit("calculation", calc_id)
        )
        if active:
            delete.setEnabled(False)
            delete.setToolTip("Its run is queued or running: cancel it in the Jobs panel first")
        menu.setToolTipsVisible(True)
        return menu

    def _step_menu(self, calc_id: str, workflow_id: str) -> QMenu:
        """A workflow step: it is renamed, cloned and deleted only with its workflow."""
        menu = QMenu(self)
        menu.addAction("Open", lambda: self.calculation_activated.emit(calc_id))
        menu.addAction("Open Work Directory", lambda: self.open_workdir_requested.emit(calc_id))
        menu.addSeparator()
        self._delete_workflow_action(menu, workflow_id, "Delete Workflow…")
        menu.setToolTipsVisible(True)
        return menu

    def workflow_menu(self, workflow_id: str) -> QMenu:
        """The context menu of a workflow (built on demand; tests trigger its actions)."""
        menu = QMenu(self)
        menu.addAction("Open", lambda: self.workflow_activated.emit(workflow_id))
        menu.addAction(
            "Open Work Directory", lambda: self.workflow_workdir_requested.emit(workflow_id)
        )
        item = self.find_item("workflow", workflow_id)
        if item is not None and item.data(STATUS_ROLE) in ("failed", "cancelled"):
            resume = menu.addAction(
                "Resume", lambda: self.workflow_resume_requested.emit(workflow_id)
            )
            resume.setToolTip("Run the steps that did not finish; ph.x continues where it stopped")
            retry = menu.addAction(
                "Retry with Changes…", lambda: self.workflow_retry_requested.emit(workflow_id)
            )
            retry.setToolTip("Change its settings; finished steps they leave alone are kept")
        menu.addSeparator()
        menu.addAction("Rename…", lambda: self.rename_requested.emit("workflow", workflow_id))
        self._delete_workflow_action(menu, workflow_id, "Delete…")
        menu.setToolTipsVisible(True)
        return menu

    def _delete_workflow_action(self, menu: QMenu, workflow_id: str, text: str) -> None:
        item = self.find_item("workflow", workflow_id)
        delete = menu.addAction(text, lambda: self.delete_requested.emit("workflow", workflow_id))
        delete.setToolTip("Deletes the workflow with all its steps")
        if item is not None and item.data(STATUS_ROLE) in ACTIVE:
            delete.setEnabled(False)
            delete.setToolTip("The workflow is queued or running: stop it in the Jobs panel first")

    def structure_menu(self, structure_id: str) -> QMenu:
        menu = QMenu(self)
        menu.addAction("Open", lambda: self.project_structure_activated.emit(structure_id))
        menu.addAction(
            "New Calculation…", lambda: self.new_calculation_requested.emit(structure_id)
        )
        menu.addSeparator()
        menu.addAction("Rename…", lambda: self.rename_requested.emit("structure", structure_id))
        menu.addAction("Delete…", lambda: self.delete_requested.emit("structure", structure_id))
        return menu

    def _context_menu(self, pos: QPoint) -> None:
        index = self.tree.indexAt(pos)
        calc_id = index.data(CALC_ID_ROLE)
        workflow_id = index.data(WORKFLOW_ID_ROLE)
        structure_id = index.data(STRUCTURE_ID_ROLE)
        if calc_id:
            menu = self.calculation_menu(str(calc_id))
        elif workflow_id:
            menu = self.workflow_menu(str(workflow_id))
        elif structure_id and self.project_name is not None:
            menu = self.structure_menu(str(structure_id))
        else:
            return
        menu.exec(self.tree.viewport().mapToGlobal(pos))

    def _on_activated(self, index: QModelIndex) -> None:
        doc_id = index.data(DOC_ID_ROLE)
        calc_id = index.data(CALC_ID_ROLE)
        structure_id = index.data(STRUCTURE_ID_ROLE)
        if doc_id:
            self.structure_activated.emit(str(doc_id))
        elif calc_id:
            self.calculation_activated.emit(str(calc_id))
        elif index.data(WORKFLOW_ID_ROLE):
            self.workflow_activated.emit(str(index.data(WORKFLOW_ID_ROLE)))
        elif structure_id:
            self.project_structure_activated.emit(str(structure_id))

    def _on_current_changed(self, current: QModelIndex, _previous: QModelIndex) -> None:
        if self.project_name is None:
            return
        self.selection_changed.emit(*self.current())
