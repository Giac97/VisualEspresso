# SPDX-License-Identifier: GPL-3.0-or-later
"""The drawing of a custom flow (M7 WP5): calculations from left to right, each with its
properties under it.

The canvas shows a flow and says what the user wants (``selected``, ``moved``, ``remove``); the
editor (``gui/documents/flow.py``) carries it out. Positions follow from the flow, so there is
nothing to arrange. Tests read ``rects()`` and drive it with mouse and key events.
"""

from __future__ import annotations

from collections.abc import Mapping

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QContextMenuEvent,
    QFont,
    QFontMetricsF,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import (
    QApplication,
    QGraphicsItem,
    QGraphicsPathItem,
    QGraphicsScene,
    QGraphicsView,
    QStyleOptionGraphicsItem,
    QWidget,
)

from pwgui.core.workflow.flow import Flow, FlowStep
from pwgui.core.workflow.flow_edit import below, value_text
from pwgui.gui.theme import text_color, tokens

WIDTH = 210.0
INDENT = 22.0  # of properties under their calculation
GAP_X = 64.0
GAP_Y = 10.0
BRANCH_GAP = 26.0
PAD = 10.0
MAX_LINES = 3  # settings shown on a card

KIND_TEXT: Mapping[str, str] = {
    "scf": "Single point (SCF)",
    "relax": "Relax atoms",
    "vc-relax": "Relax atoms and cell",
    "md": "Molecular dynamics",
    "vc-md": "Molecular dynamics, variable cell",
    "bands": "Band structure",
    "dos": "Density of states",
    "pdos": "Projected DOS",
    "charge_density": "Charge density",
    "spin_density": "Spin density",
    "elf": "ELF",
    "work_function": "Work function",
    "hubbard_u": "Hubbard U",
    "wannier": "Wannier functions",
    "optics": "Optical spectra",
    "tddfpt": "Molecular absorption",
    "eels": "Electron energy loss",
    "bader": "Bader charges",
    "transport": "Transport",
    "fermi_surface": "Fermi surface",
    "phonons": "Phonons",
    "vibrations": "Molecular vibrations",
    "gw": "Quasiparticles (GW)",
    "bse": "Excitons (BSE)",
    "mobility": "Carrier mobility",
    "superconductivity": "Superconductivity",
    "solvation": "Implicit solvation",
}


def card_lines(step: FlowStep) -> list[str]:
    """What a step's card says under its name: its kind and its first settings."""
    settings = [f"{k} = {value_text(v)}" for k, v in step.settings.items()]
    if len(settings) > MAX_LINES:
        settings = [*settings[: MAX_LINES - 1], f"and {len(settings) - MAX_LINES + 1} more"]
    return [KIND_TEXT.get(step.kind, step.kind), *settings]


class _Card(QGraphicsItem):
    """A step. It only draws: the canvas handles the mouse."""

    def __init__(self, step: FlowStep, wrong: bool, font: QFont) -> None:
        super().__init__()
        self.step = step
        self.lines = card_lines(step)
        self.wrong = wrong
        self.selected = False
        self.target = False  # a step dragged here would follow this one
        self.font = QFont(font)
        self.bold = QFont(font)
        self.bold.setWeight(QFont.Weight.DemiBold)
        self.width = WIDTH if step.is_calculation else WIDTH - INDENT
        self.line = QFontMetricsF(self.bold).height() + 2
        rows = 1 + len(self.lines) + (1 if wrong else 0)
        self.height = 2 * PAD + rows * self.line
        self.setToolTip("\n".join([step.name, *self.lines]))

    def boundingRect(self) -> QRectF:
        return QRectF(-2, -2, self.width + 4, self.height + 4)

    def rect(self) -> QRectF:
        return QRectF(self.pos().x(), self.pos().y(), self.width, self.height)

    def paint(
        self,
        painter: QPainter,
        option: QStyleOptionGraphicsItem,
        widget: QWidget | None = None,
    ) -> None:
        t = tokens()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        strong = self.selected or self.target
        edge = QColor(t.accent if strong else t.error if self.wrong else t.border)
        style = Qt.PenStyle.DashLine if self.target else Qt.PenStyle.SolidLine
        painter.setPen(QPen(edge, 2.0 if strong else 1.2, style))
        painter.setBrush(QColor(t.base if self.step.is_calculation else t.alt_base))
        painter.drawRoundedRect(QRectF(0, 0, self.width, self.height), 5, 5)
        room = self.width - 2 * PAD
        y = PAD

        def write(text: str, font: QFont, color: str) -> None:
            nonlocal y
            painter.setFont(font)
            painter.setPen(QColor(color))
            shown = QFontMetricsF(font).elidedText(text, Qt.TextElideMode.ElideRight, room)
            painter.drawText(
                QRectF(PAD, y, room, self.line),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                shown,
            )
            y += self.line

        write(self.step.name, self.bold, text_color())
        for text in self.lines:
            write(text, self.font, t.text_muted)
        if self.wrong:
            write("Error: see below", self.font, t.error)


class FlowCanvas(QGraphicsView):
    """Draws a flow; clicking, dragging and keys become signals."""

    selected = Signal(object)  # a step's name, or None: the flow itself
    moved = Signal(str, str)  # a step was dropped on another
    remove = Signal(str)
    menu_requested = Signal(object, object)  # the step (or None), global position

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAccessibleName("Workflow")
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setScene(QGraphicsScene(self))
        self.flow: Flow | None = None
        self.current: str | None = None
        self._cards: dict[str, _Card] = {}
        self._wrong: frozenset[str] = frozenset()
        self._press: QPointF | None = None
        self._dragged: str | None = None
        self._home = QPointF()

    # ------------------------------------------------------------------ drawing
    def show_flow(self, flow: Flow, wrong: frozenset[str], current: str | None) -> None:
        """Draw ``flow``; ``wrong`` steps are marked."""
        self.flow, self._wrong, self.current = flow, wrong, current
        self._press = self._dragged = None
        scene = self.scene()
        scene.clear()
        self._cards = {}
        if flow.steps and flow.steps[0].after is None:
            self._place(flow, flow.steps[0], 0.0, 0.0)
        for step in flow.steps:
            if step.after in self._cards and step.name in self._cards:
                self._connect(self._cards[step.after], self._cards[step.name])
        for name, card in self._cards.items():
            card.selected = name == current
        scene.setSceneRect(scene.itemsBoundingRect().adjusted(-24, -24, 24, 24))
        self.setAccessibleDescription(
            "; ".join(f"{s.name} after {s.after}" if s.after else s.name for s in flow.steps)
        )
        if current in self._cards:
            self.ensureVisible(self._cards[current])

    def _place(self, flow: Flow, step: FlowStep, x: float, y: float) -> float:
        """Put a calculation and all below it from (x, y); returns where the next branch goes."""
        card = self._card(step, x, y)
        bottom = y + card.height
        for child in flow.after(step.name):
            if not child.is_calculation:
                bottom += GAP_Y
                bottom += self._card(child, x + INDENT, bottom).height
        branch = y
        for child in flow.after(step.name):
            if child.is_calculation:
                branch = self._place(flow, child, x + WIDTH + GAP_X, branch) + BRANCH_GAP
        return max(bottom, branch - BRANCH_GAP)

    def _card(self, step: FlowStep, x: float, y: float) -> _Card:
        card = _Card(step, step.name in self._wrong, self.font())
        card.setPos(x, y)
        card.setZValue(1)
        self.scene().addItem(card)
        self._cards[step.name] = card
        return card

    def _connect(self, above: _Card, card: _Card) -> None:
        a, b = above.rect(), card.rect()
        path = QPainterPath()
        if card.step.is_calculation:
            start = QPointF(a.right(), a.top() + PAD + above.line / 2)
            end = QPointF(b.left(), b.top() + PAD + card.line / 2)
            middle = (start.x() + end.x()) / 2
            path.moveTo(start)
            path.lineTo(middle, start.y())
            path.lineTo(middle, end.y())
            path.lineTo(end)
            path.moveTo(end.x() - 6, end.y() - 4)
            path.lineTo(end)
            path.lineTo(end.x() - 6, end.y() + 4)
        else:
            x, y = a.left() + INDENT / 2, b.top() + PAD + card.line / 2
            path.moveTo(x, a.bottom())
            path.lineTo(x, y)
            path.lineTo(b.left(), y)
        line = QGraphicsPathItem(path)
        line.setPen(QPen(QColor(tokens().text_muted), 1.2))
        self.scene().addItem(line)

    def restyle(self) -> None:
        if self.flow is not None:
            self.show_flow(self.flow, self._wrong, self.current)

    def rects(self) -> dict[str, QRectF]:
        """Where each step is drawn (scene coordinates)."""
        return {name: card.rect() for name, card in self._cards.items()}

    # ------------------------------------------------------------------ mouse
    def step_at(self, point: QPointF, leave_out: frozenset[str] = frozenset()) -> str | None:
        for name, card in self._cards.items():
            if name not in leave_out and card.rect().contains(point):
                return name
        return None

    def _select(self, name: str | None) -> None:
        self.current = name
        for other, card in self._cards.items():
            card.selected = other == name
            card.update()
        if name is not None:
            self.ensureVisible(self._cards[name])
        self.selected.emit(name)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        point = self.mapToScene(event.position().toPoint())
        name = self.step_at(point)
        self._select(name)
        if name is not None:
            self._press, self._home = point, self._cards[name].pos()

    def _target(self, point: QPointF) -> str | None:
        """The step that the dragged one would follow if dropped at ``point``."""
        if self._dragged is None or self.flow is None:
            return None
        name = self.step_at(point, frozenset(below(self.flow, self._dragged)))
        if name is None:
            return None
        step = self.flow.step(name)
        name = step.name if step.is_calculation else step.after
        return None if name == self.flow.step(self._dragged).after else name

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._press is None or self.current is None or self.flow is None:
            return
        point = self.mapToScene(event.position().toPoint())
        away = point - self._press
        if self._dragged is None:
            if away.manhattanLength() < QApplication.startDragDistance():
                return
            if self.flow.step(self.current).after is None:
                return  # the first step stays where it is
            self._dragged = self.current
            self._cards[self._dragged].setZValue(2)
            self._cards[self._dragged].setOpacity(0.75)
        self._cards[self._dragged].setPos(self._home + away)
        target = self._target(point)
        for name, card in self._cards.items():
            card.target = name == target
            card.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        dragged, self._press = self._dragged, None
        if dragged is None:
            return
        target = self._target(self.mapToScene(event.position().toPoint()))
        self._dragged = None
        if target is None:
            self.restyle()  # back where it was
        else:
            self.moved.emit(dragged, target)

    def contextMenuEvent(self, event: QContextMenuEvent) -> None:
        name = self.step_at(self.mapToScene(event.pos()))
        self._select(name)
        self.menu_requested.emit(name, event.globalPos())

    # ------------------------------------------------------------------ keys
    def keyPressEvent(self, event: QKeyEvent) -> None:
        """Arrows go along the tree, Delete removes the step, Escape selects the flow."""
        flow, key = self.flow, event.key()
        if flow is None or not flow.steps:
            super().keyPressEvent(event)
            return
        if key == Qt.Key.Key_Escape:
            if self._dragged is not None:
                self.restyle()
            else:
                self._select(None)
        elif key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace) and self.current is not None:
            self.remove.emit(self.current)
        elif key in (Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Down):
            self._select(self._neighbour(flow, Qt.Key(key)))
        else:
            super().keyPressEvent(event)

    def _neighbour(self, flow: Flow, key: Qt.Key) -> str:
        if self.current is None:
            return flow.steps[0].name
        step = flow.step(self.current)
        if key == Qt.Key.Key_Left:
            return step.after or step.name
        if key == Qt.Key.Key_Right:
            source = step.name if step.is_calculation else step.after
            after = [s.name for s in flow.after(source) if s.is_calculation]
            return after[0] if after else step.name
        names = [s.name for _, s in flow.lines()]
        i = names.index(step.name) + (1 if key == Qt.Key.Key_Down else -1)
        return names[max(0, min(i, len(names) - 1))]


__all__ = ["KIND_TEXT", "FlowCanvas", "card_lines"]
