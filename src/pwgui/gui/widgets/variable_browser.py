# SPDX-License-Identifier: GPL-3.0-or-later
"""Searchable browser over a QE input schema: namelists/cards → variables, with rendered help.

Used by Tools → Variable Reference and by the Expert section of the calculation dialog.
"""

from __future__ import annotations

import html

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QSplitter,
    QTextBrowser,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from pwgui.core.qe.schema.model import ProgramSchema, Variable

_VAR_ROLE = Qt.ItemDataRole.UserRole


def dimensions(var: Variable) -> str:
    """``(1:ntyp)`` / ``(1:2*lmax+1, 1:nspin or npol, 1:ntyp)`` for arrays, else ``""``."""
    if not var.end:
        return ""
    starts = var.start or ("1",) * len(var.end)
    return "(" + ", ".join(f"{s}:{e}" for s, e in zip(starts, var.end, strict=False)) + ")"


def variable_html(var: Variable) -> str:
    """Help page of one variable (Qt rich text subset)."""
    e = html.escape
    where = f"&amp;{var.namelist}" if var.namelist else f"card {e(var.card or '')}"
    parts = [f"<h3 style='margin-bottom:2px'>{e(var.name)}{e(dimensions(var))}</h3>"]
    facts = [f"<b>{where}</b>", e(var.type or "—")]
    if var.status:
        facts.append(f"<b>{e(var.status)}</b>")
    parts.append("<p>" + " · ".join(facts) + "</p>")
    rows: list[tuple[str, str]] = []
    if var.default_text:
        rows.append(("Default", f"<code>{e(var.default_text)}</code>"))
    if var.units:
        rows.append(("Units", e(var.units)))
    if var.condition:
        rows.append(("Used when", e(var.condition)))
    if var.group:
        rows.append(("Group", e(var.group)))
    if rows:
        parts.append(
            "<table cellspacing='0' cellpadding='2'>"
            + "".join(f"<tr><td><i>{k}</i>&nbsp;&nbsp;</td><td>{v}</td></tr>" for k, v in rows)
            + "</table>"
        )
    if var.info:
        parts.append(_pre(var.info))
    if var.options or var.options_info:
        parts.append("<h4>Allowed values</h4>")
        if var.options_info:
            parts.append(_pre(var.options_info))
        items = []
        for opt in var.options:
            names = ", ".join(f"<code>{e(v)}</code>" for v in opt.values)
            items.append(f"<li>{names}{(' — ' + _inline(opt.info)) if opt.info else ''}</li>")
        parts.append("<ul>" + "".join(items) + "</ul>")
    links = list(dict.fromkeys([*var.see, *var.refs]))
    if links:
        anchors = ", ".join(f"<a href='var:{e(n)}'>{e(n)}</a>" for n in links)
        parts.append(f"<p><i>See also:</i> {anchors}</p>")
    return "".join(parts)


def _pre(text: str) -> str:
    return f"<p style='white-space:pre-wrap'>{html.escape(text)}</p>"


def _inline(text: str) -> str:
    # A newline inside a pre-wrap list item would start a new bullet in Qt rich text.
    return "<br>".join(html.escape(line.strip()) for line in text.splitlines())


class VariableBrowser(QWidget):
    """Tree of variables (filterable by name, optionally by help text) and a help pane."""

    currentVariableChanged = Signal(object)  # Variable | None
    variableActivated = Signal(object)  # Variable (double click / Enter)

    def __init__(
        self, schema: ProgramSchema, parent: QWidget | None = None, include_cards: bool = True
    ) -> None:
        super().__init__(parent)
        self.schema = schema
        self.search = QLineEdit(self)
        self.search.setPlaceholderText(f"Search {schema.program} input variables…")
        self.search.setClearButtonEnabled(True)
        self.search.setAccessibleName("Search variables")
        self.in_help = QCheckBox("Search help text", self)

        self.tree = QTreeWidget(self)
        self.tree.setHeaderLabels(["Variable", "Type", "Default"])
        self.tree.setAccessibleName("Input variables")
        self.tree.setUniformRowHeights(True)
        header = self.tree.header()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setStretchLastSection(True)

        self.help = QTextBrowser(self)
        self.help.setOpenLinks(False)
        self.help.setAccessibleName("Variable help")
        self.help.anchorClicked.connect(self._follow_link)

        self._items: list[tuple[QTreeWidgetItem, Variable]] = []
        self._groups: list[QTreeWidgetItem] = []
        for nl in schema.namelists:
            self._add_group(f"&{nl.name}", nl.variables)
        if include_cards:
            for card in schema.cards:
                if card.items:
                    self._add_group(card.name if not card.nameless else "(line input)", card.items)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.addWidget(self.search, 1)
        top.addWidget(self.in_help)
        left = QWidget(self)
        column = QVBoxLayout(left)
        column.setContentsMargins(0, 0, 0, 0)
        column.addLayout(top)
        column.addWidget(self.tree, 1)
        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.addWidget(left)
        splitter.addWidget(self.help)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        splitter.setChildrenCollapsible(False)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(splitter)

        self.search.textChanged.connect(self.apply_filter)
        self.in_help.toggled.connect(self.apply_filter)
        self.tree.currentItemChanged.connect(self._on_current)
        self.tree.itemActivated.connect(self._on_activated)
        self.help.setHtml(
            f"<p>{html.escape(schema.package)} {html.escape(schema.program)}, "
            f"QE {html.escape(schema.qe_version)}: {len(self._items)} documented inputs. "
            "Select a variable to read its documentation.</p>"
        )

    def _add_group(self, title: str, variables: tuple[Variable, ...]) -> None:
        group = QTreeWidgetItem(self.tree, [title])
        group.setFlags(group.flags() & ~Qt.ItemFlag.ItemIsSelectable)
        font = group.font(0)
        font.setBold(True)
        group.setFont(0, font)
        self._groups.append(group)
        for var in variables:
            default = var.default_text or ""
            item = QTreeWidgetItem(
                group,
                [var.name + dimensions(var), var.type, default.splitlines()[0] if default else ""],
            )
            item.setData(0, _VAR_ROLE, var)
            item.setToolTip(0, (var.info.split("\n\n", 1)[0] if var.info else var.name)[:400])
            self._items.append((item, var))

    # ------------------------------------------------------------------ public API
    def current(self) -> Variable | None:
        item = self.tree.currentItem()
        var = item.data(0, _VAR_ROLE) if item is not None else None
        return var if isinstance(var, Variable) else None

    def select(self, name: str, namelist: str | None = None) -> bool:
        """Make ``name`` current (clearing a filter that hides it). False if unknown."""
        base = name.split("(", 1)[0].lower()
        for item, var in self._items:
            if var.name.lower() == base and (namelist is None or var.namelist == namelist.upper()):
                if item.isHidden():
                    self.search.clear()
                self.tree.setCurrentItem(item)
                self.tree.scrollToItem(item)
                return True
        return False

    def apply_filter(self) -> None:
        needle = self.search.text().strip().lower()
        in_help = self.in_help.isChecked()
        for item, var in self._items:
            hay = var.name.lower()
            if in_help:
                hay += "\n" + var.info.lower() + "\n" + var.options_info.lower()
                hay += "\n".join(v.lower() for v in var.allowed_values)
            item.setHidden(bool(needle) and needle not in hay)
        for group in self._groups:
            children = (group.child(i) for i in range(group.childCount()))
            visible = any(c is not None and not c.isHidden() for c in children)
            group.setHidden(not visible)
            group.setExpanded(bool(needle) and visible)

    def visible_names(self) -> list[str]:
        return [var.name for item, var in self._items if not item.isHidden()]

    # ------------------------------------------------------------------ slots
    def _on_current(self, item: QTreeWidgetItem | None, _previous: object = None) -> None:
        var = item.data(0, _VAR_ROLE) if item is not None else None
        if isinstance(var, Variable):
            self.help.setHtml(variable_html(var))
            self.currentVariableChanged.emit(var)
        else:
            self.currentVariableChanged.emit(None)

    def _on_activated(self, item: QTreeWidgetItem, _column: int) -> None:
        var = item.data(0, _VAR_ROLE)
        if isinstance(var, Variable):
            self.variableActivated.emit(var)

    def _follow_link(self, url: QUrl) -> None:
        target = url.toString()
        if target.startswith("var:"):
            self.select(target[4:])


__all__ = ["VariableBrowser", "dimensions", "variable_html"]
