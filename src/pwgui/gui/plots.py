# SPDX-License-Identifier: GPL-3.0-or-later
"""pyqtgraph plots in the application's theme.

One series per plot, in the accent color, and optional threshold lines in a semantic color.
Every threshold carries a text label, so meaning never depends on color alone. Axis labels name
their units. :meth:`SeriesPlot.series` returns the plotted values, so tests (and data tables)
never have to read pixels.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence

os.environ.setdefault("PYQTGRAPH_QT_LIB", "PySide6")

import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPen
from PySide6.QtWidgets import QWidget

from pwgui.gui.theme import tokens

pg.setConfigOptions(antialias=True)


class SeriesPlot(pg.PlotWidget):  # type: ignore[misc]
    """A titled x/y plot of one series, with optional threshold lines (log scale optional)."""

    def __init__(
        self,
        title: str,
        x_label: str,
        y_label: str,
        log_y: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.title = title
        self.log_y = log_y
        self._xs: list[float] = []
        self._ys: list[float] = []
        self._thresholds: dict[str, tuple[float, pg.InfiniteLine]] = {}
        self._all_zero = False
        self._marker: pg.InfiniteLine | None = None
        item = self.getPlotItem()
        item.setLabel("bottom", x_label)
        item.setLabel("left", y_label)
        item.setLogMode(x=False, y=log_y)
        item.showGrid(x=True, y=True, alpha=0.25)
        item.setMenuEnabled(False)
        item.hideButtons()
        for name in ("left", "bottom"):
            # labels carry their unit; a "(x0.001)" scale factor would contradict it
            item.getAxis(name).enableAutoSIPrefix(False)
        item.getAxis("left").setWidth(64)
        self.setMouseEnabled(x=False, y=False)
        self._curve = item.plot([], [])
        #: shown instead of an empty plot when every value is 0 (or negative) on a log scale
        self.note = pg.TextItem(anchor=(0.5, 0.5))
        self.note.setZValue(10)
        item.addItem(self.note, ignoreBounds=True)
        self.setAccessibleName(title)
        self.setMinimumHeight(140)
        self.restyle()

    # ------------------------------------------------------------------ data
    def set_series(self, xs: Sequence[float], ys: Sequence[float | None]) -> None:
        """Plot these points; missing values (None, NaN, ≤ 0 on a log scale) are skipped."""
        points = [
            (float(x), float(y))
            for x, y in zip(xs, ys, strict=True)
            if y is not None and math.isfinite(y) and (y > 0 or not self.log_y)
        ]
        self._xs = [x for x, _ in points]
        self._ys = [y for _, y in points]
        self._curve.setData(self._xs, self._ys)
        item = self.getPlotItem()
        given = [y for y in ys if y is not None and math.isfinite(y)]
        all_zero = self.log_y and bool(given) and not points
        self.note.setText("All values are 0" if all_zero else "")
        xs_known = self._xs or [float(x) for x, y in zip(xs, ys, strict=True) if y is not None]
        if xs_known:
            lo, hi = min(xs_known), max(xs_known)
            if lo == hi:
                lo, hi = lo - 0.5, hi + 0.5
            item.setXRange(lo, hi, padding=0.05)
            # steps and iterations are integers: no 1.5 ticks
            major = max(1, math.ceil((hi - lo) / 8))
            item.getAxis("bottom").setTickSpacing(major, major)
            if all_zero:
                self.note.setPos((lo + hi) / 2, 0)
        item.getAxis("left").setStyle(showValues=not all_zero)
        self._all_zero = all_zero
        self._fit_y()

    def _fit_y(self) -> None:
        """Y range over the data and the threshold lines (so their labels stay visible)."""
        item = self.getPlotItem()
        if self._all_zero:
            item.setYRange(-1, 1, padding=0)
            return
        values = self._ys + [v for v, _ in self._thresholds.values()]
        if self.log_y:
            values = [math.log10(v) for v in values if v > 0]
        if not values:
            item.enableAutoRange(axis="y")
            return
        lo, hi = min(values), max(values)
        span = hi - lo or (1.0 if self.log_y else max(abs(hi) * 0.1, 1.0))
        item.setYRange(lo - 0.08 * span, hi + 0.15 * span, padding=0)

    def note_text(self) -> str:
        return str(self.note.textItem.toPlainText())

    def series(self) -> tuple[list[float], list[float]]:
        """The plotted points (in data units, not log10)."""
        return list(self._xs), list(self._ys)

    def set_threshold(self, name: str, value: float | None, label: str = "") -> None:
        """A horizontal line at ``value`` (removed if None), labelled ``label``."""
        old = self._thresholds.pop(name, None)
        if old is not None:
            self.getPlotItem().removeItem(old[1])
        if value is None or (self.log_y and value <= 0):
            self._fit_y()
            return
        line = pg.InfiniteLine(
            pos=math.log10(value) if self.log_y else value,
            angle=0,
            movable=False,
            label=label or name,
            labelOpts={"position": 0.95, "anchors": [(1, 1), (1, 1)]},
        )
        self.getPlotItem().addItem(line)
        self._thresholds[name] = (value, line)
        self._style_threshold(line)
        self._fit_y()

    def set_marker(self, x: float | None) -> None:
        """A vertical line at ``x`` (e.g. the step shown in 3D); None removes it."""
        item = self.getPlotItem()
        if x is None:
            if self._marker is not None:
                item.removeItem(self._marker)
                self._marker = None
            return
        if self._marker is None:
            self._marker = pg.InfiniteLine(angle=90, movable=False)
            item.addItem(self._marker, ignoreBounds=True)
            self._style_marker()
        self._marker.setValue(x)

    def marker(self) -> float | None:
        return None if self._marker is None else float(self._marker.value())

    def _style_marker(self) -> None:
        if self._marker is not None:
            self._marker.setPen(pg.mkPen(QColor(tokens().text_muted), width=1))

    def thresholds(self) -> dict[str, float]:
        return {name: value for name, (value, _) in self._thresholds.items()}

    # ------------------------------------------------------------------ theme
    def restyle(self) -> None:
        t = tokens()
        text = QColor("#E6E6E6") if t.dark else QColor("#111827")
        self.setBackground(QColor(t.base))
        item = self.getPlotItem()
        item.setTitle(self.title, color=text.name(), size="10pt")
        for name in ("left", "bottom"):
            axis = item.getAxis(name)
            axis.setPen(QPen(QColor(t.border)))
            axis.setTextPen(QPen(QColor(t.text_muted)))
            axis.label.setDefaultTextColor(text)
        pen = pg.mkPen(QColor(t.accent), width=2)
        self._curve.setPen(pen)
        self._curve.setSymbol("o")
        self._curve.setSymbolSize(5)
        self._curve.setSymbolPen(pen)
        self._curve.setSymbolBrush(QColor(t.accent))
        self.note.setColor(QColor(t.text_muted))
        self._style_marker()
        for _, line in self._thresholds.values():
            self._style_threshold(line)

    def _style_threshold(self, line: pg.InfiniteLine) -> None:
        color = QColor(tokens().success)
        line.setPen(pg.mkPen(color, width=2, style=Qt.PenStyle.DashLine))
        line.label.setColor(color)


__all__ = ["SeriesPlot"]
