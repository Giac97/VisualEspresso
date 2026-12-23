# SPDX-License-Identifier: GPL-3.0-or-later
"""pyqtgraph plots in the application's theme.

:class:`SeriesPlot`: one series per plot, in the accent color, and optional threshold lines in a
semantic color. :class:`CurvesPlot`: several named curves (bands, DOS) with a legend, labelled
reference lines and point markers. Every line carries a text label, so meaning never depends on
color alone. Axis labels name their units. ``series()``/``curves()`` return the plotted values,
so tests (and data tables) never have to read pixels.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

os.environ.setdefault("PYQTGRAPH_QT_LIB", "PySide6")

import numpy as np
import pyqtgraph as pg
from numpy.typing import NDArray
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QPen, QTransform
from PySide6.QtWidgets import QWidget

from pwgui.gui.theme import series_color, text_color, tokens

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
        integer_x: bool = True,
    ) -> None:
        """``integer_x``: x values are steps or iterations (no fractional ticks)."""
        super().__init__(parent)
        self.title = title
        self.log_y = log_y
        self.integer_x = integer_x
        self.x_inverted = False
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
            if self.integer_x:  # steps and iterations are integers: no 1.5 ticks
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
            # at the right of the plot (along the line, which an inverted axis reverses)
            labelOpts={"position": 0.05 if self.x_inverted else 0.95, "anchors": [(1, 1), (1, 1)]},
        )
        self.getPlotItem().addItem(line)
        self._thresholds[name] = (value, line)
        self._style_threshold(line)
        self._fit_y()

    def set_x_inverted(self, inverted: bool) -> None:
        """Larger x to the left (e.g. a k-spacing: denser meshes to the right)."""
        self.x_inverted = inverted
        self.getPlotItem().invertX(inverted)
        for name, (value, line) in list(self._thresholds.items()):
            self.set_threshold(name, value, str(line.label.format))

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


@dataclass(frozen=True)
class Curve:
    """A named line. ``color`` indexes the theme's series colors (None: the text color, for a
    total). NaN values leave gaps. ``legend`` False keeps it out of the legend (e.g. every band
    but the first)."""

    name: str
    xs: Sequence[float] | NDArray[np.float64]
    ys: Sequence[float] | NDArray[np.float64]
    color: int | None = 0
    dashed: bool = False
    width: float = 1.5
    legend: bool = True


class CurvesPlot(pg.PlotWidget):  # type: ignore[misc]
    """Several named curves with a legend, labelled horizontal/vertical lines, x-axis tick
    labels (band-path vertices) and point markers (band edges)."""

    def __init__(
        self,
        title: str,
        x_label: str,
        y_label: str,
        parent: QWidget | None = None,
        legend: bool = True,
        legend_corner: Literal["top", "bottom"] = "top",
    ) -> None:
        """``legend_corner``: the right-hand corner the legend sits in, where the curves
        leave room for it."""
        super().__init__(parent)
        self.title = title
        self._curves: list[tuple[Curve, pg.PlotDataItem]] = []
        self._lines: dict[str, tuple[float, int, str, pg.InfiniteLine]] = {}
        self._points: dict[
            str, tuple[list[tuple[float, float]], pg.ScatterPlotItem, list[pg.TextItem]]
        ] = {}
        self._ticks: list[tuple[float, str]] = []
        self._tick_lines: list[pg.InfiniteLine] = []
        self._regions: dict[str, tuple[list[tuple[float, float]], str, list[Any]]] = {}
        item = self.getPlotItem()
        item.setLabel("bottom", x_label)
        item.setLabel("left", y_label)
        item.showGrid(x=False, y=True, alpha=0.2)
        item.setMenuEnabled(False)
        item.hideButtons()
        for name in ("left", "bottom"):
            item.getAxis(name).enableAutoSIPrefix(False)
        item.getAxis("left").setWidth(56)
        self.setMouseEnabled(x=False, y=False)
        self.legend = item.addLegend(offset=(-10, 10 if legend_corner == "top" else -10))
        self._legend_wanted = legend
        self.legend.setVisible(False)  # until it lists something
        self.setAccessibleName(title)
        self.setMinimumSize(160, 160)
        self.restyle()

    # ------------------------------------------------------------------ data
    def set_curves(self, curves: Sequence[Curve]) -> None:
        item = self.getPlotItem()
        for _, data_item in self._curves:
            item.removeItem(data_item)
        self.legend.clear()
        self._curves = []
        for curve in curves:
            data_item = pg.PlotDataItem(list(curve.xs), list(curve.ys), connect="finite", name=None)
            item.addItem(data_item)
            if curve.legend:
                self.legend.addItem(data_item, curve.name)
            self._curves.append((curve, data_item))
            self._style_curve(curve, data_item)
        self._update_legend()

    def _update_legend(self) -> None:
        self.legend.setVisible(self._legend_wanted and bool(self.legend.items))

    def curves(self) -> dict[str, tuple[list[float], list[float]]]:
        """Plotted values by curve name (the first curve of a name; NaN marks a gap)."""
        out: dict[str, tuple[list[float], list[float]]] = {}
        for curve, _ in self._curves:
            out.setdefault(curve.name, ([float(x) for x in curve.xs], [float(y) for y in curve.ys]))
        return out

    def curve_names(self) -> list[str]:
        return [curve.name for curve, _ in self._curves]

    def legend_names(self) -> list[str]:
        """What the legend lists (empty when the plot shows no legend)."""
        if not self.legend.isVisible():
            return []
        return [label.text for _, label in self.legend.items]

    def set_title(self, title: str) -> None:
        self.title = title
        self.setAccessibleName(title)
        self.getPlotItem().setTitle(title, color=QColor(text_color()).name(), size="10pt")

    def set_line(self, name: str, value: float | None, angle: int = 0, label: str = "") -> None:
        """A labelled reference line (horizontal at y = value, or vertical with angle 90)."""
        old = self._lines.pop(name, None)
        if old is not None:
            self.getPlotItem().removeItem(old[3])
        if value is None:
            return
        line = pg.InfiniteLine(
            pos=value,
            angle=angle,
            movable=False,
            label=label or name,
            labelOpts={"position": 0.96 if angle == 0 else 0.04, "anchors": [(1, 1), (1, 1)]},
        )
        self.getPlotItem().addItem(line, ignoreBounds=True)
        self._lines[name] = (value, angle, label or name, line)
        self._style_line(line)

    def lines(self) -> dict[str, tuple[float, str]]:
        return {name: (value, label) for name, (value, _, label, _) in self._lines.items()}

    def set_line_label_position(self, name: str, position: float) -> None:
        """Where along a line its label sits (0: left or bottom end, 1: right or top end), so
        close lines keep their labels apart."""
        line = self._lines[name][3]
        line.label.setPosition(position)
        line.label.anchors = [(0, 1), (0, 1)] if position < 0.5 else [(1, 1), (1, 1)]
        line.label.updatePosition()

    def set_region(self, name: str, spans: Sequence[tuple[float, float]], label: str = "") -> None:
        """Shaded x ranges (one name, several spans: a region across a periodic boundary); the
        label is their tooltip. An empty list removes them."""
        item = self.getPlotItem()
        old = self._regions.pop(name, None)
        if old is not None:
            for graphic in old[2]:
                item.removeItem(graphic)
        if not spans:
            return
        graphics: list[Any] = []
        for lo, hi in spans:
            region = pg.LinearRegionItem(values=(lo, hi), movable=False)
            region.setZValue(-10)  # under the curves
            region.setToolTip(label)
            item.addItem(region, ignoreBounds=True)
            graphics.append(region)
        self._regions[name] = ([(float(a), float(b)) for a, b in spans], label, graphics)
        self._style_regions()

    def regions(self) -> dict[str, tuple[list[tuple[float, float]], str]]:
        return {name: (spans, label) for name, (spans, label, _) in self._regions.items()}

    def set_points(
        self,
        name: str,
        points: Sequence[tuple[float, float]],
        labels: Sequence[str] = (),
        sizes: Sequence[float] | None = None,
    ) -> None:
        """Markers at ``points``, each with its text label (without labels, the set is named
        in the legend), ``sizes`` in pixels. An empty list removes them."""
        item = self.getPlotItem()
        old = self._points.pop(name, None)
        if old is not None:
            item.removeItem(old[1])
            self.legend.removeItem(old[1])
            for text in old[2]:
                item.removeItem(text)
        if not points:
            return
        # unnamed: a named item would also be added to the legend by addItem
        scatter = pg.ScatterPlotItem([p[0] for p in points], [p[1] for p in points], size=9)
        if sizes is not None:
            scatter.setSize(list(sizes))
        item.addItem(scatter)
        texts = []
        xs = [x for c, _ in self._curves for x in np.asarray(c.xs, dtype=float).ravel()]
        finite = [x for x in xs if math.isfinite(x)]
        lo, hi = (min(finite), max(finite)) if finite else (0.0, 0.0)
        for (x, y), label in zip(points, labels, strict=False):
            # centered above its point, except at the curves' ends: inward, so it isn't cut
            edge = 0.05 * (hi - lo)
            ax = 0.0 if x <= lo + edge else 1.0 if x >= hi - edge else 0.5
            text = pg.TextItem(label, anchor=(ax, 1.3))
            text.setPos(x, y)
            item.addItem(text, ignoreBounds=True)
            texts.append(text)
        if not labels:
            self.legend.addItem(scatter, name)
        self._points[name] = (list(points), scatter, texts)
        self._style_points(scatter, texts)
        self._update_legend()

    def points(self) -> dict[str, list[tuple[float, float]]]:
        return {name: list(pts) for name, (pts, _, _) in self._points.items()}

    def point_anchors(self) -> dict[str, list[tuple[float, float]]]:
        """Where each label sits relative to its point (pyqtgraph anchors: (0.5, y) centered,
        (0, y) to the right, (1, y) to the left)."""
        return {
            name: [(float(t.anchor.x()), float(t.anchor.y())) for t in texts]
            for name, (_, _, texts) in self._points.items()
        }

    def point_labels(self) -> dict[str, list[str]]:
        return {
            name: [str(t.textItem.toPlainText()) for t in texts]
            for name, (_, _, texts) in self._points.items()
        }

    def set_x_ticks(self, ticks: Sequence[tuple[float, str]]) -> None:
        """Labelled x positions (band-path vertices), each with a thin vertical line."""
        item = self.getPlotItem()
        for line in self._tick_lines:
            item.removeItem(line)
        self._ticks = [(float(x), label) for x, label in ticks]
        axis = item.getAxis("bottom")
        axis.setTicks([self._ticks, []] if self._ticks else None)
        # the path's end labels sit on the plot's edges: keep them
        axis.setStyle(hideOverlappingLabels=not self._ticks)
        self._tick_lines = []
        for x, _ in self._ticks:
            line = pg.InfiniteLine(pos=x, angle=90, movable=False)
            item.addItem(line, ignoreBounds=True)
            self._tick_lines.append(line)
        self._style_ticks()

    def x_ticks(self) -> list[tuple[float, str]]:
        return list(self._ticks)

    def set_ranges(
        self, x: tuple[float, float] | None = None, y: tuple[float, float] | None = None
    ) -> None:
        item = self.getPlotItem()
        if x is not None:
            item.setXRange(*x, padding=0)
        if y is not None:
            item.setYRange(*y, padding=0)

    def ranges(self) -> tuple[tuple[float, float], tuple[float, float]]:
        (x0, x1), (y0, y1) = self.getPlotItem().viewRange()
        return (float(x0), float(x1)), (float(y0), float(y1))

    # ------------------------------------------------------------------ theme
    def _style_curve(self, curve: Curve, data_item: pg.PlotDataItem) -> None:
        color = QColor(text_color() if curve.color is None else series_color(curve.color))
        style = Qt.PenStyle.DashLine if curve.dashed else Qt.PenStyle.SolidLine
        data_item.setPen(pg.mkPen(color, width=curve.width, style=style))

    def _style_line(self, line: pg.InfiniteLine) -> None:
        color = QColor(tokens().text_muted)
        line.setPen(pg.mkPen(color, width=1, style=Qt.PenStyle.DashLine))
        line.label.setColor(color)

    def _style_points(self, scatter: pg.ScatterPlotItem, texts: Sequence[pg.TextItem]) -> None:
        color = QColor(tokens().error)
        scatter.setPen(pg.mkPen(color, width=1.5))
        scatter.setBrush(pg.mkBrush(QColor(tokens().base)))
        for text in texts:
            text.setColor(color)

    def _style_ticks(self) -> None:
        for line in self._tick_lines:
            line.setPen(pg.mkPen(QColor(tokens().border), width=1))

    def restyle(self) -> None:
        t = tokens()
        text = QColor(text_color())
        self.setBackground(QColor(t.base))
        item = self.getPlotItem()
        item.setTitle(self.title, color=text.name(), size="10pt")
        for name in ("left", "bottom"):
            axis = item.getAxis(name)
            axis.setPen(QPen(QColor(t.border)))
            axis.setTextPen(QPen(QColor(t.text_muted)))
            axis.label.setDefaultTextColor(text)
        self.legend.setLabelTextColor(text)
        self.legend.setBrush(pg.mkBrush(QColor(t.base)))
        self.legend.setPen(pg.mkPen(QColor(t.border)))
        for curve, data_item in self._curves:
            self._style_curve(curve, data_item)
        for _, _, _, line in self._lines.values():
            self._style_line(line)
        for _, scatter, texts in self._points.values():
            self._style_points(scatter, texts)
        self._style_ticks()
        self._style_regions()

    def _style_regions(self) -> None:
        t = tokens()
        fill = QColor(t.accent)
        fill.setAlpha(40)
        for _, _, graphics in self._regions.values():
            for graphic in graphics:
                graphic.setBrush(pg.mkBrush(fill))
                for line in graphic.lines:
                    line.setPen(pg.mkPen(fill, width=0))


class SlicePlot(pg.PlotWidget):  # type: ignore[misc]
    """A 2D cut of a grid drawn in the plane's true shape (a skewed cell stays skewed), with a
    color bar naming the quantity and its unit. ``signed`` data gets a diverging map centered
    on 0."""

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.title = title
        self._values: NDArray[np.float64] | None = None
        self._levels: tuple[float, float] = (0.0, 1.0)
        self._signed = False
        item = self.getPlotItem()
        item.setLabel("bottom", "Å")
        item.setLabel("left", "Å")
        item.setMenuEnabled(False)
        item.hideButtons()
        for name in ("left", "bottom"):
            item.getAxis(name).enableAutoSIPrefix(False)
        item.setAspectLocked(True)
        self.setMouseEnabled(x=False, y=False)
        self.image = pg.ImageItem(axisOrder="col-major")
        item.addItem(self.image)
        self.colorbar = pg.ColorBarItem(
            values=(0, 1), colorMap=pg.colormap.get("viridis"), interactive=False, width=14
        )
        self.colorbar.setImageItem(self.image, insert_in=item)
        self.setAccessibleName(title)
        self.setMinimumSize(200, 200)
        self.restyle()

    def set_slice(
        self,
        values: NDArray[np.float64],
        u: Sequence[float],
        v: Sequence[float],
        label: str,
        signed: bool = False,
    ) -> None:
        """``values[i, j]`` at i/nu · u + j/nv · v (2D vectors in Å); ``label`` names the
        quantity and its unit for the color bar."""
        self._values = np.asarray(values, dtype=float)
        nu, nv = self._values.shape
        self.image.setImage(self._values, autoLevels=False)
        self.image.setTransform(QTransform(u[0] / nu, u[1] / nu, v[0] / nv, v[1] / nv, 0.0, 0.0))
        if signed:
            top = float(np.max(np.abs(self._values))) or 1.0
            self._levels = (-top, top)
            cmap = pg.colormap.get("CET-D1")
        else:
            lo, hi = float(np.min(self._values)), float(np.max(self._values))
            self._levels = (lo, hi if hi > lo else lo + 1.0)
            cmap = pg.colormap.get("viridis")
        self._signed = signed
        self.colorbar.setColorMap(cmap)
        self.colorbar.setLevels(self._levels)
        self.colorbar.setLabel("right", label)
        corners = np.array([[0, 0], u, np.add(u, v), v], dtype=float)
        self.getPlotItem().setRange(
            xRange=(corners[:, 0].min(), corners[:, 0].max()),
            yRange=(corners[:, 1].min(), corners[:, 1].max()),
            padding=0.02,
        )

    def values(self) -> NDArray[np.float64] | None:
        return self._values

    def levels(self) -> tuple[float, float]:
        return self._levels

    def signed(self) -> bool:
        return self._signed

    def restyle(self) -> None:
        t = tokens()
        text = QColor(text_color())
        self.setBackground(QColor(t.base))
        item = self.getPlotItem()
        item.setTitle(self.title, color=text.name(), size="10pt")
        for name in ("left", "bottom"):
            axis = item.getAxis(name)
            axis.setPen(QPen(QColor(t.border)))
            axis.setTextPen(QPen(QColor(t.text_muted)))
            axis.label.setDefaultTextColor(text)
        bar_axis = self.colorbar.getAxis("right")
        bar_axis.setTextPen(QPen(QColor(t.text_muted)))
        bar_axis.label.setDefaultTextColor(text)

    def set_title(self, title: str) -> None:
        self.title = title
        self.setAccessibleName(title)
        self.getPlotItem().setTitle(title, color=QColor(text_color()).name(), size="10pt")


class RegionMapPlot(pg.PlotWidget):  # type: ignore[misc]
    """A phase map: one colour per phase over a rectangular grid, cells outside the stability
    window greyed, boundary points on top. Names are listed by the document beside the plot
    (``regions()`` counts the cells of each), so meaning never depends on color alone."""

    def __init__(
        self, title: str, x_label: str, y_label: str, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.title = title
        self._labels: list[str] = []
        self._stable: NDArray[np.int64] | None = None
        self._outside: NDArray[np.bool_] | None = None
        self._boundaries: list[tuple[float, float]] = []
        self._extent = (0.0, 1.0, 0.0, 1.0)
        item = self.getPlotItem()
        item.setLabel("bottom", x_label)
        item.setLabel("left", y_label)
        item.setMenuEnabled(False)
        item.hideButtons()
        for name in ("left", "bottom"):
            item.getAxis(name).enableAutoSIPrefix(False)
        self.setMouseEnabled(x=False, y=False)
        self.image = pg.ImageItem(axisOrder="col-major")
        item.addItem(self.image)
        self.scatter = pg.ScatterPlotItem(size=4)
        item.addItem(self.scatter)
        self.setAccessibleName(title)
        self.setMinimumSize(240, 240)
        self.restyle()

    def set_map(
        self,
        xs: Sequence[float],
        ys: Sequence[float],
        stable: NDArray[np.int64],
        labels: Sequence[str],
        outside: NDArray[np.bool_] | None = None,
    ) -> None:
        """``stable[i, j]`` is the phase at (xs[i], ys[j])."""
        self._labels = list(labels)
        self._stable = np.asarray(stable)
        self._outside = None if outside is None else np.asarray(outside, bool)
        dx = (xs[-1] - xs[0]) / max(len(xs) - 1, 1)
        dy = (ys[-1] - ys[0]) / max(len(ys) - 1, 1)
        self._extent = (xs[0] - dx / 2, xs[-1] + dx / 2, ys[0] - dy / 2, ys[-1] + dy / 2)
        self.image.setRect(QRectF(self._extent[0], self._extent[2], len(xs) * dx, len(ys) * dy))
        self.getPlotItem().setRange(xRange=self._extent[:2], yRange=self._extent[2:], padding=0.0)
        self._paint()

    def _paint(self) -> None:
        if self._stable is None:
            return

        def channels(color: QColor) -> list[float]:
            return [float(color.red()), float(color.green()), float(color.blue())]

        palette = np.array([channels(QColor(series_color(k))) for k in range(len(self._labels))])
        rgb: NDArray[np.float64] = palette[self._stable]
        if self._outside is not None:
            grey = np.array(channels(QColor(tokens().border)))
            rgb = np.where(self._outside[..., None], rgb * 0.35 + grey * 0.65, rgb)
        alpha = np.full((*self._stable.shape, 1), 255.0)
        self.image.setImage(
            np.concatenate([rgb, alpha], axis=-1).astype(np.uint8), autoLevels=False
        )

    def set_boundaries(self, points: Sequence[tuple[float, float]]) -> None:
        self._boundaries = [(float(x), float(y)) for x, y in points]
        self.scatter.setData(
            [p[0] for p in self._boundaries],
            [p[1] for p in self._boundaries],
            brush=pg.mkBrush(QColor(text_color())),
            pen=None,
        )

    def regions(self) -> dict[str, int]:
        """Cells inside the window per phase (a phase that is nowhere stable has 0)."""
        if self._stable is None:
            return {}
        inside = np.ones(self._stable.shape, bool) if self._outside is None else ~self._outside
        return {
            label: int(np.count_nonzero((self._stable == k) & inside))
            for k, label in enumerate(self._labels)
        }

    def outside_cells(self) -> int:
        return 0 if self._outside is None else int(np.count_nonzero(self._outside))

    def boundaries(self) -> list[tuple[float, float]]:
        return list(self._boundaries)

    def restyle(self) -> None:
        t = tokens()
        text = QColor(text_color())
        self.setBackground(QColor(t.base))
        item = self.getPlotItem()
        item.setTitle(self.title, color=text.name(), size="10pt")
        for name in ("left", "bottom"):
            axis = item.getAxis(name)
            axis.setPen(QPen(QColor(t.border)))
            axis.setTextPen(QPen(QColor(t.text_muted)))
            axis.label.setDefaultTextColor(text)
        self._paint()
        self.set_boundaries(self._boundaries)

    def set_title(self, title: str) -> None:
        self.title = title
        self.setAccessibleName(title)
        self.getPlotItem().setTitle(title, color=QColor(text_color()).name(), size="10pt")


__all__ = ["Curve", "CurvesPlot", "RegionMapPlot", "SeriesPlot", "SlicePlot"]
