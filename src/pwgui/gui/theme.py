# SPDX-License-Identifier: GPL-3.0-or-later
"""Visual design tokens and light/dark palettes.

Design direction: a dense, minimal "Swiss" desktop tool. Native fonts, a single accent color,
semantic colors only for meaning (error / warning / info / success), and no decoration. All
semantic colors meet WCAG 4.5:1 contrast against the window background of their mode, and
meaning is never conveyed by color alone: issue labels always carry a text prefix.

Widgets must use :func:`tokens` or the dynamic ``role`` property styles below instead of raw hex
values, so both modes stay consistent.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QGuiApplication, QPalette
from PySide6.QtWidgets import QApplication


class ThemeMode(StrEnum):
    SYSTEM = "system"
    LIGHT = "light"
    DARK = "dark"


@dataclass(frozen=True)
class Tokens:
    dark: bool
    accent: str
    on_accent: str
    error: str
    warning: str
    info: str
    success: str
    text_muted: str
    window: str
    base: str
    alt_base: str
    border: str
    viewer_background: str


LIGHT = Tokens(
    dark=False,
    accent="#2563EB",  # blue-600
    on_accent="#FFFFFF",
    error="#B91C1C",  # 6.5:1 on white
    warning="#B45309",  # 5.0:1 on white
    info="#1D4ED8",
    success="#15803D",
    text_muted="#4B5563",  # 7.6:1 on white
    window="#F3F4F6",
    base="#FFFFFF",
    alt_base="#F9FAFB",
    border="#D1D5DB",
    viewer_background="#FFFFFF",
)

DARK = Tokens(
    dark=True,
    accent="#60A5FA",  # blue-400
    on_accent="#0B1220",
    error="#F87171",  # 6.0:1 on #1E1F22
    warning="#FBBF24",
    info="#93C5FD",
    success="#4ADE80",
    text_muted="#A1A1AA",
    window="#1E1F22",
    base="#17181A",
    alt_base="#222326",
    border="#3A3B3F",
    viewer_background="#17181A",
)

#: line colors for plots with several series (≥ 3:1 against the plot background); the first is
#: the accent. Series also differ by name (legend, tables), so meaning never rests on color.
SERIES_LIGHT = (
    "#2563EB",  # blue
    "#C2410C",  # orange
    "#15803D",  # green
    "#7C3AED",  # violet
    "#BE185D",  # pink
    "#0E7490",  # teal
    "#A16207",  # amber
    "#4B5563",  # gray
)
SERIES_DARK = (
    "#60A5FA",
    "#FB923C",
    "#4ADE80",
    "#C4B5FD",
    "#F472B6",
    "#22D3EE",
    "#FACC15",
    "#A1A1AA",
)

_current: Tokens = LIGHT


def series_color(index: int) -> str:
    """The ``index``-th plot line color of the current theme (cycling)."""
    colors = SERIES_DARK if _current.dark else SERIES_LIGHT
    return colors[index % len(colors)]


def text_color() -> str:
    """The plain text color of the current theme (neutral lines, such as a total DOS)."""
    return "#E6E6E6" if _current.dark else "#111827"


def tokens() -> Tokens:
    """Tokens of the theme currently applied."""
    return _current


def system_prefers_dark() -> bool:
    hints = QGuiApplication.styleHints()
    return hints.colorScheme() == Qt.ColorScheme.Dark


def _palette(t: Tokens) -> QPalette:
    p = QPalette()
    text = QColor("#E6E6E6") if t.dark else QColor("#111827")
    disabled = QColor("#6B6B70") if t.dark else QColor("#9CA3AF")
    button = QColor("#2A2B2E") if t.dark else QColor("#F3F4F6")
    roles = {
        QPalette.ColorRole.Window: QColor(t.window),
        QPalette.ColorRole.WindowText: text,
        QPalette.ColorRole.Base: QColor(t.base),
        QPalette.ColorRole.AlternateBase: QColor(t.alt_base),
        QPalette.ColorRole.Text: text,
        QPalette.ColorRole.Button: button,
        QPalette.ColorRole.ButtonText: text,
        QPalette.ColorRole.ToolTipBase: QColor(t.base),
        QPalette.ColorRole.ToolTipText: text,
        QPalette.ColorRole.PlaceholderText: QColor(t.text_muted),
        QPalette.ColorRole.Highlight: QColor(t.accent),
        QPalette.ColorRole.HighlightedText: QColor(t.on_accent),
        QPalette.ColorRole.Link: QColor(t.accent),
        QPalette.ColorRole.BrightText: QColor(t.error),
    }
    for role, color in roles.items():
        p.setColor(QPalette.ColorGroup.All, role, color)
    for role in (
        QPalette.ColorRole.WindowText,
        QPalette.ColorRole.Text,
        QPalette.ColorRole.ButtonText,
    ):
        p.setColor(QPalette.ColorGroup.Disabled, role, disabled)
    return p


def _stylesheet(t: Tokens) -> str:
    # Only semantic roles and a few density tweaks; everything else comes from the palette.
    return f"""
    QLabel[role="issue-error"]   {{ color: {t.error}; }}
    QLabel[role="issue-warning"] {{ color: {t.warning}; }}
    QLabel[role="issue-info"]    {{ color: {t.info}; }}
    QLabel[role="muted"]         {{ color: {t.text_muted}; }}
    QLabel[role="heading"]       {{ font-weight: 600; }}
    QLabel[role="title"]         {{ font-size: 18pt; font-weight: 600; }}
    QListWidget[role="nav"]::item {{ padding: 6px 8px; }}
    QDockWidget::title           {{ padding: 4px 6px; }}
    QToolBar                     {{ spacing: 2px; }}
    QTabWidget::pane             {{ border-top: 1px solid {t.border}; }}
    QToolButton[role="element"]:checked {{
        background: {t.accent}; color: {t.on_accent}; border: 1px solid {t.accent};
        border-radius: 3px; font-weight: 600;
    }}
    """


def apply_theme(app: QApplication, mode: ThemeMode = ThemeMode.SYSTEM) -> Tokens:
    """Apply the Fusion style with the light or dark palette and return the active tokens."""
    global _current
    dark = mode is ThemeMode.DARK or (mode is ThemeMode.SYSTEM and system_prefers_dark())
    _current = DARK if dark else LIGHT
    app.setStyle("Fusion")
    app.setPalette(_palette(_current))
    app.setStyleSheet(_stylesheet(_current))
    return _current


def monospace_font() -> QFont:
    font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
    font.setStyleHint(QFont.StyleHint.Monospace)
    return font
