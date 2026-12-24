# SPDX-License-Identifier: GPL-3.0-or-later
"""The documentation (``gui/resources/help``) and its viewer: every page and link works, and
every label that a page quotes exists in the GUI."""

import ast
import re
from functools import cache
from pathlib import Path

import pytest
from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices, QImage
from PySide6.QtWidgets import QMenu

import pwgui.gui
from pwgui.core.qe.families import FAMILIES
from pwgui.core.qe.options import PRECISION_LEVELS
from pwgui.core.structure.examples import EXAMPLES
from pwgui.gui.help_viewer import (
    CONTENTS,
    HELP_DIR,
    SETUP,
    TUTORIAL,
    HelpWindow,
    page_order,
    page_title,
)
from pwgui.gui.main_window import MainWindow
from pwgui.gui.widgets.welcome import WelcomePage

pytestmark = pytest.mark.gui

PAGES = sorted(p.name for p in HELP_DIR.glob("*.md"))
LINK = re.compile(r"(!?)\[[^\]]*\]\(([^)]+)\)")
BOLD = re.compile(r"\*\*(.+?)\*\*", re.DOTALL)
#: labels of Qt's own buttons
STANDARD_BUTTONS = {"OK", "Cancel", "Close", "Help"}


def text_of(page: str) -> str:
    """A page without its code blocks."""
    text = (HELP_DIR / page).read_text(encoding="utf-8")
    return re.sub(r"```.*?```", "", text, flags=re.DOTALL)


def quoted_labels(page: str) -> list[str]:
    return [" ".join(m.split()) for m in BOLD.findall(text_of(page))]


def plain(label: str) -> str:
    """A label as it is shown: Qt marks the shortcut letter with ``&``."""
    return label.replace("&&", "\0").replace("&", "").replace("\0", "&")


@cache
def gui_labels() -> frozenset[str]:
    """Every string of the GUI's code, and the names it takes from core."""
    found = set(STANDARD_BUTTONS)
    for path in Path(pwgui.gui.__file__).parent.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                found.update((node.value, plain(node.value), node.value.removesuffix(":")))
    found.update(EXAMPLES)
    found.update(f.label for f in FAMILIES)
    found.update(level.label for level in PRECISION_LEVELS.values())
    return frozenset(found)


@pytest.fixture
def window(qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    return w


def menu_entries(menu: QMenu) -> dict[str, QMenu | None]:
    menu.aboutToShow.emit()  # some menus are filled when they open
    return {plain(a.text()): a.menu() for a in menu.actions() if a.text()}


# ------------------------------------------------------------------ the text
def test_the_contents_list_every_page() -> None:
    assert sorted(page_order()) == PAGES
    assert {CONTENTS, SETUP, TUTORIAL} <= set(PAGES)


@pytest.mark.parametrize("page", PAGES)
def test_links_and_images_exist(page) -> None:
    assert (HELP_DIR / page).read_text(encoding="utf-8").startswith("# ")
    for image, target in LINK.findall(text_of(page)):
        if target.startswith("https://"):
            continue
        # no anchors (Qt's Markdown has none) and nothing outside the packaged directory
        path = (HELP_DIR / target).resolve()
        assert path.is_file(), f"{page}: {target}"
        assert path.is_relative_to(HELP_DIR.resolve()), f"{page}: {target}"
        assert path.suffix == (".png" if image else ".md")
        if image:
            assert not QImage(str(path)).isNull()


def test_every_image_is_used() -> None:
    used = {t for page in PAGES for image, t in LINK.findall(text_of(page)) if image}
    assert used == {f"images/{p.name}" for p in (HELP_DIR / "images").iterdir()}


@pytest.mark.parametrize("page", PAGES)
def test_quoted_labels_exist(page) -> None:
    """Bold text is a label of the GUI, exactly as shown. Rename one, and its pages fail here."""
    missing = [
        part
        for label in quoted_labels(page)
        for part in label.split(" → ")
        if part not in gui_labels()
    ]
    assert not missing


def test_quoted_menu_paths_exist(window) -> None:
    """**File → New Project…** is that entry of that menu."""
    menus = {plain(a.text()): a.menu() for a in window.menuBar().actions()}
    checked = 0
    for page in PAGES:
        for label in quoted_labels(page):
            first, *rest = label.split(" → ")
            if first not in menus or not rest:
                continue
            menu = menus[first]
            for part in rest:
                assert menu is not None, f"{page}: {label}"
                entries = menu_entries(menu)
                assert part in entries, f"{page}: {label}"
                menu = entries[part]
            checked += 1
    assert checked > 30


def test_label_check_sees_a_wrong_label() -> None:
    assert "Get Pseudopotentials…" in gui_labels()
    assert "Get Pseudopotential Files…" not in gui_labels()


# ------------------------------------------------------------------ the viewer
def test_viewer_loads_every_page(qtbot) -> None:
    help_ = HelpWindow()
    qtbot.addWidget(help_)
    assert help_.pages.count() == len(PAGES)
    for row, page in enumerate(page_order()):
        help_.pages.setCurrentRow(row)
        assert help_.current_page() == page
        # rendered as Markdown: the heading without its mark
        assert help_.browser.toPlainText().splitlines()[0] == page_title(page)
        assert help_.browser.document().size().width() <= help_.browser.viewport().width()


def test_viewer_follows_links_and_goes_back(qtbot, monkeypatch) -> None:
    opened: list[QUrl] = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url) or True)
    help_ = HelpWindow()
    qtbot.addWidget(help_)
    help_.show_page()
    assert not help_.act_back.isEnabled()
    help_.browser.setSource(help_.browser.source().resolved(QUrl(TUTORIAL)))  # a click does this
    assert help_.current_page() == TUTORIAL
    assert help_.pages.currentItem().text() == page_title(TUTORIAL)
    help_.act_back.trigger()
    assert help_.current_page() == CONTENTS
    assert help_.pages.currentRow() == 0
    help_.act_forward.trigger()
    assert help_.current_page() == TUTORIAL
    assert help_.browser.openExternalLinks()


def test_help_menu_and_welcome_page_open_the_help(window) -> None:
    assert window.act_help.shortcut().toString() == "F1"
    window.act_help.trigger()
    help_ = window.help_window
    assert help_.isVisible()
    assert help_.current_page() == CONTENTS
    window.act_tutorial.trigger()
    assert window.help_window is help_
    assert help_.current_page() == TUTORIAL
    welcome = window.documents.widget(0)
    assert isinstance(welcome, WelcomePage)
    assert window.act_tutorial in welcome.shown_actions()
    window.close()
    assert not help_.isVisible()
