# SPDX-License-Identifier: GPL-3.0-or-later
import pytest

from pwgui.gui.widgets.output_view import OutputView, issue_text

pytestmark = pytest.mark.gui


def test_warnings_and_errors_are_counted_and_found(qtbot) -> None:
    view = OutputView(100)
    qtbot.addWidget(view)
    view.set_lines(["start", "<01s> P1: [WARNING] small", "fine", "[ERROR] stopped", "end"])
    assert view.issue_lines() == [(1, "warning"), (3, "error")]
    assert issue_text(view) == "1 error, 1 warning"
    assert view.show_next_issue() == 1
    assert view.textCursor().selectedText() == "<01s> P1: [WARNING] small"
    assert view.show_next_issue() == 3
    assert view.show_next_issue() == 1  # from the top again


def test_quiet_output_has_none(qtbot) -> None:
    view = OutputView(100)
    qtbot.addWidget(view)
    view.set_lines(["JOB DONE."])
    assert issue_text(view) == ""
    assert view.show_next_issue() is None
