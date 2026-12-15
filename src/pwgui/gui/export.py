# SPDX-License-Identifier: GPL-3.0-or-later
"""Exporting an input deck from the GUI: choose a directory, write in the background, report."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

from PySide6.QtWidgets import QFileDialog, QMessageBox, QWidget

from pwgui.config import Config
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.run.export import export_deck, export_workflow_deck
from pwgui.core.run.local import RunSpec
from pwgui.core.workflow.model import Workflow
from pwgui.gui.workers import run_in_background

log = logging.getLogger("pwgui.gui")


def ask_export_directory(parent: QWidget) -> tuple[Path, bool] | None:
    """Ask for the deck's directory; a non-empty one needs confirmation. Returns
    ``(directory, overwrite)`` or None if the user cancelled."""
    chosen = QFileDialog.getExistingDirectory(parent, "Export Input Deck To", str(Path.home()))
    if not chosen:
        return None
    dest = Path(chosen)
    if not any(dest.iterdir()):
        return dest, False
    answer = QMessageBox.question(
        parent,
        "Directory not empty",
        f"{dest} is not empty. Write the deck into it anyway? Files with the same names are "
        "replaced; other files are kept.",
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        QMessageBox.StandardButton.No,
    )
    return (dest, True) if answer == QMessageBox.StandardButton.Yes else None


def export_in_background(
    parent: QWidget,
    calc: PwCalculation | Workflow,
    dest: Path,
    spec: RunSpec,
    config: Config,
    overwrite: bool = False,
    on_written: Callable[[Path], None] | None = None,
    report: bool = True,
    on_finished: Callable[[], None] | None = None,
) -> None:
    """Write the deck (of a calculation or a workflow) off the GUI thread. On success
    ``on_written(deck)`` runs and, with
    ``report``, a message box says how to run it; a failure is shown. ``on_finished`` runs
    first in both cases (e.g. to re-enable a button)."""

    def done(deck: Path) -> None:
        log.info("Input deck written to %s", deck)
        if on_finished is not None:
            on_finished()
        if on_written is not None:
            on_written(deck)
        if report:
            QMessageBox.information(
                parent,
                "Deck exported",
                f"The input deck was written to\n{deck}\n\nRun it there with:  bash run.sh\n"
                "For Slurm, edit job.slurm (lines marked EDIT) and submit it with sbatch.",
            )

    def failed(exc: BaseException) -> None:
        if on_finished is not None:
            on_finished()
        QMessageBox.warning(parent, "Export failed", str(exc))

    def write() -> Path:
        if isinstance(calc, Workflow):
            return export_workflow_deck(
                calc, dest, run_spec=spec, config=config, overwrite=overwrite
            )
        return export_deck(calc, dest, run_spec=spec, config=config, overwrite=overwrite)

    run_in_background(
        write,
        done,
        failed,
        owner=parent,
    )


__all__ = ["ask_export_directory", "export_in_background"]
