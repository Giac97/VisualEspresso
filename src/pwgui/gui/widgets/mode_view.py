# SPDX-License-Identifier: GPL-3.0-or-later
"""A vibration in the 3D view (M6 WP3): core ``ModeAnimation`` frames, played in a loop. Tests
call :meth:`ModeView.advance` and read ``view.atoms``."""

from __future__ import annotations

import math

from PySide6.QtCore import QTimer
from PySide6.QtGui import QHideEvent, QShowEvent
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from pwgui.core.structure.modes import ModeAnimation
from pwgui.gui.viewer3d.structure_view import StructureView

FRAME_MS = 60
FRAMES_PER_PERIOD = 24


class ModeView(QWidget):
    """The animated structure with Play and the amplitude. Call :meth:`dispose` before
    discarding it. The frequency does not set the speed: every mode takes the same time."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.animation: ModeAnimation | None = None
        self.view: StructureView | None = None  # made with the first mode
        self._frame = 0
        self.play_button = QPushButton("Play", self)
        self.play_button.setCheckable(True)
        self.play_button.setAutoDefault(False)
        self.play_button.setEnabled(False)
        self.amplitude = QDoubleSpinBox(self)
        self.amplitude.setRange(0.05, 2.0)
        self.amplitude.setSingleStep(0.05)
        self.amplitude.setValue(0.3)
        self.amplitude.setSuffix(" Å")
        self.amplitude.setToolTip("Largest displacement drawn (not the physical amplitude)")
        self.note = QLabel("Choose a mode.", self)
        self.note.setProperty("role", "muted")
        self.note.setWordWrap(True)
        row = QHBoxLayout()
        row.addWidget(self.play_button)
        row.addWidget(QLabel("Amplitude", self))
        row.addWidget(self.amplitude)
        row.addWidget(self.note, 1)
        self._column = QVBoxLayout(self)
        self._column.setContentsMargins(0, 0, 0, 0)
        self._column.addLayout(row)
        self._timer = QTimer(self)
        self._timer.setInterval(FRAME_MS)
        self._timer.timeout.connect(self.advance)
        self.play_button.toggled.connect(self._on_play)
        self.amplitude.valueChanged.connect(self._draw)

    @property
    def running(self) -> bool:
        return self._timer.isActive()

    def set_mode(self, animation: ModeAnimation, note: str = "") -> None:
        """Show another mode; a running animation goes on with it. The camera stays while the
        supercell does."""
        old = self.animation
        self.animation = animation
        if not animation.commensurate:
            note += "  ·  The wave does not repeat in the cells drawn."
        elif animation.repeat != (1, 1, 1):
            note += f"  ·  {'×'.join(map(str, animation.repeat))} cells"
        self.note.setText(note)
        self.play_button.setEnabled(True)
        if self.view is None:
            self.view = StructureView(animation.atoms, self)
            self._column.addWidget(self.view, 1)
        same = old is not None and old.repeat == animation.repeat
        self._draw(reset_camera=not same)

    def advance(self) -> None:
        self._frame = (self._frame + 1) % FRAMES_PER_PERIOD
        self._draw()

    def _draw(self, _value: float = 0.0, reset_camera: bool = False) -> None:
        if self.animation is None or self.view is None:
            return
        # a real mode starts at rest (sin): the equilibrium structure is shown before Play
        phase = 2 * math.pi * self._frame / FRAMES_PER_PERIOD + math.pi / 2
        atoms = self.animation.frame(phase, self.amplitude.value())
        self.view.set_atoms(atoms, reset_camera=reset_camera)

    def _on_play(self, on: bool) -> None:
        self.play_button.setText("Stop" if on else "Play")
        if on and self.isVisible():
            self._timer.start()
        else:
            self._timer.stop()

    def hideEvent(self, event: QHideEvent) -> None:
        self._timer.stop()  # another tab is shown: nothing to draw
        super().hideEvent(event)

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        if self.play_button.isChecked():
            self._timer.start()

    def restyle(self) -> None:
        if self.view is not None:
            self.view.redraw()

    def dispose(self) -> None:
        self._timer.stop()
        self.animation = None
        if self.view is not None:
            self.view.dispose()


__all__ = ["ModeView"]
