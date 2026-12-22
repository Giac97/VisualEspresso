# SPDX-License-Identifier: GPL-3.0-or-later
"""The ssh askpass helper (M4 WP1): a small dialog run by ssh as its own process.

OpenSSH runs the program named by ``SSH_ASKPASS`` when it needs a password, a key passphrase,
a one-time verification code or an answer to a host-key question. PWGui points ssh at::

    SSH_ASKPASS=<python> -m pwgui.gui.askpass
    SSH_ASKPASS_REQUIRE=force

The dialog shows ssh's prompt text verbatim and turns echo off when the prompt asks for a
secret. The answer goes to stdout; nothing is stored by PWGui.
"""

from __future__ import annotations

import shlex
import sys
from collections.abc import Sequence

from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QLabel,
    QLineEdit,
    QVBoxLayout,
    QWidget,
)

#: words that mark a prompt as asking for a secret rather than a yes/no answer
_SECRET_MARKERS = (
    "password",
    "passphrase",
    "verification code",
    "verification",
    "passcode",
    "one-time",
    "one time",
    "otp",
    "token",
    "pin",
)


def is_secret_prompt(prompt: str) -> bool:
    """Should the answer be hidden? Host-key yes/no questions stay visible."""
    lowered = prompt.lower()
    if "yes/no" in lowered or "fingerprint" in lowered or "continue connecting" in lowered:
        return False
    return any(marker in lowered for marker in _SECRET_MARKERS)


def askpass_command() -> str:
    """The ``SSH_ASKPASS`` value for this interpreter."""
    return shlex.join([sys.executable, "-m", "pwgui.gui.askpass"])


class AskpassDialog(QDialog):
    """One ssh prompt: the prompt text, an answer field and OK/Cancel."""

    def __init__(self, prompt: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("SSH login")
        layout = QVBoxLayout(self)
        text = QLabel(prompt)
        text.setWordWrap(True)
        layout.addWidget(text)
        self.answer_edit = QLineEdit()
        self.answer_edit.setEchoMode(
            QLineEdit.EchoMode.Password if is_secret_prompt(prompt) else QLineEdit.EchoMode.Normal
        )
        layout.addWidget(self.answer_edit)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.answer_edit.setFocus()

    def text(self) -> str:
        return self.answer_edit.text()


def main(argv: Sequence[str] | None = None) -> int:
    """Show the dialog for ssh's prompt (``argv[0]``); print the answer on OK."""
    args = list(sys.argv[1:] if argv is None else argv)
    prompt = args[0] if args else "Password:"
    app = QApplication.instance()
    if app is None:
        app = QApplication([sys.argv[0]])
    dialog = AskpassDialog(prompt)
    try:
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return 1
        sys.stdout.write(dialog.text() + "\n")
        sys.stdout.flush()
        return 0
    finally:
        dialog.deleteLater()
        app.processEvents()


if __name__ == "__main__":
    raise SystemExit(main())
