# SPDX-License-Identifier: GPL-3.0-or-later
"""The ssh askpass dialog and helper (M4 WP1)."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from PySide6.QtWidgets import QDialog, QLineEdit

from pwgui.gui import askpass


@pytest.mark.parametrize(
    ("prompt", "secret"),
    [
        ("user@host's password: ", True),
        ("Enter passphrase for key '/home/u/.ssh/id_ed25519': ", True),
        ("Verification code: ", True),
        ("One-time password (OTP): ", True),
        ("Enter PIN: ", True),
        (
            "The authenticity of host 'host' can't be established.\n"
            "ED25519 key fingerprint is SHA256:abc.\n"
            "Are you sure you want to continue connecting (yes/no)?",
            False,
        ),
        ("Please type 'yes', 'no' or the fingerprint: ", False),
    ],
)
def test_is_secret_prompt(prompt: str, secret: bool) -> None:
    assert askpass.is_secret_prompt(prompt) is secret


def test_dialog_echo_mode(qtbot) -> None:
    secret = askpass.AskpassDialog("user@host's password: ")
    qtbot.addWidget(secret)
    assert secret.answer_edit.echoMode() == QLineEdit.EchoMode.Password
    visible = askpass.AskpassDialog("Continue connecting (yes/no)?")
    qtbot.addWidget(visible)
    assert visible.answer_edit.echoMode() == QLineEdit.EchoMode.Normal


def test_main_prints_answer(qapp, monkeypatch, capsys) -> None:
    class FakeDialog:
        def __init__(self, prompt, parent=None):
            self.prompt = prompt

        def exec(self):
            return QDialog.DialogCode.Accepted

        def text(self):
            return f"answer to {self.prompt}"

        def deleteLater(self):
            pass

    monkeypatch.setattr(askpass, "AskpassDialog", FakeDialog)
    assert askpass.main(["Password: "]) == 0
    assert capsys.readouterr().out == "answer to Password: \n"


def test_main_cancel(qapp, monkeypatch) -> None:
    class FakeDialog:
        def __init__(self, prompt, parent=None):
            pass

        def exec(self):
            return QDialog.DialogCode.Rejected

        def text(self):
            return "never printed"

        def deleteLater(self):
            pass

    monkeypatch.setattr(askpass, "AskpassDialog", FakeDialog)
    assert askpass.main(["Password: "]) == 1


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell script")
def test_askpass_command_is_one_program(monkeypatch, tmp_path) -> None:
    """ssh executes SSH_ASKPASS as a path: a command line fails with "No such file"."""
    path = Path(askpass.askpass_command())
    assert path.is_file()
    assert os.access(path, os.X_OK)
    assert path.stat().st_mode & 0o077 == 0
    assert askpass.askpass_command() == str(path)
    # it hands ssh's prompt on to this Python's helper as one argument
    fake = tmp_path / "with space" / "python"
    fake.parent.mkdir()
    fake.write_text('#!/bin/sh\nprintf "%s|" "$@"\n')
    fake.chmod(0o755)
    monkeypatch.setattr(sys, "executable", str(fake))
    done = subprocess.run(
        [askpass.askpass_command(), "Password for me: "], capture_output=True, text=True, check=True
    )
    assert done.stdout == "-m|pwgui.gui.askpass|Password for me: |"
