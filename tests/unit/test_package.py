# SPDX-License-Identifier: GPL-3.0-or-later
import pytest

import pwgui
from pwgui.cli.main import main


def test_version_is_pep440_like() -> None:
    assert pwgui.__version__.count(".") >= 2


def test_cli_version(capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert pwgui.__version__ in capsys.readouterr().out


def test_core_does_not_import_qt() -> None:
    import subprocess
    import sys

    code = "import sys, pwgui.core, pwgui.cli.main; print('PySide6' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
