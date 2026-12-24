# SPDX-License-Identifier: GPL-3.0-or-later
"""``pwgui report``: the system information and the last crash, to send with a question (M8 WP5)."""

from __future__ import annotations

import argparse
from typing import Any

from pwgui.core.qe.version import detect_qe_version
from pwgui.core.report import config_or_none, default_log_dir, problem_report


def add_parser(sub: Any) -> None:
    sub.add_parser(
        "report",
        help="print versions of PWGui and its parts, and the last crash if there was one",
        description="Prints only: nothing is sent. The home directory, user and computer names "
        "are replaced in the crash report. The log is in the 'logs' folder of PWGui's cache.",
    )


def run(args: argparse.Namespace) -> int:
    config = config_or_none()
    exe = config.find_executable("pw.x") if config else None
    version = detect_qe_version(exe) if exe else None
    qe = version.describe() if version else "pw.x found, but it prints no version" if exe else None
    print(problem_report(default_log_dir(), config, qe or "pw.x not found"), end="")
    return 0
