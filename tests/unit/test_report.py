# SPDX-License-Identifier: GPL-3.0-or-later
"""Crash reports without a GUI (M8 WP5)."""

import getpass
import logging
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from pwgui import __version__
from pwgui.cli.main import main
from pwgui.config import Config
from pwgui.core import report
from pwgui.core.remote.profiles import ClusterProfile
from pwgui.core.report import Privacy, SessionTrace

NOBODY = Privacy()
PRIVACY = Privacy(homes=("/home/ana",), users=("Ana Bell", "ana"), hosts=("ws7.uni.edu", "ws7"))


@pytest.fixture
def log_dir() -> Path:
    return report.default_log_dir()


def crash_hard(log_dir: Path, body: str) -> int:
    """A process that records its faults in ``log_dir`` and then runs ``body``."""
    code = (
        "import os, faulthandler\nfrom pathlib import Path\n"
        "from pwgui.core.report import SessionTrace\n"
        f"trace = SessionTrace.start(Path({str(log_dir)!r}), (('PWGui', 'old version'),))\n{body}\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, check=False)
    return result.returncode


@pytest.mark.parametrize(
    ("text", "clean"),
    [
        ('File "/home/ana/a.py"', 'File "~/a.py"'),
        ("/home/ana", "~"),
        ("/home/anabel/x", "/home/<user>/x"),  # another home, not "~bel"
        ("/scratch/ana/run_ana_2", "/scratch/<user>/run_<user>_2"),
        ("ssh ana@WS7.uni.edu, ws7:", "ssh <user>@<computer>, <computer>:"),
        ("by ana bell", "by <user>"),
    ],
)
def test_names_and_paths_are_replaced(text, clean) -> None:
    assert PRIVACY.clean(text) == clean
    assert PRIVACY.clean(clean) == clean


@pytest.mark.parametrize("text", ["band analysis", "banana", "https://a.org/home/x", "ws70"])
def test_other_words_stay(text) -> None:
    assert PRIVACY.clean(text) == text


def test_this_computers_names_are_known(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "kim"))
    config = Config().with_cluster(ClusterProfile(name="c", host="kimremote@login.site.org"))
    clean = Privacy.of_this_computer(config).clean
    assert clean(f"{tmp_path}/kim/x") == "~/x"
    assert clean(f"[{getpass.getuser()}] [{socket.gethostname()}]").count("<") == 2
    assert clean("kimremote on login.site.org") == "<user> on <computer>"


def test_a_report_holds_versions_traceback_and_log() -> None:
    try:
        raise ValueError("cannot read /home/ana/si.cif\nsecond line")
    except ValueError as exc:
        details = report.exception_details(type(exc), exc, exc.__traceback__)
        summary = report.exception_summary(exc)
    crash = report.build_report(
        summary, details, report.system_info("7.6"), ["opened /home/ana/p.pwgui"], PRIVACY
    )
    assert crash.summary == "ValueError: cannot read ~/si.cif"
    for part in (__version__, "7.6", "PySide6", "vtk", "Traceback", "opened ~/p.pwgui"):
        assert part in crash.text
    assert "/home/ana" not in crash.text


def test_only_the_newest_reports_are_kept(log_dir) -> None:
    for i in range(report.MAX_REPORTS + 3):
        crash = report.save_report(report.CrashReport("s", f"report {i}"), log_dir)
    assert len(list((log_dir / "crashes").iterdir())) == report.MAX_REPORTS
    assert crash.path is not None
    assert report.last_crash(log_dir, NOBODY) == f"report {report.MAX_REPORTS + 2}"


def test_no_place_for_logs_is_not_fatal(tmp_path, caplog) -> None:
    blocked = tmp_path / "file"
    blocked.write_text("")
    assert report.open_log_file(blocked) is None
    assert SessionTrace.start(blocked, ()) is None
    assert report.save_report(report.CrashReport("s", "t"), blocked).path is None
    assert report.take_hard_crash(blocked, NOBODY) is None


def test_the_log_rotates_and_its_tail_spans_files(log_dir, monkeypatch) -> None:
    monkeypatch.setattr(report, "MAX_LOG_BYTES", 2000)
    handler = report.open_log_file(log_dir)
    assert handler is not None
    logger = logging.Logger("rotation")
    logger.addHandler(handler)
    for i in range(200):
        logger.info("line %d", i)
    handler.close()
    files = sorted(p.name for p in log_dir.iterdir())
    assert files == ["pwgui.log", "pwgui.log.1", "pwgui.log.2", "pwgui.log.3"]
    tail = report.log_tail(log_dir, 30)
    assert [line.rsplit(" ", 1)[1] for line in tail] == [str(i) for i in range(170, 200)]


def test_a_hard_crash_is_reported_once(log_dir) -> None:
    log_dir.mkdir(parents=True)
    (log_dir / "pwgui.log").write_text("the last thing it did\n")
    assert crash_hard(log_dir, "faulthandler._sigsegv()") != 0
    seen = report.last_crash(log_dir, NOBODY)  # reading does not use it up
    crash = report.take_hard_crash(log_dir, NOBODY)
    assert crash is not None
    assert crash.path is not None
    assert crash.text == seen
    assert crash.summary == "Fatal Python error: Segmentation fault"
    assert "old version" in crash.text  # the version that crashed, not this one
    assert "the last thing it did" in crash.text
    assert report.take_hard_crash(log_dir, NOBODY) is None
    assert list(log_dir.glob("*.trace")) == []
    assert report.last_crash(log_dir, NOBODY) == crash.text


@pytest.mark.parametrize("end", ["trace.close()", "os.kill(os.getpid(), 9)", "os._exit(0)"])
def test_other_ends_are_no_crash(log_dir, end) -> None:
    crash_hard(log_dir, end)
    assert report.take_hard_crash(log_dir, NOBODY) is None
    assert list(log_dir.glob("*.trace")) == []


def test_a_running_session_is_left_alone(log_dir) -> None:
    import faulthandler

    was_on = faulthandler.is_enabled()
    trace = SessionTrace.start(log_dir, ())
    assert trace is not None
    try:
        with trace.path.open("a") as f:
            f.write("Fatal Python error\n")
        assert report.take_hard_crash(log_dir, NOBODY) is None
        assert trace.path.exists()
    finally:
        trace.close()
        if was_on:  # pytest's own
            faulthandler.enable(sys.__stderr__)
    assert not trace.path.exists()


def test_cli_report(capsys, log_dir, tmp_path, monkeypatch) -> None:
    assert main(["report"]) == 0
    out = capsys.readouterr().out
    assert __version__ in out
    assert "None on record." in out
    pw = tmp_path / "pw.x"
    pw.write_text("#!/bin/sh\necho '     Program PWSCF v.7.6 starts on 1Jan2027'\n")
    pw.chmod(0o755)
    monkeypatch.setenv("PWGUI_QE_BIN_DIR", str(tmp_path))
    report.save_report(report.CrashReport("s", "the crash text"), log_dir)
    assert main(["report"]) == 0
    out = capsys.readouterr().out
    assert "the crash text" in out
    assert "PWSCF 7.6" in out


def test_cli_report_with_a_broken_configuration(capsys, isolated_config, log_dir) -> None:
    isolated_config.write_text("[qe\n")
    assert main(["report"]) == 0
    assert __version__ in capsys.readouterr().out
    assert not log_dir.exists()  # printing leaves nothing behind
    assert os.listdir(isolated_config.parent) == ["config.toml"]
