# SPDX-License-Identifier: GPL-3.0-or-later
"""The files programs report their progress to beside their output (M6 WP10)."""

import json
import os

from pwgui.core.run.local import OutputTail
from pwgui.core.run.workflow import WorkflowJob


def job(tmp_path, program: str, step: str) -> WorkflowJob:
    entry = {"state": "running", "program": program, "kind": "x", "started": 1.0}
    record = {"kind": "workflow", "order": [step], "current": step, "steps": {step: entry}}
    (tmp_path / "job.json").write_text(json.dumps(record))
    (tmp_path / "steps" / step).mkdir(parents=True)
    return WorkflowJob(tmp_path)


def test_yambos_first_process_speaks(tmp_path) -> None:
    run = job(tmp_path, "yambo", "gw")
    assert run.live_log("gw") is None
    assert run.read_step_log("gw") == []
    logs = tmp_path / "steps" / "gw" / "LOG"
    logs.mkdir()
    for n in (1, 2, 12):
        (logs / f"l-qp_CPU_{n}").write_text(f" <---> P{n}: [02] CORE Variables Setup\n")
    assert run.read_step_log("gw") == [" <---> P1: [02] CORE Variables Setup"]
    with (logs / "l-qp_CPU_1").open("a") as f:
        f.write(" <05s> P1: [06] Dynamic Dielectric Matrix (PPA)\n")
        f.write(" <09s> P1: Xo@q[1] |####      | [040%] 04s(E) 10s(X)\n")
    assert len(run.read_step_log("gw")) == 2  # only what is new
    assert run.progress_text() == (
        "Dynamic Dielectric Matrix (PPA): Xo@q[1], 40 %, less than a minute left in this part"
    )


def test_a_resumed_yambo_writes_another_log(tmp_path) -> None:
    from pwgui.core.qe.gw import error_message

    run = job(tmp_path, "yambo", "gw")
    logs = tmp_path / "steps" / "gw" / "LOG"
    logs.mkdir()
    for name, age in (("l-qp_CPU_1", 100.0), ("l-qp_CPU_1_01", 200.0), ("l-qp_CPU_12", 300.0)):
        (logs / name).write_text(f" <---> P1: [ERROR] {name}\n")
        os.utime(logs / name, (age, age))
    assert run.read_step_log("gw") == [" <---> P1: [ERROR] l-qp_CPU_1_01"]
    assert error_message(tmp_path / "steps" / "gw") == "l-qp_CPU_1_01"


def test_a_serial_run_and_programs_without_a_log(tmp_path) -> None:
    run = job(tmp_path, "yambo", "yinit")
    (tmp_path / "steps" / "yinit" / "l_setup").write_text("x\n")
    assert run.read_step_log("yinit") == ["x"]
    other = job(tmp_path / "b", "ph.x", "ph") if (tmp_path / "b").mkdir() is None else run
    (tmp_path / "b" / "steps" / "ph" / "l_setup").write_text("x\n")
    assert other.live_log("ph") is None


def test_the_newest_log_counts(tmp_path) -> None:
    run = job(tmp_path, "wannier90.x", "w90")
    for name, age in (("old.wout", 100.0), ("pwgui.wout", 200.0)):
        path = tmp_path / "steps" / "w90" / name
        path.write_text(name + "\n")
        os.utime(path, (age, age))
    assert run.read_step_log("w90") == ["pwgui.wout"]


def test_a_file_written_anew_is_read_from_its_start(tmp_path) -> None:
    path = tmp_path / "x.wout"
    path.write_text("a long first version\n")
    tail = OutputTail(path)
    assert tail.read() == ["a long first version"]
    path.write_text("second\n")
    assert tail.read() == ["second"]
