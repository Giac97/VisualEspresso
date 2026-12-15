# SPDX-License-Identifier: GPL-3.0-or-later
"""pw.out parser and diagnosis. The fixtures in tests/data/qe/out are real pw.x 7.5 runs
(``tools/make_pw_out_fixtures.py``); expected numbers are the Ry values printed in them, converted
with QE's constants, so a unit mistake fails here."""

import random
from pathlib import Path

import numpy as np
import pytest

from pwgui.core.qe.pw_out import (
    IonicStepDone,
    JobDone,
    MaxStepsReached,
    PwError,
    PwOutParser,
    PwProgress,
    RelaxConverged,
    ScfConverged,
    ScfIteration,
    ScfNotConverged,
    diagnose,
    parse_pw_out,
    read_pw_out,
)
from pwgui.core.run.local import RunResult
from pwgui.units import BOHR_ANG, RY_BOHR_TO_EV_ANG, RY_EV

OUT = Path(__file__).parents[2] / "data" / "qe" / "out"
FIXTURES = sorted(p.name for p in OUT.glob("*.out"))


def codes(progress: PwProgress, **kwargs) -> list[str]:
    return [d.code for d in diagnose(progress, **kwargs)]


def test_si_relax_steps() -> None:
    p = read_pw_out(OUT / "si-relax.out")
    assert p.started
    assert p.qe_version == "7.5"
    assert (p.nat, p.nks, p.nbnd) == (2, 172, 8)
    assert p.phase == "done"
    assert p.job_done
    assert p.relax == "converged"
    assert p.scf_converged is True
    assert p.error is None
    assert [s.index for s in p.steps] == [0, 1, 2, 3]
    energies_ry = [-93.45073530, -93.45183639, -93.45232621, -93.45232673]
    assert [s.energy_ev for s in p.steps] == pytest.approx([e * RY_EV for e in energies_ry])
    first, last = p.steps[0], p.steps[-1]
    assert first.scf_iterations == 4
    assert last.scf_iterations == 2
    assert first.max_force_ev_ang == pytest.approx(
        np.linalg.norm([0.02635992, 0.00219335, -0.01591143]) * RY_BOHR_TO_EV_ANG
    )
    assert last.total_force_ev_ang == pytest.approx(0.000265 * RY_BOHR_TO_EV_ANG)
    assert last.pressure_gpa == pytest.approx(1.976)  # P = 19.76 kbar
    assert last.total_magnetization is None
    assert not any(s.final_scf for s in p.steps)
    assert p.wall_time_s == pytest.approx(19.15)
    # geometry: step 0 from the header (alat units), later steps from ATOMIC_POSITIONS (crystal)
    alat = 7.2571 * BOHR_ANG
    assert first.species == ("Si", "Si")
    assert first.positions_ang[1] == pytest.approx(
        [0.3665732 * alat, 0.3535534 * alat, 0.3457415 * alat], abs=1e-6
    )
    cell = np.array(last.cell_ang)
    assert cell[0, 1] == pytest.approx(0.707107 * alat, abs=1e-5)
    frac = np.array([0.2425603667, 0.2518916081, 0.2573536319])  # "Begin final coordinates"
    assert np.allclose(last.positions_ang[1], frac @ cell, atol=1e-8)
    assert "c_bands:  1 eigenvalues not converged" in p.warnings
    assert len(p.warnings) == len(set(p.warnings)) == 2  # repeated warnings are kept once
    assert codes(p) == []


def test_si_vcrelax_cells_and_final_scf() -> None:
    p = read_pw_out(OUT / "si-vcrelax.out")
    assert p.relax == "converged"
    assert len(p.steps) == 5
    assert [s.final_scf for s in p.steps] == [False] * 4 + [True]
    assert p.steps[0].pressure_gpa == pytest.approx(-3.146)
    assert p.steps[1].pressure_gpa == pytest.approx(-1.897)
    assert p.steps[-1].energy_ev == pytest.approx(-93.45278071 * RY_EV)
    assert p.steps[1].cell_ang[0][1] == pytest.approx(2.755003121, abs=1e-9)
    # the final SCF keeps the 9-decimal CELL_PARAMETERS, not the header's 6-decimal echo
    assert p.steps[-1].cell_ang[0][1] == pytest.approx(2.734748711, abs=1e-9)
    assert p.steps[0].cell_ang[0][1] > p.steps[-1].cell_ang[0][1]  # expanded cell shrinks
    assert codes(p) == []


def test_fe_spin_magnetization() -> None:
    p = read_pw_out(OUT / "fe-spin.out")
    assert (p.nat, p.nks, p.nbnd) == (1, 56, 12)
    assert p.relax is None
    (step,) = p.steps
    assert step.energy_ev == pytest.approx(-329.26168528 * RY_EV)
    assert step.total_magnetization == pytest.approx(2.23)
    assert step.scf_iterations == 7
    assert [i.iteration for i in p.scf] == list(range(1, 8))
    assert p.scf[-1].accuracy_ev < p.scf[0].accuracy_ev
    assert p.estimated_ram_mb == pytest.approx(97.89)
    assert any("ibrav=0" in w for w in p.warnings)  # "Message from routine setup:" + next line


def test_scf_not_converged() -> None:
    p = read_pw_out(OUT / "si-scf-maxstep.out")
    assert p.scf_converged is False
    assert p.phase == "failed"
    assert p.job_done  # pw.x still prints JOB DONE
    assert p.steps == ()
    assert [i.iteration for i in p.scf] == [1, 2, 3]
    (d,) = diagnose(p)
    assert d.code == "scf.not_converged"
    assert "3 iterations" in d.message
    assert "mixing_beta" in d.suggestion
    assert not d.continue_from_last


def test_relax_max_steps() -> None:
    p = read_pw_out(OUT / "si-relax-nstep.out")
    assert p.relax == "max_steps"
    assert p.phase == "done"
    assert len(p.steps) == 2
    (d,) = diagnose(p)
    assert d.code == "relax.max_steps"
    assert d.continue_from_last
    assert "nstep" in d.suggestion


def test_setup_errors() -> None:
    bands = read_pw_out(OUT / "si-too-few-bands.out")
    assert bands.error == "setup: too few bands"
    assert bands.phase == "failed"
    assert not bands.job_done
    assert codes(bands) == ["bands.too_few"]
    pseudo = read_pw_out(OUT / "si-missing-pseudo.out")
    assert pseudo.error == "readpp: file pseudo/Si.missing.UPF not found"
    (d,) = diagnose(pseudo)
    assert d.code == "pseudo.not_found"
    assert "Si.missing.UPF" in d.message


@pytest.mark.parametrize("name", FIXTURES)
def test_chunked_feeding_gives_the_same_result(name) -> None:
    """The monitor tails a growing file: any split of the text must give the same progress."""
    text = (OUT / name).read_text()
    whole = parse_pw_out(text)
    rng = random.Random(name)
    for _ in range(3):
        parser = PwOutParser()
        events = []
        pos = 0
        while pos < len(text):
            size = rng.choice([1, 2, 7, 64, 500, 4096])
            events += parser.feed(text[pos : pos + size])
            pos += size
        events += parser.finish()
        assert parser.progress == whole
        steps = [e.step for e in events if isinstance(e, IonicStepDone)]
        assert tuple(steps) == whole.steps


def test_events_in_order() -> None:
    parser = PwOutParser()
    events = parser.feed((OUT / "si-relax.out").read_text()) + parser.finish()
    kinds = [type(e) for e in events]
    assert kinds.count(IonicStepDone) == 4
    assert kinds.count(ScfConverged) == 4
    assert kinds[-1] is JobDone
    assert kinds.index(RelaxConverged) > max(i for i, k in enumerate(kinds) if k is IonicStepDone)
    first_iteration = next(e for e in events if isinstance(e, ScfIteration))
    assert first_iteration.iteration == 1
    assert first_iteration.energy_ev == pytest.approx(-93.44804596 * RY_EV)
    assert first_iteration.accuracy_ev == pytest.approx(0.05604895 * RY_EV)


def test_live_phases() -> None:
    text = (OUT / "si-relax.out").read_text()
    parser = PwOutParser()
    assert parser.progress.phase == "setup"
    head, _, rest = text.partition("     Self-consistent Calculation\n")
    parser.feed(head + "     Self-consistent Calculation\n")
    assert parser.progress.phase == "scf"
    parser.feed(rest[: rest.index("BFGS Geometry Optimization")] + "BFGS Geometry Optimization\n")
    progress = parser.progress
    assert progress.phase == "ionic"
    assert progress.relax == "running"
    assert len(progress.steps) == 1  # the step is complete before the optimizer moves the atoms


# ------------------------------------------------------------------ synthetic snippets
ERROR = """
     Program PWSCF v.7.5 starts on  1Jan2026 at 10:00:00
     Estimated total dynamical RAM >       1.52 GB
 %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
     Error in routine {routine} (1):
     {message}
 %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
"""


@pytest.mark.parametrize(
    ("routine", "message", "code"),
    [
        ("cdiaghg", "S matrix not positive definite", "scf.cholesky"),
        (" cdiaghg ", " problems computing cholesky ", "scf.cholesky"),
        ("allocate_bec_type_acc", "cannot allocate bec%k", "run.out_of_memory"),
        ("read_namelists", 'bad line in namelist &system: "ecutwfx=30"', "run.pw_error"),
    ],
)
def test_error_diagnoses(routine, message, code) -> None:
    p = parse_pw_out(ERROR.format(routine=routine, message=message))
    assert p.error == f"{routine.strip()}: {message.strip()}"
    assert codes(p) == [code]
    if code == "run.out_of_memory":
        assert "1520 MB" in diagnose(p)[0].message


def test_error_event() -> None:
    parser = PwOutParser()
    events = parser.feed(ERROR.format(routine="setup", message="too few bands"))
    assert PwError("setup", "too few bands") in events


def test_bfgs_failed_and_time_limit() -> None:
    failed = parse_pw_out(
        "     BFGS Geometry Optimization\n\n     bfgs failed after  12 scf cycles and  10 bfgs"
        " steps, convergence not achieved\n"
    )
    assert failed.relax == "failed"
    assert failed.phase == "failed"
    (d,) = diagnose(failed)
    assert d.code == "relax.bfgs_failed"
    assert d.continue_from_last
    reset = parse_pw_out(
        "     BFGS Geometry Optimization\n"
        + ERROR.format(routine="bfgs", message="history already reset at previous step: stopping")
    )
    assert reset.relax == "failed"
    assert "relax.bfgs_failed" in codes(reset)
    timed = parse_pw_out("     Maximum CPU time exceeded\n")
    assert timed.time_limit
    assert codes(timed) == ["run.time_limit"]


def test_md_max_steps_is_not_a_relax_failure() -> None:
    p = parse_pw_out("     The maximum number of steps has been reached.\n\n   JOB DONE.\n")
    assert p.relax is None
    assert p.phase == "done"
    assert codes(p) == []
    parser = PwOutParser()
    assert MaxStepsReached() in parser.feed("     The maximum number of steps has been reached.\n")


def test_cards_in_other_units() -> None:
    text = """
     number of atoms/cell      =            1
     lattice parameter (alat)  =      10.0000  a.u.
     Self-consistent Calculation
!    total energy              =     -10.00000000 Ry
     convergence has been achieved in   3 iterations

CELL_PARAMETERS (alat= 10.00000000)
   1.000000000   0.000000000   0.000000000
   0.000000000   1.000000000   0.000000000
   0.000000000   0.000000000   1.000000000

ATOMIC_POSITIONS (bohr)
H             1.0000000000        0.0000000000        0.0000000000

     Self-consistent Calculation
!    total energy              =     -10.10000000 Ry
"""
    p = parse_pw_out(text)
    assert len(p.steps) == 2
    assert p.steps[1].cell_ang[0][0] == pytest.approx(10 * BOHR_ANG)
    assert p.steps[1].positions_ang[0][0] == pytest.approx(BOHR_ANG)
    assert p.steps[1].species == ("H",)
    assert p.steps[0].positions_ang is None  # no header positions in this snippet


def _run(tmp_path, status="failed", returncode=1, stderr="", crash=None) -> RunResult:
    err = tmp_path / "pw.err"
    err.write_text(stderr)
    return RunResult(
        status=status,
        returncode=returncode,
        workdir=tmp_path,
        command=("mpirun", "-np", "2", "pw.x"),
        elapsed_s=1.0,
        stdout_path=tmp_path / "pw.out",
        stderr_path=err,
        xml_path=None,
        crash_message=crash,
    )


def test_launcher_failure(tmp_path) -> None:
    stderr = (
        "--------------------------------------------------------------------------\n"
        "prterun was unable to find an underlying prterun to use.\n"
    )
    run = _run(tmp_path, stderr=stderr)
    (d,) = diagnose(PwProgress(), run)
    assert d.code == "run.launcher"
    assert "unable to find an underlying prterun" in d.message
    assert "qe.mpirun" in d.suggestion
    # an MPI_ABORT after a pw.x error mentions prterun too, but pw.x had started: not the launcher
    started = parse_pw_out(ERROR.format(routine="setup", message="too few bands"))
    abort = "prterun has exited due to process rank 0 with PID 0 on node x calling abort\n"
    assert codes(started, run=_run(tmp_path, stderr=abort)) == ["bands.too_few"]


def test_killed_run_is_out_of_memory(tmp_path) -> None:
    p = parse_pw_out("     Program PWSCF v.7.5 starts on  1Jan2026 at 10:00:00\n")
    assert codes(p, run=_run(tmp_path, returncode=-9)) == ["run.out_of_memory"]
    killed = "mpirun noticed that process rank 1 exited on signal 9 (Killed).\n"
    assert codes(p, run=_run(tmp_path, returncode=137, stderr=killed)) == ["run.out_of_memory"]


def test_crash_file_and_incomplete_runs(tmp_path) -> None:
    empty = PwProgress(started=True)
    crash = "Error in routine readpp (1): file pseudo/X.UPF not found"
    assert codes(empty, run=_run(tmp_path, crash=crash)) == ["pseudo.not_found"]
    assert codes(empty, run=_run(tmp_path)) == ["run.incomplete"]
    assert codes(empty, run=_run(tmp_path, status="cancelled")) == []
    assert codes(empty, run=_run(tmp_path, status="timeout")) == ["run.time_limit"]
    assert codes(empty, run=_run(tmp_path, status="done", returncode=0)) == []


def test_missing_file_is_empty_progress(tmp_path) -> None:
    p = read_pw_out(tmp_path / "pw.out")
    assert p == PwProgress()
    assert p.last_step is None


def test_not_converged_event() -> None:
    parser = PwOutParser()
    events = parser.feed((OUT / "si-scf-maxstep.out").read_text())
    assert ScfNotConverged(3) in events


def test_interrupted_run(tmp_path) -> None:
    """The supervisor of a detached run stopped before pw.x finished (M1 WP3)."""
    started = PwProgress(started=True)
    assert codes(started, run=_run(tmp_path, status="interrupted", returncode=None)) == [
        "run.interrupted"
    ]
    assert codes(started, run=_run(tmp_path)) == ["run.incomplete"]  # failed, not interrupted
    text = (OUT / "si-relax.out").read_text()
    half = text[: text.index("End of BFGS Geometry Optimization")]
    half = half[: half.rindex("number of bfgs steps")]
    (diag,) = diagnose(parse_pw_out(half), _run(tmp_path, status="interrupted", returncode=None))
    assert diag.code == "run.interrupted"
    assert diag.continue_from_last
    (diag,) = diagnose(started, _run(tmp_path, status="interrupted", returncode=None))
    assert not diag.continue_from_last
