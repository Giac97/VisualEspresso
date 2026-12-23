# SPDX-License-Identifier: GPL-3.0-or-later
"""How far running steps got (M6 WP10), from real outputs of QE 7.5, Wannier90 and Yambo 5.3."""

from pathlib import Path

import pytest

from pwgui.core.qe.progress import (
    HubbardParser,
    KPointParser,
    LanczosParser,
    StepProgress,
    TimeLeft,
    line_level,
    step_parser,
    time_left_text,
)

OUT = Path(__file__).parents[2] / "data" / "qe" / "out"


def follow(parser, *paths: Path) -> list[StepProgress]:
    """Every different progress while the files are read."""
    seen: list[StepProgress] = []
    for path in paths:
        for line in path.read_text().splitlines():
            parser.feed(line)
            if not seen or parser.progress() != seen[-1]:
                seen.append(parser.progress())
    return seen


def test_kpoints_of_a_band_run() -> None:
    parser = KPointParser()
    for line in (
        "     Band Structure Calculation",
        "     Computing kpt #:     3  of     5 on this pool",
    ):
        parser.feed(line)
    assert parser.progress() == StepProgress("k-point 3 of 5", fraction=0.4)
    parser.feed("     End of band structure calculation")
    assert parser.progress() == StepProgress()


def test_an_scf_with_high_verbosity_says_nothing() -> None:
    """It prints the same lines, again in every iteration."""
    parser = KPointParser()
    parser.feed("     Self-consistent Calculation")
    parser.feed("     Computing kpt #:     3  of     5")
    assert parser.progress() == StepProgress()


def test_phonons(post_run) -> None:
    ph = post_run("si-phonons") / "ph"
    (ph / "ph.in").write_text("&INPUTPH\n  tr2_ph = 1.0d-14\n/\n")
    seen = follow(step_parser("ph.x", ph), ph / "ph.out")
    fractions = [p.fraction for p in seen if p.fraction is not None]
    assert fractions == sorted(fractions)
    assert 0.8 < fractions[-1] < 1
    (residue,) = seen[-1].series
    assert residue.threshold == 1e-14
    assert residue.log
    assert residue.y[-1] < 1e-14 < residue.y[-2]  # converged below it
    assert list(residue.x) == list(range(1, len(residue.x) + 1))  # this representation only


def test_epw_coupling(post_run) -> None:
    epw = post_run("si-mobility") / "epw"
    (epw / "epw.in").write_text("&inputepw\n nq1 = 2\n nq2 = 2\n nq3 = 2\n/\n")
    seen = follow(step_parser("epw.x", epw), epw / "epw.out")
    texts = [p.text for p in seen]
    assert "projections, k-point 16 of 16" in texts
    assert "overlaps, k-point 1 of 16" in texts
    last = next(p for p in reversed(seen) if p.stage == "coupling")
    assert (last.text, last.fraction) == ("coupling, q-point 8 of 8", 7 / 8)
    seen = follow(step_parser("epw.x", epw), epw / "pwgui.wout")
    (spread,) = seen[-1].series
    assert spread.name == "spread"
    assert spread.y[-1] == pytest.approx(12.3599, abs=1e-3)
    assert next(p.text for p in seen if p.text) == "disentanglement, iteration 1"


def test_epw_coupling_without_the_input(post_run) -> None:
    epw = post_run("si-mobility") / "epw"
    seen = follow(step_parser("epw.x"), epw / "epw.out")
    last = next(p for p in reversed(seen) if p.stage == "coupling")
    assert (last.text, last.fraction) == ("coupling, q-point 8", None)


def test_epw_mobility(post_run) -> None:
    out = post_run("si-mobility") / "mob_electrons" / "epw.out"
    seen = follow(step_parser("epw.x"), out)
    assert "scattering, 58 fine q-points" in [p.text for p in seen]
    mobility, change = seen[-1].series
    assert mobility.title == "Mobility at 300 K"  # the first of the run's temperatures
    assert mobility.x[0] == 0  # the relaxation time approximation
    assert mobility.y[0] == pytest.approx(1392.5)
    assert mobility.y[-1] == pytest.approx(1267.43)
    assert change.y[0] > change.y[-1]
    assert seen[-1].text.endswith("1267 cm²/Vs at 300 K")


def test_epw_in_a_magnetic_field(post_run) -> None:
    """EPW solves the equation once more: the plots start again with it."""
    lines = (post_run("si-mobility") / "mob_electrons" / "epw.out").read_text().splitlines()
    parser = step_parser("epw.x")
    for line in lines:
        parser.feed(line)
    before = parser.progress()
    assert "magnetic" not in before.text
    start = next(
        i for i, line in enumerate(lines) if line.split()[:3] == ["Iteration", "number:", "1"]
    )
    again = lines[
        start : next(i for i, x in enumerate(lines) if x.split()[-2:] == ["Max", "error"]) + 1
    ]
    for line in again:
        parser.feed(line)
    after = parser.progress()
    assert after.text.startswith("Boltzmann equation, iteration 1 with a magnetic field")
    assert after.series[0].x == (1,)


def test_epw_fine_points() -> None:
    parser = step_parser("epw.x")
    parser.feed("     Progression iq (fine) =        500/       860")
    progress = parser.progress()
    assert progress.text == "scattering, fine q-point 500 of 860"
    assert progress.fraction == pytest.approx(500 / 860)


def test_wannier90(post_run) -> None:
    seen = follow(step_parser("wannier90.x"), post_run("si-wannier") / "w90" / "pwgui.wout")
    (spread,) = seen[-1].series
    assert spread.y[0] == pytest.approx(6.47739, abs=1e-4)
    assert spread.y[-1] == pytest.approx(6.44001, abs=1e-4)
    assert seen[-1].fraction is None  # it stops when converged


def test_neb(post_run) -> None:
    seen = follow(step_parser("neb.x"), post_run("h3-neb") / "neb" / "neb.out")
    barrier, error = seen[-1].series
    assert barrier.y[-1] == pytest.approx(0.153813)
    assert error.threshold == 0.1
    assert error.y[-1] < 0.1


def test_yambo() -> None:
    seen = follow(step_parser("yambo"), OUT / "yambo-gw.log")
    assert "Dynamic Dielectric Matrix (PPA)" in [p.text for p in seen]
    partial = [p for p in seen if p.fraction and p.stage == "G0W0 (W PPA)"]
    assert partial[0].text == "G0W0 (W PPA), 12 %"
    assert partial[0].fraction == 0.12
    assert partial[0].remaining_s == 2 * 60 + 17 - 17  # 17s(E) 02m-17s(X)


def test_lanczos(post_run) -> None:
    out = post_run("ch4-tddfpt") / "tdlanczos" / "turbo_lanczos.out"
    seen = follow(step_parser("turbo_lanczos.x"), out)
    assert seen[-1].text == "Lanczos iteration 60 of 60, polarization 3 of 3"
    fractions = [p.fraction for p in seen if p.fraction is not None]
    assert fractions == sorted(fractions)
    parser = LanczosParser(1)
    parser.feed("     Lanczos iteration:      7   Pol:1")
    assert parser.progress().text == "Lanczos iteration 7"


def test_hubbard() -> None:
    """The formats of HP/src (QE 7.5)."""
    parser = HubbardParser()
    for line in (
        "     List of  2 atoms which will be perturbed (one at a time):",
        "                          PERTURBED ATOM #    2",
        "     The grid of q-points ( 2, 2, 2)  (  4 q-points ) :",
        "     Calculation for q #   3 = (   0.0000000   0.0000000   0.5000000 )",
        "      atom #  2   q point #   3   iter #   5",
    ):
        parser.feed(line)
    assert parser.progress().text == "atom 2, q-point 3 of 4, iteration 5"
    assert parser.progress().fraction == pytest.approx(0.25)


def test_quick_programs_have_no_parser() -> None:
    assert step_parser("q2r.x") is None


# ---------------------------------------------------------------------- time left
def at(fraction: float, stage: str = "") -> StepProgress:
    return StepProgress("x", stage, fraction)


def test_time_left_from_the_rate() -> None:
    left = TimeLeft()
    assert left.update(at(0.0), 100.0) is None
    assert left.update(at(0.02), 150.0) is None  # too little done
    assert left.update(at(0.2), 200.0) == pytest.approx(400)
    assert left.update(at(0.2), 250.0) == pytest.approx(350)  # counts down meanwhile
    assert left.update(at(0.2), 700.0) is None  # this piece takes longer: no guess


def test_no_time_left_after_a_few_seconds() -> None:
    left = TimeLeft()
    left.update(at(0.0), 0.0)
    assert left.update(at(0.5), 3.0) is None


def test_a_new_stage_starts_anew() -> None:
    left = TimeLeft()
    left.update(at(0.0, "a"), 0.0)
    assert left.update(at(0.5, "a"), 50.0) == pytest.approx(50)
    assert left.update(at(0.0, "b"), 60.0) is None
    assert left.update(at(0.5, "b"), 260.0) == pytest.approx(200)


def test_a_step_watched_from_its_middle() -> None:
    assert TimeLeft(started=0.0).update(at(0.5), 100.0) == pytest.approx(100)
    assert TimeLeft().update(at(0.5), 100.0) is None  # resumed: it did not begin at 0


def test_the_programs_own_estimate() -> None:
    left = TimeLeft()
    progress = StepProgress("x", "G0W0", 0.4, remaining_s=35.0)
    assert left.update(progress, 10.0) == 35.0
    assert left.update(progress, 20.0) == 25.0
    assert left.update(progress, 50.0) is None


@pytest.mark.parametrize(
    ("seconds", "text"),
    [
        (None, ""),
        (20, "less than a minute left"),
        (740, "about 12 min left"),
        (7200, "about 2 h left"),
    ],
)
def test_time_left_text(seconds, text) -> None:
    assert time_left_text(seconds) == text
    if text:
        assert time_left_text(seconds, "coupling") == text + " in this part"


@pytest.mark.parametrize(
    ("line", "level"),
    [
        (" <26s> P1: [WARNING] Response block size in GW reduced", "warning"),
        ("     Warning: card &IONS ignored", "warning"),
        (" [ERROR] STOP signal received", "error"),
        ("     Error in routine cdiaghg (12):", "error"),
        ("     convergence NOT achieved after 100 iterations: stopping", "error"),
        ("     estimated scf accuracy    <       0.00000001 Ry", None),
        ("     Forces acting on atoms (cartesian axes, Ry/au):", None),
    ],
)
def test_line_level(line, level) -> None:
    assert line_level(line) == level


def test_epw_eliashberg(post_run) -> None:
    steps = post_run("al-supercond")
    for name, text in (
        ("a2f", "&inputepw\n  eliashberg = .true.\n/\n"),
        ("gap", "&inputepw\n  eliashberg = .true.\n  wscut = 0.4\n  nstemp = 2\n/\n"),
    ):
        (steps / name / "epw.in").write_text(text)
    seen = follow(step_parser("epw.x", steps / "a2f"), steps / "a2f" / "epw.out")
    assert any(p.text.startswith("Eliashberg function, fine q-point") for p in seen)
    last = follow(step_parser("epw.x", steps / "tc"), steps / "tc" / "epw.out")[-1]
    assert last.text.startswith("linearized Eliashberg equation: eigenvalue 0.")
    assert len(last.series[0].x) == 16
    seen = follow(step_parser("epw.x", steps / "gap"), steps / "gap" / "epw.out")
    assert any("at 1.5 K, iteration 5: gap" in p.text for p in seen)
    assert "(2 of 2 temperatures)" in seen[-1].text
    assert seen[-1].fraction is None  # each temperature takes longer than the one before
    iterations, gaps = seen[-1].series
    assert iterations.name == "gap"
    assert gaps.x == (1.5, 2.5)
