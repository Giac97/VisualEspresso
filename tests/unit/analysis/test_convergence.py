# SPDX-License-Identifier: GPL-3.0-or-later
"""Convergence scans (M5 WP2): deltas from the best-converged run and the suggested value."""

import math

import pytest

from pwgui.core.analysis.convergence import THRESHOLDS, ScanPoint, analyze_scan

NORMAL = THRESHOLDS["normal"]


def ecut_points(energies, pressures=None, forces=None):
    pressures = pressures or [0.0] * len(energies)
    forces = forces or [None] * len(energies)
    return [
        ScanPoint(f"e{v}", v, f"{v} Ry", e, p, f)
        for v, e, p, f in zip((20, 30, 40, 50, 60), energies, pressures, forces, strict=True)
    ]


def test_thresholds_follow_decision_d6() -> None:
    assert [THRESHOLDS[k].energy_mev_per_atom for k in ("low", "normal", "high", "accurate")] == [
        5,
        1,
        0.5,
        0.1,
    ]
    assert THRESHOLDS["normal"].pressure_gpa == 0.5
    assert THRESHOLDS["normal"].force_mev_ang == 10


def test_suggests_the_cheapest_converged_cutoff() -> None:
    # energy per atom approaching -10 eV: 20 Ry is 50 meV off, 30 Ry 3 meV, 40 Ry 0.5 meV
    result = analyze_scan("ecutwfc", ecut_points([-9.95, -9.997, -9.9995, -9.9999, -10.0]), NORMAL)
    assert result.reference.value == 60
    assert result.converged
    assert result.suggested.value == 40
    assert [round(d.energy_mev_per_atom, 1) for d in result.deltas] == [50.0, 3.0, 0.5, 0.1, 0.0]
    assert "Suggested: ecutwfc 40 Ry" in result.message


def test_a_lucky_point_below_a_moving_one_is_not_suggested() -> None:
    # 20 Ry happens to land within 1 meV, but 30 Ry is 3 meV off: 40 Ry is suggested
    result = analyze_scan(
        "ecutwfc", ecut_points([-9.9995, -9.997, -9.9995, -9.9999, -10.0]), NORMAL
    )
    assert result.suggested.value == 40


def test_pressure_counts() -> None:
    energies = [-10.0] * 5
    result = analyze_scan(
        "ecutwfc", ecut_points(energies, pressures=[3.0, 1.0, 0.2, 0.1, 0.0]), NORMAL
    )
    assert result.suggested.value == 40  # 30 Ry is 1 GPa off (> 0.5)


def test_forces_count_only_when_some_are_not_zero() -> None:
    energies = [-10.0] * 5
    zeros = analyze_scan("ecutwfc", ecut_points(energies, forces=[0.0] * 5), NORMAL)
    assert zeros.suggested.value == 20
    assert all(d.force_mev_ang is None for d in zeros.deltas)
    moving = analyze_scan(
        "ecutwfc", ecut_points(energies, forces=[0.30, 0.25, 0.205, 0.201, 0.2]), NORMAL
    )
    assert moving.suggested.value == 40  # 30 Ry: 50 meV/Å off


def test_force_noise_below_the_threshold_is_ignored() -> None:
    # pw.x Si: about 2 meV/Å of SCF noise on a symmetric structure, 0.004 meV/Å on the others
    accurate = THRESHOLDS["accurate"]  # 2 meV/Å
    energies = [-10.0] * 5
    result = analyze_scan(
        "ecutwfc", ecut_points(energies, forces=[4e-6, 1.9e-3, 4e-6, 4e-6, 4e-6]), accurate
    )
    assert result.suggested.value == 20
    assert all(d.force_mev_ang is None for d in result.deltas)
    assert "meV/Å" not in result.message


def test_kspacing_scans_converge_towards_small_spacings() -> None:
    points = [
        ScanPoint(f"k{i}", k, f"{n}×{n}×{n}", e)
        for i, (k, n, e) in enumerate(
            [(0.4, 4, -9.98), (0.3, 6, -9.9993), (0.2, 8, -9.9998), (0.1, 16, -10.0)]
        )
    ]
    result = analyze_scan("kspacing", points, NORMAL)
    assert result.reference.value == 0.1
    assert result.suggested.value == 0.3
    assert "6×6×6" in result.message


def test_not_converged_within_the_scan() -> None:
    result = analyze_scan("ecutwfc", ecut_points([-9.0, -9.5, -9.8, -9.9, -10.0]), NORMAL)
    assert not result.converged
    assert result.suggested == result.reference
    assert "Extend the scan to higher values" in result.message


def test_one_point_and_bad_scans() -> None:
    one = analyze_scan("ecutwfc", ecut_points([-10.0] * 5)[:1], NORMAL)
    assert one.suggested is None
    assert not one.converged
    with pytest.raises(ValueError, match="same value"):
        analyze_scan(
            "ecutwfc", [ScanPoint("a", 30, "", -1.0), ScanPoint("b", 30, "", -1.0)], NORMAL
        )
    with pytest.raises(ValueError, match="no finished runs"):
        analyze_scan("kspacing", [], NORMAL)
    assert math.isfinite(one.deltas[0].energy_mev_per_atom)
