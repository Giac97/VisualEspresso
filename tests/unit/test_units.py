# SPDX-License-Identifier: GPL-3.0-or-later
import pytest

from pwgui import units


def test_matches_qe_75_printed_values() -> None:
    # Values QE prints / documents for its CODATA-2018 constants.
    assert pytest.approx(27.211386245988, rel=1e-13) == units.HA_EV
    assert pytest.approx(13.605693122994, rel=1e-13) == units.RY_EV
    assert pytest.approx(0.529177210903, rel=1e-13) == units.BOHR_ANG
    assert pytest.approx(29421.015697, rel=1e-9) == units.AU_GPA
    assert pytest.approx(147105.078, rel=1e-8) == units.RY_KBAR


def test_rydberg_time_unit() -> None:
    assert pytest.approx(0.048378, rel=1e-4) == units.RY_TIME_FS


def test_conversion_factors_consistent() -> None:
    assert pytest.approx(2 * units.RY_BOHR_TO_EV_ANG) == units.HA_BOHR_TO_EV_ANG
    assert pytest.approx(160.21766, rel=1e-7) == units.EV_ANG3_TO_GPA
    assert units.HA_BOHR3_TO_GPA == units.AU_GPA


def test_si_reference_energy_round_trips() -> None:
    # Si SCF (QE 7.5): XML etot in Ha vs. pw.out total energy in Ry.
    etot_ha = -4.672564703023048e01
    assert etot_ha * units.HA_EV == pytest.approx(-93.45129406 * units.RY_EV, abs=1e-6)
