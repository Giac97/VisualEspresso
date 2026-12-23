# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pytest

from pwgui.core.thermo.gases import GasRangeError, delta_mu_ev, gas, load_gases
from pwgui.errors import PwguiError
from pwgui.units import K_BOLTZMANN_EV


def test_table_has_the_planned_gases() -> None:
    assert {"O2", "H2", "N2", "CO", "CO2", "H2O", "NH3", "CH4", "F2", "Cl2"} <= set(load_gases())
    assert gas("H2O").elements == {"H": 2, "O": 1}


def test_o2_matches_the_published_ab_initio_thermodynamics_table() -> None:
    """μ_O(T, 1 atm) relative to half an O₂ molecule at 0 K, the zero of a DFT energy
    (Reuter and Scheffler, PRB 65, 035406, table I)."""
    for kelvin, mu_o in ((300.0, -0.27), (600.0, -0.61), (1000.0, -1.10)):
        assert delta_mu_ev("O2", kelvin) / 2 == pytest.approx(mu_o, abs=0.006)


def test_zero_is_the_molecule_at_0_kelvin() -> None:
    # JANAF at 298.15 K: S° = 205.147 J/mol/K and H°(298.15) - H°(0) = 8.683 kJ/mol
    assert gas("O2").h298_h0 == pytest.approx(8.683)
    expected = (8.683 - 298.15 * 0.205147) / 96.485332
    assert delta_mu_ev("O2", 298.15) == pytest.approx(expected, abs=1e-3)
    assert all(8.0 < g.h298_h0 < 11.0 for g in load_gases().values())


def test_continuous_across_the_fit_ranges() -> None:
    for name in load_gases():
        g = gas(name)
        for r in g.ranges[1:]:
            below = g.delta_mu_ev(np.nextafter(r.t_min, 0))
            at = g.delta_mu_ev(r.t_min)
            assert float(at) == pytest.approx(float(below), abs=2e-3), (name, r.t_min)


def test_decreases_with_temperature() -> None:
    t = np.linspace(300, 1500, 25)
    mu = delta_mu_ev("N2", t)
    assert np.all(np.diff(mu) < 0)
    assert mu.shape == t.shape


def test_out_of_range_is_refused_not_extrapolated() -> None:
    with pytest.raises(GasRangeError, match="H2O"):
        delta_mu_ev("H2O", 300.0)  # table starts at 500 K
    with pytest.raises(GasRangeError):
        delta_mu_ev("O2", np.array([500.0, 7000.0]))
    assert GasRangeError.code == "thermo.gas_out_of_range"


def test_unknown_gas() -> None:
    with pytest.raises(PwguiError, match="Xe2"):
        gas("Xe2")


def test_kt_ln_p_scaling_is_in_the_diagram_not_here() -> None:
    assert pytest.approx(0.02585, abs=1e-4) == K_BOLTZMANN_EV * 300
