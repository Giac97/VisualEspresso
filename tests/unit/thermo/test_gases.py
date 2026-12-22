# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pytest

from pwgui.core.thermo.gases import GasRangeError, delta_mu_ev, gas, load_gases
from pwgui.errors import PwguiError
from pwgui.units import K_BOLTZMANN_EV


def test_table_has_the_planned_gases() -> None:
    assert {"O2", "H2", "N2", "CO", "CO2", "H2O", "NH3", "CH4", "F2", "Cl2"} <= set(load_gases())
    assert gas("H2O").elements == {"H": 2, "O": 1}


def test_o2_at_room_temperature_matches_janaf() -> None:
    # S°(298.15 K) = 205.15 J/mol/K and H - H298 = 0: Δμ = -T S = -0.634 eV
    assert delta_mu_ev("O2", 298.15) == pytest.approx(-0.634, abs=0.003)
    # JANAF at 600 K: S = 226.45 J/mol/K, H - H298 = 9.245 kJ/mol → Δμ = -1.312 eV
    assert delta_mu_ev("O2", 600.0) == pytest.approx(-1.312, abs=0.003)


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
