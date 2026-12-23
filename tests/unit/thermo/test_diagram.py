# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pytest

from pwgui.core.thermo.diagram import EV_ANG2_TO_JM2, evaluate, mu_atom, omega, variables
from pwgui.core.thermo.gases import delta_mu_ev
from pwgui.core.thermo.phases import (
    AxisSpec,
    Phase,
    PhaseDiagramSpec,
    PhaseSpec,
    ReservoirSpec,
    System,
    ThermoError,
)
from pwgui.units import K_BOLTZMANN_EV

AREA = 10.0


def slab(pid: str, energy: float, **comp: int) -> Phase:
    return Phase(pid, pid, energy, comp, AREA, surfaces=2)


E_PT, E_O2, E_H2 = -10.0, -20.0, -6.0
PT_BULK = Phase("ptb", "Pt bulk", E_PT, {"Pt": 1}, 0.0)
O2_MOL = Phase("o2", "O2", E_O2, {"O": 2}, 0.0)
H2_MOL = Phase("h2", "H2", E_H2, {"H": 2}, 0.0)


def system(phases, reservoirs, axes, refs, limits=(), **spec_kw) -> System:
    spec = PhaseDiagramSpec(
        "t",
        tuple(PhaseSpec(p.id, p.label, p.surfaces) for p in phases),
        tuple(reservoirs),
        tuple(axes),
        **spec_kw,
    )
    return System(spec, tuple(phases), refs, tuple(limits))


PT = ReservoirSpec("Pt", "solid", "ptb")


def test_two_phases_one_free_reservoir_cross_exactly() -> None:
    """Ω_A = (E_A - 4 μPt)/A, Ω_B = (E_B - 4 μPt - μO)/A cross at μO = E_B - E_A."""
    ea, eb = -41.0, -52.3
    sys_ = system(
        [slab("A", ea, Pt=4), slab("B", eb, Pt=4, O=1)],
        [PT, ReservoirSpec("O", "free", "o2", fixed=0.0)],
        [AxisSpec("dmu.O", -3.0, 1.0, 21)],
        {"Pt": PT_BULK, "O": O2_MOL},
    )
    d = evaluate(sys_)
    (cross,) = d.crossings
    assert (cross.below, cross.above) == ("A", "B")
    # free reservoir zero is E_ref/n = E_O2 / 2 (reference passes the whole molecule: 2 atoms)
    assert E_O2 / 2 + cross.value == pytest.approx(eb - ea, abs=1e-9)
    assert cross.omega == pytest.approx((ea - 4 * E_PT) / (AREA * 2), abs=1e-9)
    assert d.stable[0] == 0
    assert d.stable[-1] == 1


def test_gas_reservoir_chemical_potential_and_ln_p_scaling() -> None:
    res = ReservoirSpec("O", "gas", "o2", gas="O2", fixed=0.0)
    sys_ = system(
        [slab("A", -41.0, Pt=4)],
        [PT, res],
        [AxisSpec("T", 300, 900, 4)],
        {"Pt": PT_BULK, "O": O2_MOL},
    )
    t = np.array([300.0, 600.0])
    env = {"T": t, "p.O": np.array([0.0, 0.0])}
    mu0 = mu_atom(sys_, res, env)
    assert mu0 == pytest.approx((E_O2 + delta_mu_ev("O2", t)) / 2, abs=1e-12)
    env_p = {"T": t, "p.O": np.array([-3.0, -3.0])}
    shift = mu_atom(sys_, res, env_p) - mu0
    assert shift == pytest.approx(0.5 * K_BOLTZMANN_EV * t * np.log(10) * -3.0, abs=1e-12)
    assert variables(sys_) == ["T", "p.O"]


def test_shift_moves_the_reference() -> None:
    res = ReservoirSpec("O", "gas", "o2", gas="O2", fixed=0.0, shift_ev=0.4)
    sys_ = system(
        [slab("A", -41.0, Pt=4)],
        [PT, res],
        [AxisSpec("T", 300, 900, 4)],
        {"Pt": PT_BULK, "O": O2_MOL},
    )
    plain = ReservoirSpec("O", "gas", "o2", gas="O2", fixed=0.0)
    env = {"T": np.array([500.0])}
    assert mu_atom(sys_, res, env) - mu_atom(sys_, plain, env) == pytest.approx(0.2)


def test_crossing_in_temperature_is_solved_on_the_line() -> None:
    """A with O adsorbed loses it when T rises: crossing where Ω_A = Ω_B, found by bisection."""
    res = ReservoirSpec("O", "gas", "o2", gas="O2", fixed=-6.0)
    phases = [slab("clean", -41.0, Pt=4), slab("ox", -63.0, Pt=4, O=2)]
    sys_ = system(phases, [PT, res], [AxisSpec("T", 300, 1200, 10)], {"Pt": PT_BULK, "O": O2_MOL})
    (c,) = evaluate(sys_).crossings
    assert (c.below, c.above) == ("ox", "clean")
    om = omega(sys_, {"T": np.array([c.value])})
    assert float(om[0, 0] - om[1, 0]) == pytest.approx(0.0, abs=1e-10)


def test_three_phases_have_two_ordered_crossings() -> None:
    phases = [slab("A", -41.0, Pt=4), slab("B", -49.0, Pt=4, O=1), slab("C", -55.0, Pt=4, O=2)]
    sys_ = system(
        phases,
        [PT, ReservoirSpec("O", "free", "o2", fixed=0.0)],
        [AxisSpec("dmu.O", -10.0, 10.0, 41)],
        {"Pt": PT_BULK, "O": O2_MOL},
    )
    d = evaluate(sys_)
    assert [(c.below, c.above) for c in d.crossings] == [("A", "B"), ("B", "C")]
    assert d.crossings[0].value < d.crossings[1].value


def test_two_axes_boundaries_lie_on_equal_omega() -> None:
    """Three phases and two free reservoirs: every boundary point has Ω_a = Ω_b = the minimum."""
    phases = [
        slab("A", -41.0, Pt=4),
        slab("B", -50.0, Pt=4, O=1),
        slab("C", -47.0, Pt=4, H=1),
    ]
    res = [
        PT,
        ReservoirSpec("O", "free", "o2"),
        ReservoirSpec("H", "free", "h2"),
    ]
    sys_ = system(
        phases,
        res,
        [AxisSpec("dmu.O", -8.0, 4.0, 25), AxisSpec("dmu.H", -8.0, 4.0, 25)],
        {"Pt": PT_BULK, "O": O2_MOL, "H": H2_MOL},
    )
    d = evaluate(sys_)
    assert d.stable.shape == (25, 25)
    assert {int(i) for i in np.unique(d.stable)} == {0, 1, 2}
    assert len(d.boundaries) == 3
    index = {p.id: i for i, p in enumerate(phases)}
    for b in d.boundaries:
        env = {"T": np.full(len(b.points), 300.0), "dmu.O": b.points[:, 0], "dmu.H": b.points[:, 1]}
        om = omega(sys_, env)
        a, c = index[b.phase_a], index[b.phase_b]
        assert om[a] == pytest.approx(om[c], abs=1e-9)
        assert np.all(om[a] <= om.min(axis=0) + 1e-9)


def test_window_marks_where_a_bulk_compound_forms() -> None:
    """Bulk PtO would form where Ω_bulk = E - μPt - μO < 0: outside the stability window."""
    bulk_oxide = Phase("ptox", "PtO", -33.0, {"Pt": 1, "O": 1}, 0.0)
    sys_ = system(
        [slab("A", -41.0, Pt=4), slab("B", -50.0, Pt=4, O=1)],
        [PT, ReservoirSpec("O", "free", "o2")],
        [AxisSpec("dmu.O", -8.0, 4.0, 13)],
        {"Pt": PT_BULK, "O": O2_MOL},
        limits=[bulk_oxide],
    )
    d = evaluate(sys_)
    # E_bulk - μPt - μO = -33 + 10 + 10 - dmu = -13 - dmu... forms for dmu > -13: always here
    assert not d.window.any()
    bulk_oxide2 = Phase("ptox", "PtO", -19.0, {"Pt": 1, "O": 1}, 0.0)
    sys2 = system(
        sys_.phases, sys_.spec.reservoirs, sys_.spec.axes, sys_.references, limits=[bulk_oxide2]
    )
    d2 = evaluate(sys2)
    # -19 + 10 + 10 - dmu >= 0  →  dmu <= 1
    assert d2.window.tolist() == [bool(v <= 1.0 + 1e-9) for v in d2.grids[0]]


def test_composition_without_reservoir_and_missing_reference_raise() -> None:
    sys_ = system(
        [slab("B", -50.0, Pt=4, O=1)], [PT], [AxisSpec("T", 300, 400, 3)], {"Pt": PT_BULK}
    )
    with pytest.raises(ThermoError) as exc:
        evaluate(sys_)
    assert exc.value.code == "thermo.composition_unreachable"
    sys2 = system(
        [slab("B", -50.0, Pt=4, O=1)],
        [PT, ReservoirSpec("O", "gas", "o2", gas="O2")],
        [AxisSpec("T", 300, 400, 3)],
        {"Pt": PT_BULK},
    )
    with pytest.raises(ThermoError) as exc:
        evaluate(sys2)
    assert exc.value.code == "thermo.missing_reference"


def test_gas_range_blocks_the_evaluation() -> None:
    res = ReservoirSpec("O", "gas", "o2", gas="O2")
    sys_ = system(
        [slab("B", -50.0, Pt=4, O=1)],
        [PT, res],
        [AxisSpec("T", 50, 400, 3)],
        {"Pt": PT_BULK, "O": O2_MOL},
    )
    with pytest.raises(ThermoError) as exc:
        evaluate(sys_)
    assert exc.value.code == "thermo.gas_out_of_range"


def test_spec_round_trip_and_unknown_format() -> None:
    spec = PhaseDiagramSpec(
        "x",
        (PhaseSpec("a", "A", 2, 0.1),),
        (ReservoirSpec("O", "gas", "o2", "O2", 0.2, -3.0),),
        (AxisSpec("T", 300, 800, 20),),
        temperature=450.0,
        limits=("z",),
    )
    assert PhaseDiagramSpec.from_dict(spec.to_dict()) == spec
    with pytest.raises(ThermoError):
        PhaseDiagramSpec.from_dict({**spec.to_dict(), "format": 99})


def test_norm_options_and_unit_constant() -> None:
    p = slab("A", -41.0, Pt=4, O=2)
    assert p.norm("area") == 2 * AREA
    assert p.norm("cell") == 1.0
    assert p.norm("N:O") == 2.0
    with pytest.raises(ThermoError):
        p.norm("N:H")
    assert pytest.approx(16.0218, abs=1e-3) == EV_ANG2_TO_JM2


def water_system(hydrogen: ReservoirSpec | None) -> System:
    water = ReservoirSpec("O", "gas", "h2o", gas="H2O", fixed=0.0)
    reservoirs = [PT, water] + ([hydrogen] if hydrogen else [])
    refs = {"Pt": PT_BULK, "O": Phase("h2o", "H2O", -30.0, {"H": 2, "O": 1}, 0.0), "H": H2_MOL}
    return system([slab("A", -41.0, Pt=4)], reservoirs, [AxisSpec("T", 600, 900, 4)], refs)


def test_a_compound_gas_sets_mu_together_with_its_other_elements() -> None:
    """O from water next to hydrogen gas: μ_O = μ(H₂O) - 2 μ_H."""
    hydrogen = ReservoirSpec("H", "gas", "h2", gas="H2", fixed=-1.0)
    sys_ = water_system(hydrogen)
    t = np.array([600.0, 800.0])
    env = {"T": t, "p.O": np.zeros(2), "p.H": np.full(2, -1.0)}
    mu_h = mu_atom(sys_, hydrogen, env)
    expected = -30.0 + delta_mu_ev("H2O", t) - 2 * mu_h
    assert mu_atom(sys_, sys_.spec.reservoirs[1], env) == pytest.approx(expected, abs=1e-12)


def test_a_compound_gas_without_the_other_reservoir_is_refused() -> None:
    env = {"T": np.array([600.0])}
    for hydrogen in (None, ReservoirSpec("H", "gas", "h2o", gas="H2O", fixed=0.0)):
        sys_ = water_system(hydrogen)
        with pytest.raises(ThermoError) as err:
            mu_atom(sys_, sys_.spec.reservoirs[1], env)
        assert err.value.code == "thermo.gas_elements"
