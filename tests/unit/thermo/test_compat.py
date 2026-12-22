# SPDX-License-Identifier: GPL-3.0-or-later
from dataclasses import replace

import pytest

from pwgui.core.thermo.compat import check
from pwgui.core.thermo.phases import (
    AxisSpec,
    Phase,
    PhaseDiagramSpec,
    PhaseSpec,
    ReservoirSpec,
    System,
)

SETTINGS = {
    "functional": "PBE",
    "ecutwfc": 40.0,
    "ecutrho": 320.0,
    "nspin": 1,
    "vdw_corr": None,
    "hubbard": None,
    "pseudos": {"Pt": "aa", "O": "bb"},
}
K = {"type": "automatic", "mesh": [4, 4, 1], "shift": [0, 0, 0]}


def slab(pid: str, **kw) -> Phase:
    base = Phase(
        pid, pid, -40.0, {"Pt": 4}, 10.0, surfaces=2, settings=SETTINGS, kpoints=K,
        lateral=(2.8, 2.8, -3.9), slab_symmetric=True,
    )  # fmt: skip
    return replace(base, **kw)


def codes(system: System, level: str | None = None) -> list[str]:
    return [i.code for i in check(system) if level is None or i.level == level]


def make(phases, refs=None, reservoirs=None, limits=(), missing=()) -> System:
    res = reservoirs or (
        ReservoirSpec("Pt", "solid", "ptb"),
        ReservoirSpec("O", "gas", "o2", gas="O2"),
    )
    spec = PhaseDiagramSpec(
        "t", tuple(PhaseSpec(p.id) for p in phases), tuple(res), (AxisSpec("T", 300, 800, 6),)
    )
    if refs is None:
        refs = {
            "Pt": Phase("ptb", "Pt bulk", -10.0, {"Pt": 1}, 0.0, settings=SETTINGS),
            "O": Phase("o2", "O2", -20.0, {"O": 2}, 0.0, settings=SETTINGS),
        }
    return System(spec, tuple(phases), refs, tuple(limits), tuple(missing))


def test_clean_system_has_no_errors() -> None:
    assert codes(make([slab("a"), slab("b", composition={"Pt": 4, "O": 1})]), "error") == []


def test_settings_differ_positive_and_negative() -> None:
    other = {**SETTINGS, "ecutwfc": 45.0}
    assert "thermo.settings_differ" in codes(make([slab("a"), slab("b", settings=other)]))
    pseudos = {**SETTINGS, "pseudos": {"Pt": "zz", "O": "bb"}}
    issue = next(
        i
        for i in check(make([slab("a"), slab("b", settings=pseudos)]))
        if i.code == "thermo.settings_differ"
    )
    assert "pseudopotential of Pt" in issue.message
    assert "thermo.settings_differ" not in codes(make([slab("a"), slab("b")]))


def test_reference_run_with_other_settings_is_caught() -> None:
    refs = {
        "Pt": Phase(
            "ptb", "Pt bulk", -10.0, {"Pt": 1}, 0.0, settings={**SETTINGS, "functional": "LDA"}
        ),
        "O": Phase("o2", "O2", -20.0, {"O": 2}, 0.0, settings=SETTINGS),
    }
    assert "thermo.settings_differ" in codes(make([slab("a")], refs))


def test_cell_differs() -> None:
    assert "thermo.cell_differs" in codes(make([slab("a"), slab("b", lateral=(2.9, 2.8, -3.9))]))
    assert "thermo.cell_differs" not in codes(make([slab("a"), slab("b")]))


def test_unconverged() -> None:
    assert "thermo.unconverged" in codes(
        make([slab("a"), slab("b", converged=False, status="failed")])
    )
    assert "thermo.unconverged" not in codes(make([slab("a")]))


def test_asymmetric_slab_needs_one_surface_and_a_dipole_correction() -> None:
    assert "thermo.asymmetric_slab" in codes(make([slab("a", slab_symmetric=False)]))
    assert "thermo.asymmetric_slab" in codes(make([slab("a", surfaces=1)]))  # no dipole correction
    ok = slab("a", slab_symmetric=False, surfaces=1, dipole_correction=True)
    assert "thermo.asymmetric_slab" not in codes(make([ok]))
    assert "thermo.asymmetric_slab" not in codes(make([slab("a")]))


def test_missing_reference() -> None:
    refs = {"Pt": Phase("ptb", "Pt bulk", -10.0, {"Pt": 1}, 0.0, settings=SETTINGS)}
    assert "thermo.missing_reference" in codes(make([slab("a")], refs))
    assert "thermo.missing_reference" not in codes(make([slab("a")]))


def test_composition_unreachable() -> None:
    only_pt = (ReservoirSpec("Pt", "solid", "ptb"),)
    s = make([slab("a", composition={"Pt": 4, "O": 1})], reservoirs=only_pt)
    assert "thermo.composition_unreachable" in codes(s)
    assert "thermo.composition_unreachable" not in codes(
        make([slab("a", composition={"Pt": 4, "O": 1})])
    )


def test_reference_must_match_the_gas_and_the_element() -> None:
    refs = {
        "Pt": Phase("ptb", "PtO", -10.0, {"Pt": 1, "O": 1}, 0.0, settings=SETTINGS),
        "O": Phase("o2", "O", -20.0, {"O": 1}, 0.0, settings=SETTINGS),
    }
    found = codes(make([slab("a")], refs), "error")
    assert found.count("thermo.reference_mismatch") == 2


def test_deleted_run_is_an_error_naming_it() -> None:
    s = make([slab("a")], missing=[("zzz", "The calculation zzz is not in the project any more.")])
    (issue,) = [i for i in check(s) if i.code == "thermo.run_missing"]
    assert issue.where == "zzz"


def test_gas_range_is_an_error_and_warnings_do_not_block() -> None:
    s = make([slab("a")])
    cold = replace(s, spec=replace(s.spec, axes=(AxisSpec("T", 50, 300, 6),)))
    assert "thermo.gas_out_of_range" in codes(cold, "error")
    assert codes(make([slab("a"), slab("b", kpoints={**K, "mesh": [6, 6, 1]})]), "error") == []
    assert "thermo.kpoints_differ" in codes(
        make([slab("a"), slab("b", kpoints={**K, "mesh": [6, 6, 1]})]), "warning"
    )


def test_errors_sort_first() -> None:
    s = make([slab("a"), slab("b", kpoints={**K, "mesh": [6, 6, 1]}, converged=False)])
    levels = [i.level for i in check(s)]
    assert levels == sorted(levels, key=lambda lv: lv != "error")


@pytest.mark.parametrize("n", [0])
def test_no_phases(n) -> None:
    assert "thermo.no_phases" in codes(make([]))


def test_spin_polarized_reference_is_a_warning_not_an_error() -> None:
    polarized = {**SETTINGS, "nspin": 2}
    refs = {
        "Pt": Phase("ptb", "Pt bulk", -10.0, {"Pt": 1}, 0.0, settings=SETTINGS),
        "O": Phase("o2", "O2", -20.0, {"O": 2}, 0.0, settings=polarized),
    }
    s = make([slab("a")], refs)
    assert "thermo.settings_differ" not in codes(s)
    assert "thermo.spin_differs" in codes(s, "warning")
    # between phases it is still an error
    assert "thermo.settings_differ" in codes(make([slab("a"), slab("b", settings=polarized)]))
