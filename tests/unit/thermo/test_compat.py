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


def hubbard(**by_element: str) -> dict:
    return {**SETTINGS, "hubbard": by_element}


def test_hubbard_u_is_compared_per_shared_element() -> None:
    """A U on Fe says nothing against an O₂ molecule, which has no Fe."""
    fe = {"pseudos": {"Fe": "ff", "O": "bb"}}
    refs = {
        "Fe": Phase("fe", "Fe bulk", -10.0, {"Fe": 1}, 0.0),
        "O": Phase("o2", "O2", -20.0, {"O": 2}, 0.0, settings=SETTINGS),
    }
    res = (ReservoirSpec("Fe", "solid", "fe"), ReservoirSpec("O", "gas", "o2", gas="O2"))

    def system(u_phase: str, u_bulk: str | None) -> System:
        bulk = {**(hubbard(Fe=u_bulk) if u_bulk else SETTINGS), "pseudos": {"Fe": "ff"}}
        oxide = slab("a", composition={"Fe": 4, "O": 4}, settings={**hubbard(Fe=u_phase), **fe})
        return make([oxide], {**refs, "Fe": replace(refs["Fe"], settings=bulk)}, res)

    assert codes(system("3d 4 eV", "3d 4 eV"), "error") == []
    assert codes(system("3d 4 eV", None), "error") == ["thermo.settings_differ"]
    assert codes(system("3d 4 eV", "3d 5 eV"), "error") == ["thermo.settings_differ"]


def test_an_element_the_first_phase_lacks_is_compared_too() -> None:
    """The clean slab has no O, but the oxygen files of the others must still agree."""
    clean = slab("clean", settings={**SETTINGS, "pseudos": {"Pt": "aa"}})
    platinum = Phase("ptb", "Pt", -10.0, {"Pt": 1}, 0.0, settings=clean.settings)
    oxygen = Phase("o2", "O2", -20.0, {"O": 2}, 0.0, settings={**SETTINGS, "pseudos": {"O": "bb"}})
    refs = {"Pt": platinum, "O": oxygen}
    other_o = {**SETTINGS, "pseudos": {"Pt": "aa", "O": "other"}}
    covered = slab("covered", composition={"Pt": 4, "O": 1}, settings=other_o)
    issues = [i for i in check(make([clean, covered], refs)) if i.code == "thermo.settings_differ"]
    assert [i.where for i in issues] == ["o2"]
    same = slab("covered", composition={"Pt": 4, "O": 1})
    assert "thermo.settings_differ" not in codes(make([clean, same], refs))


def test_a_compound_gas_needs_the_other_elements_reservoir() -> None:
    water = Phase("w", "H2O", -30.0, {"H": 2, "O": 1}, 0.0, settings=SETTINGS)
    h2 = Phase("h", "H2", -6.0, {"H": 2}, 0.0, settings=SETTINGS)
    pt = Phase("ptb", "Pt bulk", -10.0, {"Pt": 1}, 0.0, settings=SETTINGS)
    base = (ReservoirSpec("Pt", "solid", "ptb"), ReservoirSpec("O", "gas", "w", gas="H2O"))
    phases = [slab("a", composition={"Pt": 4, "O": 1})]

    def found(*extra: ReservoirSpec, h: Phase = h2) -> list[str]:
        refs = {"Pt": pt, "O": water, **({"H": h} if extra else {})}
        system = make(phases, refs, (*base, *extra))
        return codes(
            replace(system, spec=replace(system.spec, axes=(AxisSpec("T", 600, 800, 3),))), "error"
        )

    assert found() == ["thermo.gas_elements"]
    assert found(ReservoirSpec("H", "gas", "h", gas="H2")) == []
    # both from water: each would define the other
    assert found(ReservoirSpec("H", "gas", "w", gas="H2O"), h=water) == ["thermo.gas_elements"] * 2
