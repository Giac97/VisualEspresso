# SPDX-License-Identifier: GPL-3.0-or-later
"""Dipole correction: where the sawtooth goes, when Auto turns it on, and the checks."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, fcc111, molecule

from pwgui.core.qe import dipole
from pwgui.core.qe.dipole import Sawtooth, sawtooth, sawtooth_from
from pwgui.core.qe.kpoints import KList
from pwgui.core.qe.options import (
    CalcOptions,
    OptionsError,
    build_bands,
    build_pw,
    dipole_wanted,
    options_from,
)
from pwgui.core.qe.post import work_function_issues
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.structure.model import Structure

PSEUDOS = Path(__file__).parents[2] / "data" / "pseudos"


@pytest.fixture(scope="module")
def pseudos():
    library = PseudoLibrary([PSEUDOS])
    library.refresh()
    return {
        "Na": library.get("Na.pbe-spn-kjpaw_psl.1.0.0.UPF"),
        "O": library.get("O.pz-us-v1.UPF"),
    }


def slab(vacuum: float = 7.0) -> Structure:
    """Na(111), 3 layers: both surfaces the same (inversion through the middle layer)."""
    return Structure.from_ase(fcc111("Na", (1, 1, 3), a=5.3, vacuum=vacuum), label="Na(111)")


def with_o(s: Structure) -> Structure:
    """O 1.2 Å above the top layer: the two surfaces differ."""
    atoms = s.to_ase()
    top = atoms.positions[:, 2].max()
    atoms += Atoms("O", positions=[[0.0, 0.0, top + 1.2]])
    return Structure.from_ase(atoms, label="Na(111)/O")


BULK = Structure.from_ase(bulk("Na", "bcc", a=4.23))


def codes(calc, prefix: str = "dipole.") -> list[str]:
    return [i.code for i in calc.validate() if i.code.startswith(prefix)]


# ----------------------------------------------------------------------------- geometry
def test_slab_axis() -> None:
    assert dipole.slab_axis(slab()) == 2
    assert dipole.slab_axis(BULK) is None
    box = molecule("H2O")
    box.center(vacuum=6.0)
    box.pbc = True
    assert dipole.slab_axis(Structure.from_ase(box)) is None  # vacuum along every vector
    gaps = dipole.vacuum_gaps(slab())
    assert gaps[2].width_ang == pytest.approx(14.0)


def test_sides_differ() -> None:
    assert not dipole.sides_differ(slab())
    assert dipole.sides_differ(with_o(slab()))
    assert not dipole.sides_differ(BULK)
    # a moment on one surface only also makes the sides differ
    s = slab()
    moments = np.zeros(s.nat)
    moments[np.argmax(s.positions[:, 2])] = 1.0
    assert dipole.sides_differ(dataclasses.replace(s, magmoms=moments))


def test_sawtooth_in_the_middle_of_the_vacuum() -> None:
    s = with_o(slab())
    saw = sawtooth(s)
    assert saw is not None
    assert (saw.axis, saw.edir, saw.eopreg, saw.eamp) == (2, 3, 0.1, 0.0)
    gap = dipole.vacuum_gaps(s)[2]
    drop_middle = (saw.emaxpos + saw.eopreg / 2) % 1.0
    assert drop_middle == pytest.approx(gap.middle, abs=1e-4)
    assert 0 < saw.emaxpos < 1
    expected = (gap.width_ang - 0.1 * gap.spacing) / 2
    assert dipole.drop_distance(s, saw) == pytest.approx(expected, abs=1e-3)
    assert saw.parameters() == {
        "control": {"tefield": True, "dipfield": True},
        "system": {"edir": 3, "emaxpos": saw.emaxpos, "eopreg": 0.1, "eamp": 0.0},
    }


def test_narrow_vacuum_narrows_the_drop() -> None:
    # atoms every 1.5 Å along z in a 50 Å cell leave a 6.5 Å gap: a tenth of the cell (5 Å)
    # would come within 0.75 Å of the atoms, so the drop shrinks to keep 1 Å on each side
    z = np.arange(0.0, 44.0, 1.5)
    atoms = Atoms(f"Na{len(z)}", positions=[[0, 0, h] for h in z], cell=[3, 3, 50], pbc=True)
    s = Structure.from_ase(atoms)
    assert dipole.vacuum_gaps(s)[2].width_ang == pytest.approx(6.5)
    saw = sawtooth(s)
    assert saw is not None
    assert saw.eopreg == pytest.approx((6.5 - 2 * dipole.MARGIN) / 50, abs=1e-4)
    assert dipole.drop_distance(s, saw) >= dipole.MARGIN - 1e-3


def test_no_sawtooth_without_a_slab() -> None:
    assert sawtooth(BULK) is None


@pytest.mark.parametrize(
    ("control", "system", "expected"),
    [
        ({"tefield": True, "dipfield": True}, {"edir": 3}, Sawtooth(2, 0.5, 0.1, 0.001)),
        (
            {"TEFIELD": True, "dipfield": True},
            {"edir": 1, "emaxpos": 0.9, "eopreg": 0.05, "eamp": 0.0},
            Sawtooth(0, 0.9, 0.05, 0.0),
        ),
        ({"tefield": True}, {"edir": 3}, None),  # a field, no dipole correction
        ({"tefield": True, "dipfield": True}, {}, None),  # no edir
    ],
)
def test_sawtooth_from(control, system, expected) -> None:
    assert sawtooth_from({"control": control, "system": system}) == expected


# ----------------------------------------------------------------------------- build_pw
def test_auto(pseudos) -> None:
    assert not dipole_wanted(BULK, CalcOptions())
    assert not dipole_wanted(slab(), CalcOptions())  # symmetric: no dipole
    assert dipole_wanted(slab(), CalcOptions(properties=("work_function",)))
    asym = with_o(slab())
    assert dipole_wanted(asym, CalcOptions())
    calc = build_pw(asym, pseudos)
    saw = sawtooth(asym)
    assert calc.get("control", "tefield") is True
    assert calc.get("control", "dipfield") is True
    assert calc.get("system", "edir") == 3
    assert calc.get("system", "emaxpos") == saw.emaxpos
    assert calc.get("system", "eamp") == 0.0
    assert codes(calc) == []
    assert "eamp = 0.0" in calc.to_text(force=True)
    assert build_pw(slab(), pseudos).get("control", "tefield") is None


def test_off_and_on(pseudos) -> None:
    asym = with_o(slab())
    off = build_pw(asym, pseudos, CalcOptions(dipole_correction="off"))
    assert off.get("control", "tefield") is None
    on = build_pw(slab(), pseudos, CalcOptions(dipole_correction="on"))
    assert on.get("system", "edir") == 3
    # on where it cannot work: written as asked, and the checks say why
    bulk_on = build_pw(BULK, pseudos, CalcOptions(dipole_correction="on"))
    assert bulk_on.get("control", "dipfield") is True
    assert codes(bulk_on) == ["dipole.not_slab"]
    with pytest.raises(OptionsError, match="Unknown dipole correction 'yes'"):
        build_pw(asym, pseudos, CalcOptions(dipole_correction="yes"))  # type: ignore[arg-type]


def test_overrides_win(pseudos) -> None:
    calc = build_pw(with_o(slab()), pseudos, CalcOptions(overrides={"system": {"eopreg": 0.05}}))
    assert calc.get("system", "eopreg") == 0.05


def test_bands_keep_the_correction(pseudos) -> None:
    scf = build_pw(with_o(slab()), pseudos)
    path = KList(np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]), np.array([10.0, 1.0]), path=True)
    bands = build_bands(scf, path)
    assert bands.get("control", "dipfield") is True
    assert bands.get("system", "emaxpos") == scf.get("system", "emaxpos")


@pytest.mark.parametrize(
    ("structure", "mode"),
    [
        (with_o(slab()), "auto"),
        (with_o(slab()), "off"),
        (slab(), "on"),
        (slab(), "auto"),
    ],
)
def test_options_from_finds_the_mode(pseudos, structure, mode) -> None:
    calc = build_pw(structure, pseudos, CalcOptions(dipole_correction=mode))
    options, notes = options_from(calc)
    assert notes == []
    assert options.dipole_correction == mode
    assert not any("tefield" in v or "emaxpos" in v for v in options.overrides.values())
    rebuilt = build_pw(structure, pseudos, options)
    assert rebuilt.to_text(force=True) == calc.to_text(force=True)


def test_options_from_keeps_a_moved_drop(pseudos) -> None:
    calc = build_pw(with_o(slab()), pseudos, CalcOptions(overrides={"system": {"emaxpos": 0.97}}))
    options, _ = options_from(calc)
    assert options.dipole_correction == "auto"
    assert options.overrides["system"]["emaxpos"] == 0.97


# ----------------------------------------------------------------------------- checks
def overridden(pseudos, structure, **namelists):
    return build_pw(structure, pseudos, CalcOptions(overrides=namelists))


def test_dipfield_without_tefield(pseudos) -> None:
    calc = overridden(pseudos, slab(), control={"dipfield": True})
    assert codes(calc) == ["dipole.ignored"]


def test_tefield_needs_edir(pseudos) -> None:
    calc = overridden(pseudos, with_o(slab()), system={"edir": None})
    assert codes(calc) == ["dipole.edir"]


def test_not_a_slab(pseudos) -> None:
    calc = overridden(
        pseudos, BULK, control={"tefield": True, "dipfield": True}, system={"edir": 3, "eamp": 0}
    )
    assert codes(calc) == ["dipole.not_slab"]


def test_wrong_axis(pseudos) -> None:
    calc = overridden(pseudos, with_o(slab()), system={"edir": 1})
    assert codes(calc) == ["dipole.axis"]


def test_drop_in_the_atoms(pseudos) -> None:
    s = with_o(slab())
    z = s.scaled_positions[:, 2]
    calc = overridden(pseudos, s, system={"emaxpos": float(z.min()) - 0.01, "eopreg": 0.05})
    assert codes(calc) == ["dipole.in_atoms"]
    issue = next(i for i in calc.validate() if i.code == "dipole.in_atoms")
    assert f"emaxpos = {sawtooth(s).emaxpos:g}" in issue.message


def test_drop_near_the_atoms(pseudos) -> None:
    s = with_o(slab())
    gap = dipole.vacuum_gaps(s)[2]
    start = gap.start + 0.5 / gap.spacing  # 0.5 Å above the top atom
    calc = overridden(pseudos, s, system={"emaxpos": round(start % 1.0, 4), "eopreg": 0.02})
    assert codes(calc) == ["dipole.near_atoms"]


@pytest.mark.parametrize("eamp", [None, 0.001])
def test_an_extra_field(pseudos, eamp) -> None:
    calc = overridden(pseudos, with_o(slab()), system={"eamp": eamp})
    assert codes(calc) == ["dipole.field"]
    message = next(i.message for i in calc.validate() if i.code == "dipole.field")
    assert ("pw.x's default" in message) == (eamp is None)


def test_work_function_without_the_correction(pseudos) -> None:
    asym = with_o(slab())
    off = build_pw(asym, pseudos, CalcOptions(dipole_correction="off"))
    on = build_pw(asym, pseudos)
    assert [i.code for i in work_function_issues(asym, None, off.params())] == [
        "workfunction.no_dipole"
    ]
    assert work_function_issues(asym, None, on.params()) == []
    symmetric = build_pw(slab(), pseudos, CalcOptions(dipole_correction="off"))
    assert work_function_issues(slab(), None, symmetric.params()) == []
