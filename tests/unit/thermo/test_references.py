# SPDX-License-Identifier: GPL-3.0-or-later
"""The reference runs PWGui sets up use the phases' method, Hubbard U included (M5 WP6a)."""

import dataclasses
from pathlib import Path

from ase.build import bulk

from pwgui.core.qe.options import CalcOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.qe.pw_input import HubbardSpec
from pwgui.core.structure.build import molecule_in_box
from pwgui.core.structure.model import Structure
from pwgui.core.thermo.phases import _hubbard_by_element
from pwgui.core.thermo.references import ReferencePlan, element_bulk, reference_calculation

DATA = Path(__file__).parents[2] / "data"
FE = "Fe.pbe-spn-rrkjus_psl.1.0.0.UPF"


def test_the_reference_of_a_corrected_element_keeps_its_u() -> None:
    library = PseudoLibrary([DATA / "pseudos"])
    library.refresh()
    oxide = Structure.from_ase(bulk("FeO", "rocksalt", a=4.33), label="FeO")
    oxygen = dataclasses.replace(library.get("O.pz-us-v1.UPF"))
    calc = build_pw(
        oxide,
        {"Fe": library.get(FE), "O": oxygen},
        CalcOptions(hubbard=HubbardSpec(u={("Fe", "3d"): 4.0})),
    )
    iron = reference_calculation(
        [calc], ReferencePlan("Fe", "solid", None, element_bulk("Fe"), "Fe bulk")
    )
    assert iron.hubbard is not None
    assert dict(iron.hubbard.u) == {("Fe", "3d"): 4.0}
    gas = reference_calculation(
        [calc], ReferencePlan("O", "gas", "O2", molecule_in_box("O2"), "O2")
    )
    assert gas.hubbard is None


def test_hubbard_settings_do_not_depend_on_the_kind_labels() -> None:
    pseudos = {k: {"element": "Fe"} for k in ("Fe", "Fe1", "Fe2")}

    def spec(*kinds: str, u: float = 4.0) -> dict:
        return {"projector": "ortho-atomic", "u": [[k, "3d", u] for k in kinds]}

    one = _hubbard_by_element(spec("Fe"), pseudos)
    assert one == _hubbard_by_element(spec("Fe1", "Fe2"), pseudos)
    assert one != _hubbard_by_element(spec("Fe", u=5.0), pseudos)
    assert _hubbard_by_element(spec("Fe", u=0.0), pseudos) == {}
    assert _hubbard_by_element(None, pseudos) == {}
