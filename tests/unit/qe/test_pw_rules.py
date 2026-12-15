# SPDX-License-Identifier: GPL-3.0-or-later
import pytest

from pwgui.core.qe.pw_rules import is_managed, namelists_read
from pwgui.core.qe.schema.registry import load_schema


@pytest.mark.parametrize("name", ["ibrav", "NAT", "celldm(1)", "cosAB", "pseudo_dir"])
def test_managed(name: str) -> None:
    assert is_managed(name)


@pytest.mark.parametrize("name", ["ecutwfc", "nspin", "calculation"])
def test_not_managed(name: str) -> None:
    assert not is_managed(name)


def test_managed_variables_exist_in_schema() -> None:
    pw = load_schema("pw", "7.5")
    for name in ["ibrav", "nat", "ntyp", "pseudo_dir", "celldm", "A", "cosBC"]:
        assert pw.find(name) is not None, name


@pytest.mark.parametrize(
    ("calculation", "extra"),
    [
        ("scf", ()),
        ("'nscf'", ()),
        ("relax", ("IONS",)),
        ("md", ("IONS",)),
        ("vc-relax", ("IONS", "CELL")),
        ("vc-md", ("IONS", "CELL")),
    ],
)
def test_namelists_read(calculation: str, extra: tuple[str, ...]) -> None:
    params = {"control": {"calculation": calculation}}
    assert namelists_read(params) == ("CONTROL", "SYSTEM", "ELECTRONS", *extra)


def test_namelists_read_fcp_rism() -> None:
    params = {"control": {"lfcp": True, "TRISM": True}}
    assert namelists_read(params)[-2:] == ("FCP", "RISM")
    assert namelists_read({}) == ("CONTROL", "SYSTEM", "ELECTRONS")
