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


# ------------------------------------------------------------------ run targets (M1 WP4)
def test_pw_defaults_match_the_schema() -> None:
    from pwgui.core.qe.pw_rules import PW_DEFAULTS
    from pwgui.core.qe.schema.registry import lookup

    for name, value in PW_DEFAULTS.items():
        var = lookup("pw", name)
        if var.default is not None:
            assert var.default == value, name
        else:  # text-only default in the .def file
            assert str(value).rstrip("0").rstrip(".") in var.default_text.replace("D0", ""), name
    assert "50 for the other cases" in lookup("pw", "nstep", "7.5").default_text
    assert lookup("pw", "nstep", "7.6").default_text.endswith("otherwise 50")


def test_run_targets_defaults_and_units() -> None:
    from pwgui.core.qe.pw_rules import run_targets
    from pwgui.units import KBAR_TO_GPA, RY_BOHR_TO_EV_ANG, RY_EV

    scf = run_targets({"control": {"calculation": "scf"}})
    assert (scf.calculation, scf.nstep, scf.electron_maxstep) == ("scf", 1, 100)
    assert scf.conv_thr_ev == pytest.approx(1e-6 * RY_EV)
    assert scf.forc_conv_thr_ev_ang is None
    assert scf.press_gpa is None
    assert not scf.moves_ions
    assert run_targets({}).calculation == "scf"

    relax = run_targets(
        {
            "CONTROL": {"Calculation": "relax", "forc_conv_thr": 2e-4, "nstep": 30},
            "&electrons": {"conv_thr": 1e-8},
        }
    )
    assert (relax.nstep, relax.relaxes, relax.variable_cell) == (30, True, False)
    assert relax.conv_thr_ev == pytest.approx(1e-8 * RY_EV)
    assert relax.forc_conv_thr_ev_ang == pytest.approx(2e-4 * RY_BOHR_TO_EV_ANG)
    assert relax.etot_conv_thr_ev == pytest.approx(1e-4 * RY_EV)

    vc = run_targets({"control": {"calculation": "vc-relax"}, "cell": {"press": 10.0}})
    assert vc.nstep == 50
    assert vc.press_gpa == pytest.approx(10.0 * KBAR_TO_GPA)
    assert vc.press_conv_thr_gpa == pytest.approx(0.5 * KBAR_TO_GPA)
    md = run_targets({"control": {"calculation": "md"}})
    assert (md.moves_ions, md.relaxes, md.forc_conv_thr_ev_ang) == (True, False, None)


def test_run_targets_round_trip() -> None:
    from pwgui.core.qe.pw_rules import RunTargets, run_targets

    t = run_targets({"control": {"calculation": "vc-relax"}})
    assert RunTargets.from_dict({**t.to_dict(), "future_field": 1}) == t


def test_hubbard_manifold_suggestions() -> None:
    from pwgui.core.qe.pw_rules import hubbard_manifold

    assert [
        hubbard_manifold(e) for e in ("Fe", "Ni", "Mo", "W", "Ce", "U", "O", "N", "Si", "Na")
    ] == ["3d", "3d", "4d", "5d", "4f", "5f", "2p", "2p", "3p", "3s"]
