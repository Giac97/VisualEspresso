# SPDX-License-Identifier: GPL-3.0-or-later
"""Committed QE input schemas, the registry and the schema model."""

import json
import logging
import subprocess
import sys
from pathlib import Path

import pytest

from pwgui.core.qe.schema import registry
from pwgui.core.qe.schema.model import ProgramSchema, Variable, parse_default, parse_fortran_real
from pwgui.core.qe.schema.registry import (
    available_versions,
    load_schema,
    lookup,
    resolve_version,
    suggest,
)
from pwgui.errors import SchemaError

ROOT = Path(__file__).parents[3]


# ------------------------------------------------------------- committed pw 7.5 schema (golden)
def test_pw_75_sanity_counts() -> None:
    pw = load_schema("pw", "7.5")
    assert pw.program == "pw.x"
    assert pw.qe_version == "7.5"
    names = [n.name for n in pw.namelists]
    assert names[:6] == ["CONTROL", "SYSTEM", "ELECTRONS", "IONS", "CELL", "FCP"]
    assert len(pw.variables()) >= 250
    cards = {c.name for c in pw.cards}
    assert {"ATOMIC_SPECIES", "ATOMIC_POSITIONS", "K_POINTS", "CELL_PARAMETERS", "HUBBARD"} <= cards


def test_pw_75_selected_variables() -> None:
    pw = load_schema("pw", "7.5")
    calc = pw.find("calculation")
    assert calc is not None
    assert calc.namelist == "CONTROL"
    assert calc.default == "scf"
    assert [o.values[0] for o in calc.options] == [
        "scf",
        "nscf",
        "bands",
        "relax",
        "md",
        "vc-relax",
        "vc-md",
    ]
    rho = pw.find("ecutrho")
    assert rho is not None
    assert rho.default is None
    assert rho.default_text == "4 * ecutwfc"
    mag = pw.find("starting_magnetization")
    assert mag is not None
    assert (mag.kind, mag.start, mag.end) == ("array", ("1",), ("ntyp",))
    celldm = pw.find("celldm")
    assert celldm is not None
    assert (celldm.start, celldm.end) == (("1",), ("6",))
    occ = pw.find("occupations")
    assert occ is not None
    assert {"smearing", "tetrahedra", "fixed", "from_input"} <= set(occ.allowed_values)
    assert pw.find("smearing").canonical("cold") == "marzari-vanderbilt"  # type: ignore[union-attr]
    assert pw.find("conv_thr").default == pytest.approx(1e-6)  # type: ignore[union-attr]
    assert pw.find("ecutwfc").status == "REQUIRED"  # type: ignore[union-attr]
    tgdiis = pw.find("tgdiis_step")  # recovered from an upstream defect
    assert tgdiis is not None
    assert tgdiis.type == "LOGICAL"
    assert tgdiis.default is True
    positions = pw.card("ATOMIC_POSITIONS")
    assert positions is not None
    assert "crystal" in positions.flags[0].values
    hubbard = pw.card("HUBBARD")
    assert hubbard is not None
    assert "ortho-atomic" in hubbard.flags[0].values


def test_ph_and_pp_75() -> None:
    ph = load_schema("ph", "7.5")
    assert ph.program == "ph.x"
    assert ph.find("tr2_ph") is not None
    pp = load_schema("pp", "7.5")
    assert [n.name for n in pp.namelists] == ["INPUTPP", "PLOT"]
    assert pp.find("plot_num", "inputpp") is not None
    assert pp.find("plot_num", "plot") is None


def test_json_round_trip() -> None:
    pw = load_schema("pw", "7.5")
    again = ProgramSchema.from_json(json.loads(json.dumps(pw.to_json())))
    assert again == pw


def test_rejects_unknown_schema_format() -> None:
    with pytest.raises(SchemaError, match="schema format"):
        ProgramSchema.from_json({"schema_format": 99, "program": "pw.x", "qe_version": "1"})


def test_build_schema_is_up_to_date_and_reproducible() -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "build_schema.py"), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


# ------------------------------------------------------------------ registry
def test_lookup_case_and_index() -> None:
    assert lookup("pw", "ECUTWFC").name == "ecutwfc"
    assert lookup("pw", "celldm(3)").name == "celldm"
    assert lookup("pw", "starting_magnetization(2)", namelist="&system").kind == "array"


def test_lookup_unknown_suggests() -> None:
    with pytest.raises(SchemaError, match="Did you mean ecutwfc"):
        lookup("pw", "ecutwcf")
    with pytest.raises(SchemaError, match="&ELECTRONS"):
        lookup("pw", "ecutwfc", namelist="electrons")
    assert suggest("pw", "conv_th")[0] == "conv_thr"
    assert suggest("pw", "zzzzzz") == []


def test_unknown_program() -> None:
    with pytest.raises(SchemaError, match="Unknown program"):
        load_schema("cp")  # type: ignore[arg-type]


def test_available_versions_includes_75() -> None:
    assert "7.5" in available_versions()


@pytest.fixture
def fake_versions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(registry, "available_versions", lambda: ("7.2", "7.4", "7.5"))


@pytest.mark.parametrize(
    ("asked", "expected", "warns"),
    [
        (None, "7.5", False),
        ("7.4", "7.4", False),
        ("7.4MaX", "7.4", False),
        ("7.3.1", "7.2", True),
        ("8.0", "7.5", True),
        ("6.8", "7.2", True),
        ("develop", "7.5", True),
    ],
)
def test_resolve_version(fake_versions, caplog, asked, expected, warns) -> None:
    with caplog.at_level(logging.WARNING):
        assert resolve_version(asked) == expected
    assert bool(caplog.records) is warns


# ------------------------------------------------------------------ model helpers
@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("1.D-6", 1e-6),
        ("0.5d0", 0.5),
        ("-3", -3.0),
        (".5", 0.5),
        ("1.0E+2", 100.0),
        ("1.d-8_dp", 1e-8),
    ],
)
def test_parse_fortran_real(text, value) -> None:
    assert parse_fortran_real(text) == pytest.approx(value)


@pytest.mark.parametrize(
    ("text", "type_", "value"),
    [
        (".true.", "LOGICAL", True),
        (".FALSE.", "LOGICAL", False),
        ("100", "INTEGER", 100),
        ("'scf'", "CHARACTER", "scf"),
        ("from_scf", "CHARACTER", "from_scf"),
        ("4 * ecutwfc", "REAL", None),
        ("see below", "CHARACTER", None),
        ("'a' or 'b'", "CHARACTER", None),
        ("1.D-6", "INTEGER", None),
    ],
)
def test_parse_default(text, type_, value) -> None:
    assert parse_default(text, type_) == value


def test_variable_parse_value() -> None:
    pw = load_schema("pw", "7.5")
    assert pw.find("nosym").parse_value(".TRUE.") is True  # type: ignore[union-attr]
    assert pw.find("nspin").parse_value("2") == 2  # type: ignore[union-attr]
    assert pw.find("degauss").parse_value("1.d-2") == pytest.approx(0.01)  # type: ignore[union-attr]
    assert pw.find("smearing").parse_value("'mv'") == "marzari-vanderbilt"  # type: ignore[union-attr]
    assert pw.find("input_dft").parse_value("'PBEsol'") == "PBEsol"  # type: ignore[union-attr]
    for name, text in [("nosym", "yes"), ("nspin", "2.5"), ("degauss", "abc"), ("smearing", "hot")]:
        var = pw.find(name)
        assert isinstance(var, Variable)
        with pytest.raises(SchemaError, match=name):
            var.parse_value(text)


def test_qe_7_6_knows_what_pwgui_writes() -> None:
    """Every variable and choice of 7.5 is still there, but for the spelling of dftd3_version."""
    for program in registry.PROGRAMS:
        old, new = load_schema(program, "7.5"), load_schema(program, "7.6")
        for namelist in old.namelists:
            current = {v.name.lower(): v for v in new.namelist(namelist.name).variables}
            for var in namelist.variables:
                now = current.get(var.name.lower())
                assert now is not None, (program, var.name)
                assert now.type == var.type
                if now.allowed_values and var.name != "dftd3_version":
                    assert set(var.allowed_values) <= set(now.allowed_values), var.name
    pw = load_schema("pw", "7.6")
    assert pw.find("exx_type") is not None
    assert load_schema("pw", "7.5").find("exx_type") is None
