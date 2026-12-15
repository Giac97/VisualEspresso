# SPDX-License-Identifier: GPL-3.0-or-later
import pytest

from pwgui.core.qe.fortran import format_real, format_value, parse_value


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (40.0, "40.0"),
        (0.01, "0.01"),
        (2e-9, "2.0d-9"),
        (1.5e-10, "1.5d-10"),
        (1e20, "1.0d20"),
        (-0.0, "0.0"),
        (0.1 + 0.2, "0.3"),
        (123456.789, "123456.789"),
    ],
)
def test_format_real(value, text) -> None:
    assert format_real(value) == text


def test_format_value_by_type() -> None:
    assert format_value(True) == ".true."
    assert format_value(False) == ".false."
    assert format_value(3) == "3"
    assert format_value(3, "REAL") == "3.0"
    assert format_value(3, "INTEGER") == "3"
    assert format_value("it's") == "'it''s'"
    with pytest.raises(ValueError, match="cannot write"):
        format_real(float("nan"))
    with pytest.raises(TypeError):
        format_value([1, 2])  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "value", [True, False, 0, -7, 40.0, 2e-9, 1e20, 0.01, "mv", "it's", "", "a b"]
)
def test_round_trip(value) -> None:
    parsed = parse_value(format_value(value))
    assert parsed == value
    assert type(parsed) is type(value)


@pytest.mark.parametrize(
    ("text", "value"),
    [(".TRUE.", True), ("F", False), ("1.d-6", 1e-6), ("1.0E-3", 1e-3), ('"x"', "x"), (".5", 0.5)],
)
def test_parse_variants(text, value) -> None:
    assert parse_value(text) == value


def test_parse_rejects_garbage() -> None:
    with pytest.raises(ValueError, match="not a Fortran literal"):
        parse_value("1.2.3")
