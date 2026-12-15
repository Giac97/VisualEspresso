# SPDX-License-Identifier: GPL-3.0-or-later
"""Fortran namelist literals: deterministic formatting (writer) and parsing (tests, overrides)."""

from __future__ import annotations

import math
import re

Value = bool | int | float | str

_INT = re.compile(r"^[+-]?\d+$")
_REAL = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([dDeEqQ][+-]?\d+)?$")
_LOGICAL = {".true.": True, ".false.": False, ".t.": True, ".f.": False, "t": True, "f": False}


def format_real(value: float) -> str:
    """12 significant digits, always with a ``.`` or exponent: 40 → ``40.0``, 2e-9 → ``2.0d-9``."""
    if not math.isfinite(value):
        raise ValueError(f"cannot write {value!r} to a Fortran namelist")
    text = f"{value:.12g}"
    if "e" in text:
        mantissa, exponent = text.split("e")
        text = f"{mantissa if '.' in mantissa else mantissa + '.0'}d{int(exponent)}"
    elif "." not in text:
        text += ".0"
    return "0.0" if text in ("-0.0", "-0.0d0") else text


def format_value(value: Value, type_: str | None = None) -> str:
    """Namelist literal for ``value``. ``type_`` (schema type) makes ``40`` a REAL ``40.0``."""
    kind = (type_ or "").upper()
    if isinstance(value, bool):
        return ".true." if value else ".false."
    if isinstance(value, int) and kind != "REAL":
        return str(value)
    if isinstance(value, int | float):
        return format_real(float(value))
    if isinstance(value, str):
        return "'" + value.replace("'", "''") + "'"
    raise TypeError(f"cannot write a {type(value).__name__} to a Fortran namelist")


def parse_value(text: str) -> Value:
    """Inverse of :func:`format_value` (also accepts ``1.d-6``, ``T``/``F``, double quotes)."""
    raw = text.strip()
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "'\"":
        quote = raw[0]
        return raw[1:-1].replace(quote * 2, quote)
    low = raw.lower()
    if low in _LOGICAL:
        return _LOGICAL[low]
    if _INT.match(raw):
        return int(raw)
    if _REAL.match(raw):
        return float(re.sub(r"[dDqQ]", "e", raw))
    raise ValueError(f"not a Fortran literal: {text!r}")


__all__ = ["Value", "format_real", "format_value", "parse_value"]
