# SPDX-License-Identifier: GPL-3.0-or-later
"""Vendor ideal-gas Shomate fits (NIST Chemistry WebBook, from NIST-JANAF) for ``core/thermo``.

Usage::

    python tools/fetch_thermo.py

Writes ``src/pwgui/core/thermo/data/gases.json`` and ``SOURCE.txt`` beside it. The numbers are
parsed from the WebBook's "Gas Phase Heat Capacity (Shomate Equation)" tables, never typed by
hand. Re-run to refresh; the output is deterministic except for the retrieval date.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "src" / "pwgui" / "core" / "thermo" / "data"
URL = "https://webbook.nist.gov/cgi/cbook.cgi?ID={id}&Units=SI&Mask=1"
JANAF_URL = "https://janaf.nist.gov/tables/{id}.txt"
#: formula -> (WebBook CAS id, JANAF table, element counts)
SPECIES: dict[str, tuple[str, str, dict[str, int]]] = {
    "H2": ("C1333740", "H-050", {"H": 2}),
    "O2": ("C7782447", "O-029", {"O": 2}),
    "N2": ("C7727379", "N-023", {"N": 2}),
    "F2": ("C7782414", "F-054", {"F": 2}),
    "Cl2": ("C7782505", "Cl-073", {"Cl": 2}),
    "CO": ("C630080", "C-093", {"C": 1, "O": 1}),
    "CO2": ("C124389", "C-095", {"C": 1, "O": 2}),
    "H2O": ("C7732185", "H-064", {"H": 2, "O": 1}),
    "NH3": ("C7664417", "H-083", {"N": 1, "H": 3}),
    "CH4": ("C74828", "C-067", {"C": 1, "H": 4}),
}
LETTERS = "ABCDEFGH"


def fetch(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "pwgui-fetch-thermo"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return str(response.read().decode("utf-8", "replace"))


def parse_shomate(html: str) -> list[dict[str, object]]:
    """The gas-phase Shomate table: one dict per temperature range."""
    marker = 'aria-label="Gas Phase Heat Capacity (Shomate Equation)"'
    start = html.find(marker)
    if start < 0:
        raise ValueError("no gas-phase Shomate table")
    table = html[start : html.find("</table>", start)]
    rows: dict[str, list[str]] = {}
    for row in re.findall(r"<tr>(.*?)</tr>", table, re.S):
        head = re.search(r"<th[^>]*>(.*?)</th>", row, re.S)
        if head is None:
            continue
        cells = [
            re.sub(r"<[^>]+>", "", c).strip() for c in re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)
        ]
        rows[re.sub(r"<[^>]+>", "", head.group(1)).strip()] = cells
    ranges = []
    for i, text in enumerate(rows["Temperature (K)"]):
        low, high = (float(x) for x in re.findall(r"[\d.]+", text.replace(" to ", " "))[:2])
        ranges.append(
            {"t_min": low, "t_max": high, "coefficients": [float(rows[k][i]) for k in LETTERS]}
        )
    return ranges


def parse_h298_h0(table: str) -> float:
    """H°(298.15 K) − H°(0 K) in kJ/mol from a JANAF table (its H-H(Tr) column at 0 K)."""
    for line in table.splitlines():
        cells = line.split("\t")
        if cells[0].strip() == "0" and len(cells) > 4:
            value = -float(cells[4])
            if value <= 0:
                break
            return value
    raise ValueError("no H-H(Tr) at 0 K in the JANAF table")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    gases = {}
    for name, (cas, janaf, elements) in SPECIES.items():
        ranges = parse_shomate(fetch(URL.format(id=cas)))
        gases[name] = {
            "elements": elements,
            "webbook_id": cas,
            "janaf_id": janaf,
            "h298_h0": parse_h298_h0(fetch(JANAF_URL.format(id=janaf))),
            "ranges": ranges,
        }
        print(f"{name}: {[(r['t_min'], r['t_max']) for r in ranges]}")
    data = {"format": 2, "gases": gases}
    text = json.dumps(data, indent=1, sort_keys=True) + "\n"
    (OUT / "gases.json").write_text(text, encoding="utf-8")
    digest = hashlib.sha256(text.encode()).hexdigest()
    lines = [
        "Ideal-gas Shomate coefficients (A-H) for the gases in gases.json.",
        "Source: NIST Chemistry WebBook, SRD 69 (https://webbook.nist.gov/chemistry/), from",
        "        M. W. Chase Jr., NIST-JANAF Thermochemical Tables, 4th ed., J. Phys. Chem. Ref.",
        "        Data, Monograph 9 (1998). Parsed from the 'Gas Phase Heat Capacity (Shomate",
        "        Equation)' tables by tools/fetch_thermo.py.",
        "h298_h0: H(298.15 K) - H(0 K) in kJ/mol, from the 0 K row of the NIST-JANAF tables",
        "        (https://janaf.nist.gov/, table janaf_id).",
        "Terms: NIST data are freely available for use with attribution (see the WebBook's",
        "       copyright notice); coefficients are facts, copied unmodified.",
        f"Retrieved: {datetime.now(UTC):%Y-%m-%d}",
        f"sha256(gases.json): {digest}",
    ]
    (OUT / "SOURCE.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
