# SPDX-License-Identifier: GPL-3.0-or-later
"""``pwgui fermi``: the Fermi surface of a finished workflow (M9 WP4)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any


def add_parser(sub: Any) -> None:
    p = sub.add_parser(
        "fermi",
        help="the Fermi surface of a workflow run with --properties fermi_surface (IFermi)",
        description="Lists the surface band by band: area, mean speed, share of the density of "
        "states, and whether it is closed. Seconds to minutes the first time; stored after that.",
    )
    p.add_argument("workdir", type=Path, help="the workflow's directory")
    p.add_argument("--energy", type=float, default=0.0, metavar="EV", help="from E_F (0)")
    p.add_argument(
        "--interpolation", type=float, metavar="N", help="interpolated k-points per DFT point (5)"
    )
    p.add_argument("--csv", type=Path, metavar="FILE", help="write every triangle and velocity")


def run(args: argparse.Namespace) -> int:
    from pwgui.core.workflow.fermi_data import load_fermi, surface_csv
    from pwgui.errors import PwguiError

    data = load_fermi(args.workdir, args.energy, args.interpolation)
    if not data.ready:
        raise PwguiError(data.error)
    print(f"{data.name}: E_F = {data.fermi_ev:.4f} eV, surface at {data.offset_ev:+.3f} eV")
    print(f"density of states {data.dos:.4f} /(eV cell)")
    print(f"electrons         {data.electrons:.3f} below it, {data.nelec:g} in the cell")
    if data.sheets:
        print("band spin pieces  area (Å⁻²)  speed (10⁵ m/s)  DOS (1/eV)  shape")
    for b in data.bands():
        spin = {1: "-", 2: "up" if b.spin == 0 else "down"}[data.nspin]
        print(
            f"{b.band:4d} {spin:>4} {b.pieces:6d}  {b.area:10.4f}  {b.speed / 1e5:15.3f}  "
            f"{b.dos:10.4f}  {b.topology}"
        )
    for note in data.notes:
        print(f"note: {note}")
    if args.csv is not None:
        args.csv.write_text(surface_csv(data), encoding="utf-8")
        print(f"wrote {args.csv}")
    return 0
