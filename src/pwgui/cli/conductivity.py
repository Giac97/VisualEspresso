# SPDX-License-Identifier: GPL-3.0-or-later
"""``pwgui conductivity``: thermal conductivity of a ``--study phono3py`` run (M9 WP2)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pwgui.errors import PwguiError

if TYPE_CHECKING:
    from pwgui.core.workflow.conductivity import ConductivitySettings

SIZES_NM = (10, 100, 1000)


def add_parser(sub: Any) -> None:
    p = sub.add_parser(
        "conductivity",
        help="lattice thermal conductivity of a finished --study phono3py (phono3py)",
        description="Computed the first time (seconds to minutes), stored after that. Compare "
        "meshes, supercells and numbers of runs before trusting a value.",
    )
    p.add_argument("workdir", type=Path, help="the study's directory")
    p.add_argument("--mesh", type=int, nargs=3, metavar=("A", "B", "C"), help="q-points")
    p.add_argument(
        "--exact",
        action="store_true",
        help="solve the linearized Boltzmann equation (slower) instead of the relaxation-time "
        "approximation",
    )
    p.add_argument("--no-isotopes", action="store_true", help="an isotopically pure crystal")
    p.add_argument(
        "--zt",
        type=Path,
        metavar="DIR",
        help="with the results of this --properties transport workflow (BoltzTraP2): the best "
        "figure of merit of holes and electrons, for the relaxation time --tau",
    )
    p.add_argument("--tau", type=float, metavar="FS", help="relaxation time of the carriers, fs")
    p.add_argument("--csv", type=Path, metavar="FILE", help="write the tensors")


def run(args: argparse.Namespace) -> int:
    from pwgui.core.workflow.conductivity import ConductivitySettings

    settings = ConductivitySettings(
        tuple(args.mesh) if args.mesh else None,
        "exact" if args.exact else "rta",
        not args.no_isotopes,
    )
    if (args.zt is None) != (args.tau is None):
        raise PwguiError("ZT needs both --zt DIR and --tau FS: BoltzTraP2 does not compute τ.")
    code = show(args.workdir, settings, args.csv)
    if code == 0 and args.zt is not None:
        _print_merit(args.workdir, args.zt, args.tau)
    return code


def _print_merit(workdir: Path, transport: Path, tau_fs: float) -> None:
    import numpy as np

    from pwgui.core.workflow.figure_of_merit import figure_of_merit, lattice_at, load_lattice
    from pwgui.core.workflow.transport_data import load_transport

    data = load_transport(transport)
    if data.temperatures is None or data.n is None or data.mu_ev is None:
        raise PwguiError(data.error)
    lattice = load_lattice(workdir, transport).result
    assert lattice is not None
    zt = figure_of_merit(data, tau_fs * 1e-15, lattice_at(lattice, data.temperatures))
    average = zt.mean(axis=-1)
    print(f"Best figure of merit ZT with tau = {tau_fs:g} fs (an assumption), over the doping:")
    print("      T (K)      holes  at e/cell   electrons  at e/cell")
    for t, temperature in enumerate(data.temperatures):
        if np.isnan(average[t]).any():
            print(f"  {temperature:9g}  outside the temperatures of the lattice conductivity")
            continue
        cells = []
        for carriers in (data.n[t] > 0, data.n[t] < 0):
            best = int(np.argmax(np.where(carriers, average[t], -1.0)))
            cells.append(f"{average[t, best]:10.3g} {data.n[t, best]:+10.2g}")
        print(f"  {temperature:9g} {cells[0]}  {cells[1]}")


def show(
    workdir: Path, settings: ConductivitySettings | None = None, csv: Path | None = None
) -> int:
    from pwgui.core.workflow.conductivity import conductivity_csv, load

    data = load(workdir, settings)
    result = data.result
    if result is None:
        print(f"Thermal conductivity: {data.error}", file=sys.stderr)
        return 1
    cells = "x".join(map(str, data.supercell))
    mesh = "x".join(map(str, result.mesh))
    how = "exact solution" if data.settings.method == "exact" else "relaxation-time approximation"
    print(f"Lattice thermal conductivity, W/(m K) ({data.runs} runs of {cells} cells)")
    print(f"  {how}, {mesh} q-points")
    print("      T (K)    average         xx         yy         zz")
    for i, t in enumerate(result.temperatures):
        if t in (100, 200, 300, 500, 800, 1000):
            values = " ".join(f"{x:10.4g}" for x in (result.average[i], *result.tensor[i, :3]))
            print(f"  {t:9g} {values}")
    paths, total = result.cumulative(result.at(300))
    for size in SIZES_NM:
        part = float(total[paths <= size][-1]) if (paths <= size).any() else 0.0
        print(f"  at 300 K, mean free paths below {size} nm carry {100 * part / total[-1]:.0f} %")
    for note in data.notes:
        print(f"note: {note}", file=sys.stderr)
    if csv is not None:
        csv.write_text(conductivity_csv(result), encoding="utf-8")
        print(f"wrote {csv}")
    return 0
