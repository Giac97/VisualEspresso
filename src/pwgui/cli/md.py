# SPDX-License-Identifier: GPL-3.0-or-later
"""``pwgui md``: temperature, g(r) and diffusion of a molecular-dynamics run (M7 WP3)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from pwgui.errors import PwguiError


def add_parser(sub: Any) -> None:
    p = sub.add_parser(
        "md",
        help="analyse a molecular-dynamics run: temperature, g(r), mean square displacement",
        description="Averages leave out the start of the run (--skip). A diffusion coefficient is "
        "given only when the displacements grow linearly with time.",
    )
    p.add_argument("run", help="a run directory, a pw.out, or an id in --project")
    p.add_argument("--project", type=Path, metavar="P", help="the .pwgui project of the run")
    p.add_argument("--skip", type=float, metavar="PS", help="equilibration left out (20%%)")
    p.add_argument("--rmax", type=float, metavar="ANG", help="largest distance of g(r)")
    p.add_argument("--fit", metavar="A:B", help="lags of the diffusion fit in ps (5 to 20%%)")
    p.add_argument("--csv", type=Path, metavar="DIR", help="write traces.csv, rdf.csv, msd.csv")
    p.add_argument("--xyz", type=Path, metavar="FILE", help="write the frames as extended XYZ")


def _window(text: str | None) -> tuple[float, float] | None:
    if text is None:
        return None
    try:
        a, b = (float(x) for x in text.split(":"))
    except ValueError:
        raise PwguiError(f"--fit {text!r}: use A:B in ps, e.g. 0.5:2.") from None
    return a, b


def run(args: argparse.Namespace) -> int:
    from pwgui.core import md

    pbc = (True, True, True)
    workdir = Path(args.run)
    if args.project is not None:
        from pwgui.core.project.store import Project

        with Project.open(args.project) as project:
            rec = project.find_calculation(args.run)
            workdir = rec.workdir
            pbc = project.get_structure(rec.structure_id).pbc
    whole = md.load_trajectory(workdir, pbc)
    skip = md.DEFAULT_SKIP * whole.duration if args.skip is None else args.skip
    t = whole.after(skip)
    found = md.averages(t)
    atoms = len(t.elements)
    print(
        f"{len(whole)} steps, {whole.duration:.3f} ps, {atoms} atoms; first {skip:.3f} ps skipped"
    )
    print(
        f"temperature  {found.temperature:.1f} K, fluctuation {found.temperature_std:.1f} K "
        f"(canonical: {found.expected_std:.1f} K)"
    )
    if found.pressure is not None:
        print(f"pressure     {found.pressure:.2f} GPa (without the motion of the ions)")
    if t.cell_moves:
        print(f"volume       {found.volume / atoms:.3f} Å³/atom")
    if found.drift_mev_atom_ps is not None:
        print(f"energy drift {found.drift_mev_atom_ps:+.2f} meV/atom per ps")
    distributions = [md.pair_distribution(t, pair, args.rmax) for pair in md.pairs(t)]
    for p in distributions:
        if (peak := p.first_peak) is not None:
            print(f"g(r) {'-'.join(p.pair):<8} highest at {peak[0]:.2f} Å ({peak[1]:.2f})")
    moves = md.displacements(t, _window(args.fit))
    for d in moves:
        print(f"{d.element:<4} {md.displacement_text(d)}")
    for note in md.notes(whole, skip):
        print(f"note: {note}")
    if args.csv is not None:
        args.csv.mkdir(parents=True, exist_ok=True)
        (args.csv / "traces.csv").write_text(md.traces_csv(whole), encoding="utf-8")
        (args.csv / "rdf.csv").write_text(md.distributions_csv(distributions), encoding="utf-8")
        if moves:
            (args.csv / "msd.csv").write_text(md.displacements_csv(moves), encoding="utf-8")
        print(f"wrote {args.csv}")
    if args.xyz is not None:
        md.write_xyz(whole, args.xyz)
        print(f"wrote {args.xyz}")
    return 0
