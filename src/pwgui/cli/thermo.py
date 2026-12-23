# SPDX-License-Identifier: GPL-3.0-or-later
"""``pwgui thermo``: a phase diagram from finished runs of a project (M5 WP6a)."""

from __future__ import annotations

import argparse
import sys
from typing import Any

import numpy as np

from pwgui.core.thermo.diagram import EV_ANG2_TO_JM2, Diagram
from pwgui.core.thermo.export import write_csv
from pwgui.core.thermo.phases import (
    AxisSpec,
    PhaseDiagramSpec,
    PhaseSpec,
    ReservoirSpec,
)
from pwgui.errors import PwguiError

EPILOG = """\
examples:
  pwgui thermo Pt.pwgui --phase CLEAN:2 --phase O25:2 --phase O50:2 \\
      --reservoir Pt=solid@PTBULK --reservoir O=O2@O2BOX \\
      --temperature 300:900:25 --pressure O=1e-6
  pwgui thermo Pt.pwgui ... --temperature 600 --pressure O=1e-12:1e2:0.5 --csv diagram.csv

--phase ID[:SURFACES[:CORRECTION_EV]]   a finished calculation (id prefix); SURFACES is 2 for a
                                         symmetric slab, 1 for one side, 0 (default) otherwise
--reservoir SPECIES=KIND@ID             KIND: a gas name (O2, H2, N2, CO, CO2, H2O, NH3, CH4,
                                         F2, Cl2), `solid` or `free`; ID is the reference run
--temperature T | T0:T1[:STEP]          Kelvin (default 300)
--pressure [SPECIES=]P | P0:P1[:STEP]   bar; a range has STEP in decades (default 0.5)
--dmu SPECIES=D | D0:D1[:STEP]          Δμ in eV for `free` reservoirs (default step 0.05)
"""


def add_parser(sub: Any) -> None:
    p = sub.add_parser(
        "thermo",
        help="phase diagram of finished runs (ab initio atomistic thermodynamics)",
        description="Which phase has the lowest grand potential at each (T, p, Δμ)?",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("project", help="the .pwgui project")
    p.add_argument("--phase", action="append", default=[], metavar="ID[:S[:CORR]]")
    p.add_argument("--reservoir", action="append", default=[], metavar="SPECIES=KIND@ID")
    p.add_argument("--shift", action="append", default=[], metavar="SPECIES=EV")
    p.add_argument("--temperature", default="300", metavar="T|T0:T1[:STEP]")
    p.add_argument("--pressure", action="append", default=[], metavar="[SPECIES=]P|P0:P1[:STEP]")
    p.add_argument("--dmu", action="append", default=[], metavar="SPECIES=D|D0:D1[:STEP]")
    p.add_argument("--norm", default="area", help="area (default), cell or N:<element>")
    p.add_argument(
        "--limit", action="append", default=[], metavar="ID", help="bulk run bounding the window"
    )
    p.add_argument(
        "--vibrations",
        action="store_true",
        help="add the harmonic vibrational free energy of the solids whose workflow has phonons",
    )
    p.add_argument("--csv", metavar="FILE", help="write the grid (variables, stable phase, Ω)")
    p.add_argument("--save", metavar="NAME", help="keep this diagram in the project")


def _range(text: str, default_step: float, what: str) -> tuple[float, float | None, float]:
    """``a`` → (a, None, step); ``a:b[:step]`` → (a, b, step)."""
    parts = text.split(":")
    try:
        numbers = [float(x) for x in parts]
    except ValueError:
        raise PwguiError(f"{what}: {text!r} is not a number or a range A:B[:STEP].") from None
    if len(numbers) == 1:
        return numbers[0], None, default_step
    if len(numbers) > 3:
        raise PwguiError(f"{what}: {text!r}: use A:B[:STEP].")
    step = numbers[2] if len(numbers) == 3 else default_step
    if step <= 0 or numbers[1] <= numbers[0]:
        raise PwguiError(f"{what}: {text!r}: need A < B and STEP > 0.")
    return numbers[0], numbers[1], step


def _axis(variable: str, rng: tuple[float, float | None, float]) -> AxisSpec | None:
    start, stop, step = rng
    if stop is None:
        return None
    return AxisSpec(variable, start, stop, round((stop - start) / step) + 1)


def _species(item: str, known: list[str], what: str) -> tuple[str, str]:
    name, sep, value = item.partition("=")
    if sep:
        return name.strip(), value.strip()
    if len(known) != 1:
        raise PwguiError(f"{what} {item!r}: name the species (SPECIES=VALUE).")
    return known[0], item


def build_spec(project: Any, args: argparse.Namespace) -> PhaseDiagramSpec:
    phases = []
    for item in [x for a in args.phase for x in a.split(",") if x]:
        ident, *rest = item.split(":")
        if len(rest) > 2:
            raise PwguiError(f"--phase {item!r}: use ID[:SURFACES[:CORRECTION_EV]].")
        rec = project.find_calculation(ident)
        phases.append(
            PhaseSpec(
                rec.id,
                rec.label,
                int(rest[0]) if rest else 0,
                float(rest[1]) if len(rest) > 1 else 0.0,
            )
        )
    if len(phases) < 2:
        raise PwguiError("Give at least two --phase.")
    shifts = {}
    for item in args.shift:
        name, value = _species(item, [], "--shift")
        shifts[name] = float(value)
    reservoirs = []
    for item in args.reservoir:
        head, sep, ref = item.partition("@")
        species, eq, kind = head.partition("=")
        if not (sep and eq):
            raise PwguiError(f"--reservoir {item!r}: use SPECIES=KIND@ID, e.g. O=O2@O2BOX.")
        rec = project.find_calculation(ref)
        gas = None if kind in ("solid", "free") else kind
        reservoirs.append(
            ReservoirSpec(species, "gas" if gas else kind, rec.id, gas, shifts.pop(species, 0.0))
        )
    if shifts:
        raise PwguiError(f"--shift names no reservoir: {', '.join(shifts)}.")
    if not reservoirs:
        raise PwguiError("Give at least one --reservoir.")
    gases = [r.species for r in reservoirs if r.kind == "gas"]
    frees = [r.species for r in reservoirs if r.kind == "free"]
    axes: list[AxisSpec] = []
    fixed: dict[str, float] = {}
    t0, t1, tstep = _range(args.temperature, 25.0, "--temperature")
    temperature = t0
    if (axis := _axis("T", (t0, t1, tstep))) is not None:
        axes.append(axis)
    for item in args.pressure:
        name, value = _species(item, gases, "--pressure")
        rng = _range(value, 0.5, "--pressure")
        if rng[0] <= 0 or (rng[1] is not None and rng[1] <= 0):
            raise PwguiError(f"--pressure {item!r}: pressures are positive (bar).")
        lo, hi = float(np.log10(rng[0])), None if rng[1] is None else float(np.log10(rng[1]))
        # a range's STEP is in decades; the endpoints are pressures
        axis = _axis(f"p.{name}", (lo, hi, rng[2]))
        if axis is not None:
            axes.append(axis)
        else:
            fixed[f"p.{name}"] = lo
    for item in args.dmu:
        name, value = _species(item, frees, "--dmu")
        rng = _range(value, 0.05, "--dmu")
        axis = _axis(f"dmu.{name}", rng)
        if axis is not None:
            axes.append(axis)
        else:
            fixed[f"dmu.{name}"] = rng[0]
    reservoirs = [
        ReservoirSpec(
            **{**vars(r), "fixed": fixed.get(f"p.{r.species}", fixed.get(f"dmu.{r.species}"))}
        )
        for r in reservoirs
    ]
    limits = tuple(project.find_calculation(x).id for x in args.limit)
    return PhaseDiagramSpec(
        args.save or "phase diagram",
        tuple(phases),
        tuple(reservoirs),
        tuple(axes),
        temperature=temperature,
        norm=args.norm,
        limits=limits,
        vibrations=args.vibrations,
    )


def _unit(spec: PhaseDiagramSpec) -> str:
    return "eV/Å²" if spec.norm == "area" else "eV"


def _name(var: str) -> str:
    kind, _, species = var.partition(".")
    return {"T": "T (K)", "p": f"log10 p({species}/bar)", "dmu": f"Δμ({species}) (eV)"}[kind]


def report(d: Diagram) -> None:
    labels = [p.label for p in d.system.phases]
    unit = _unit(d.system.spec)
    if d.system.spec.norm == "area":
        print(f"Ω in {unit} (×{EV_ANG2_TO_JM2:.4f} for J/m²)")
    if len(d.axes) == 1:
        print(f"{_name(d.axes[0])}   stable phase")
        previous = None
        for x, k in zip(d.grids[0], d.stable, strict=True):
            if k != previous:
                print(f"{x:12.4f}   {labels[int(k)]}")
                previous = k
        for c in d.crossings:
            names = {p.id: p.label for p in d.system.phases}
            print(
                f"crossing at {_name(d.axes[0])} = {c.value:.5f}: "
                f"{names[c.below]} | {names[c.above]}, Ω = {c.omega:.5f} {unit}"
            )
        if not d.crossings:
            print("no crossing in this range")
    else:
        counts = np.bincount(d.stable.ravel(), minlength=len(labels))
        print(f"{_name(d.axes[0])} × {_name(d.axes[1])}, {d.stable.size} points")
        for lab, n in zip(labels, counts, strict=True):
            print(f"  {lab}: {100.0 * n / d.stable.size:5.1f}% of the diagram")
        names = {p.id: p.label for p in d.system.phases}
        for b in d.boundaries:
            print(f"  boundary {names[b.phase_a]} | {names[b.phase_b]}: {len(b.points)} points")
    if d.system.limits and not d.window.all():
        outside = 100.0 * (1 - d.window.mean())
        print(f"{outside:.1f}% of the range lies outside the stability window (a bulk phase forms)")


def run(args: argparse.Namespace) -> int:
    from pwgui.core.project.store import Project
    from pwgui.core.thermo.compat import check
    from pwgui.core.thermo.diagram import evaluate
    from pwgui.core.thermo.phases import build_system

    with Project.open(args.project) as project:
        spec = build_spec(project, args)
        system = build_system(project, spec)
        issues = check(system)
        for issue in issues:
            print(issue, file=sys.stderr)
        if any(i.level == "error" for i in issues):
            return 1
        diagram = evaluate(system)
        report(diagram)
        if args.csv:
            write_csv(diagram, args.csv)
            print(f"wrote {args.csv}")
        if args.save:
            print(f"saved diagram {project.add_diagram(spec.to_dict())[:12]}")
    return 0
