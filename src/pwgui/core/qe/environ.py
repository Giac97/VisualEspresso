# SPDX-License-Identifier: GPL-3.0-or-later
"""Implicit solvation with Environ (M6 WP6): pw.x surrounded by a dielectric continuum.

Property ``solvation`` = SCF → ``solvvac`` → ``solvent``: the same calculation twice with
Environ's pw.x, in vacuum and in the solvent. The energies' difference is the solvation energy;
for a slab the Fermi levels give the work function in vacuum and in the solvent. Both runs carry
the same correction for the periodic images (``pbc_correction = 'parabolic'``), which replaces the
root's ``assume_isolated`` or dipole correction.

Facts about Environ 3.1.1 in QE 7.5, from real runs and its sources:

- **A pw.x built without Environ accepts ``--environ``, ignores it and ends with JOB DONE.** So its
  build is checked (``Config.find_executable``), and a step's success is ``Environ routines`` in
  the timings, which only Environ prints (core.codes.registry).
- ``environ_type = 'water'`` overrides the surface tension, pressure and cavity of the input
  without a word. PWGui writes ``'input'`` and every number itself; the preset's numbers
  (``environ_type_setup`` in ``input.f90``, not the manual's) give the same energy to 1e-8 Ry.
- ``solvent_mode = 'full'`` adds the core electrons to the density that makes the cavity, or the
  solvent enters the hole at the nuclei of halogens and transition metals. For water it changes the
  energy by 3e-5 Ry, so it is always on.
- The parabolic correction of a molecule needs a cubic cell; that of a slab a normal along a
  Cartesian axis. Its energies agree with QE's Makov–Payne to 1e-5 Ry, for ions too. A molecule may
  cross the cell's boundary; a slab may not (the SCF diverges), so it is centred.
- With this correction the zero of the potential is the vacuum, or the bulk solvent: the work
  function is minus the Fermi energy (4.193 eV for Al(111) in both ways).
- The density-based cavity (SCCS) can make the SCF of a molecule oscillate without end: H₃O⁺
  around 1e-5 Ry, relaxed H₂O around 1e-7 Ry (25 Ry). Soft spheres (SSCS) take 12 to 16
  iterations for both, as in vacuum; slabs converge with SCCS too.
- Forces include the solvent; the stress does not. Post-processing programs and ph.x know
  nothing of it.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from pwgui.core.qe.dipole import MIN_SLAB_VACUUM, vacuum_gaps
from pwgui.core.qe.options import PRECISION_LEVELS, PostOptions, occupied_bands
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.qe.validate import Issue
from pwgui.core.structure.model import Structure
from pwgui.errors import PwguiError
from pwgui.units import RY_BOHR_TO_EV_ANG, RY_EV

#: Environ's input, in the step's directory
ENVIRON_IN = "environ.in"
#: the title of Environ's summary in the output
SUMMARY = "Environ Setup Summary"
#: static permittivity of water at room temperature, as in Environ
WATER = 78.3
#: absolute potential of the standard hydrogen electrode (V, IUPAC)
SHE_V = 4.44
#: less vacuum than this between the images (Å) leaves no bulk solvent
MIN_SOLVENT_ANG = 8.0
SOLVENT_MODELS = ("auto", "sccs", "sscs")
#: settings that belong to other corrections for periodic images
_REPLACED = frozenset(
    {"assume_isolated", "edir", "emaxpos", "eopreg", "eamp"}
    | {"esm_bc", "esm_w", "esm_efield", "esm_nfit"}
)
_REPLACED_CONTROL = frozenset({"tefield", "dipfield", "tstress"})


class EnvironError(PwguiError):
    """An Environ run that cannot be read."""


@dataclass(frozen=True)
class Cavity:
    """Fitted parameters of a cavity in water: surface tension (dyn/cm), pressure (GPa), and the
    density thresholds (SCCS) or the scaling of the radii (SSCS)."""

    surface_tension: float
    pressure: float
    rhomax: float = 0.005
    rhomin: float = 0.0001
    alpha: float = 1.12


#: by model and sign of the charge (Environ's environ_type_setup)
CAVITIES: Mapping[tuple[str, int], Cavity] = {
    ("sccs", 0): Cavity(47.9, -0.36),
    ("sccs", 1): Cavity(5.0, 0.125, rhomax=0.0035, rhomin=0.0002),
    ("sccs", -1): Cavity(0.0, 0.45, rhomax=0.0155, rhomin=0.0024),
    ("sscs", 0): Cavity(50.0, -0.35, alpha=1.12),
    ("sscs", 1): Cavity(50.0, -0.35, alpha=1.10),
    ("sscs", -1): Cavity(50.0, -0.35, alpha=0.98),
}


# ---------------------------------------------------------------------- setup
def total_charge(calc: PwCalculation) -> float:
    return float(calc.get("system", "tot_charge", 0.0) or 0.0)


def open_axes(structure: Structure) -> list[int]:
    """The cell vectors the system does not repeat along: one for a slab, three for a molecule. A
    structure that is periodic everywhere (from a CIF or a pw.x input) is judged by its vacuum."""
    if not all(structure.pbc):
        return [i for i, periodic in enumerate(structure.pbc) if not periodic]
    return [g.axis for g in vacuum_gaps(structure) if g.width_ang >= MIN_SLAB_VACUUM]


def is_slab(structure: Structure) -> bool:
    return len(open_axes(structure)) == 1


def normal_axis(structure: Structure) -> int:
    """The cell vector (0, 1, 2) across a slab."""
    return open_axes(structure)[0]


def cavity_model(calc: PwCalculation, post: PostOptions) -> str:
    """The cavity: ``sccs`` or ``sscs``. Automatic is soft spheres for molecules, whose SCF often
    oscillates with a cavity from the density, and the density for slabs, as the radii are fitted
    to molecules."""
    if post.solvent_model != "auto":
        return post.solvent_model
    return "sccs" if is_slab(calc.structure) else "sscs"


def unsupported(calc: PwCalculation) -> Issue | None:
    """Why no setting of the solvent can help ``calc``."""

    def error(code: str, message: str, where: str = "structure") -> Issue:
        return Issue("error", f"environ.{code}", message, where)

    structure = calc.structure
    periodic = 3 - len(open_axes(structure))
    cell = np.asarray(structure.cell, float)
    if periodic == 3:
        return error("bulk", "A bulk crystal has no surface to solvate: use a molecule or a slab.")
    if periodic == 1:
        return error("wire", "Solvation is set up for molecules and slabs, not for wires.")
    if periodic == 2:
        axis = normal_axis(structure)
        others = [i for i in range(3) if i != axis]
        along = np.flatnonzero(np.abs(cell[axis]) > 1e-4)
        if len(along) != 1 or np.any(np.abs(cell[others][:, along[0]]) > 1e-4):
            return error(
                "axis",
                "Environ needs the slab's normal along x, y or z, and its cell vector across the "
                "vacuum along the normal. Rebuild the slab with PWGui's surface builder.",
            )
        if total_charge(calc):
            return error(
                "charged_slab",
                "A charged slab in a pure solvent needs counter charges (an electrolyte), which "
                "PWGui does not set up.",
                "system.tot_charge",
            )
    else:
        lengths = np.linalg.norm(cell, axis=1)
        metric = cell @ cell.T
        if np.ptp(lengths) > 1e-3 or np.abs(metric - np.diag(np.diag(metric))).max() > 1e-3:
            return error(
                "cubic",
                "Environ corrects for the images of a molecule in cubic cells only: put it in a "
                "cubic box.",
            )
    if calc.get("system", "noncolin", False):
        return error(
            "noncollinear",
            "Solvation with noncollinear spins or spin–orbit coupling is not supported.",
            "system.noncolin",
        )
    return None


def environ_issues(calc: PwCalculation, post: PostOptions) -> list[Issue]:
    blocked = unsupported(calc)
    if blocked is not None:
        return [blocked]
    out: list[Issue] = []
    if post.solvent_model not in SOLVENT_MODELS:
        models = ", ".join(SOLVENT_MODELS)
        message = f"Unknown solvent model {post.solvent_model!r}: use {models}."
        out.append(Issue("error", "environ.model", message, "solvation.model"))
    if not post.solvent_permittivity >= 1:
        message = "The permittivity of a solvent is at least 1 (vacuum); water has 78.3."
        out.append(Issue("error", "environ.permittivity", message, "solvation.permittivity"))
    gaps = vacuum_gaps(calc.structure)
    slab = is_slab(calc.structure)
    axes = [normal_axis(calc.structure)] if slab else [0, 1, 2]
    width = min(gaps[i].width_ang for i in axes)
    if width < MIN_SOLVENT_ANG:
        message = (
            f"Only {width:.1f} Å between the periodic images: use at least "
            f"{MIN_SOLVENT_ANG:g} Å, or the solvent does not reach its bulk between them."
        )
        out.append(Issue("warning", "environ.vacuum", message, "structure"))
    other = abs(post.solvent_permittivity - WATER) > 1e-6
    if (
        other
        and not slab
        and post.solvent_surface_tension is None
        and post.solvent_pressure is None
    ):
        message = (
            "The cavity terms are fitted to water only: for this solvent the energy is the "
            "electrostatic part, unless you set a surface tension and pressure for it."
        )
        out.append(Issue("info", "environ.cavity_terms", message, "solvation.surface_tension"))
    return out


def centred(structure: Structure) -> Structure:
    """A slab moved to the middle of its cell, if it crosses the boundary or lies near it."""
    if not is_slab(structure):
        return structure
    axis = normal_axis(structure)
    shift = -vacuum_gaps(structure)[axis].middle  # the vacuum's middle to the boundary
    shift -= round(shift)
    if abs(shift) < 1e-3:
        return structure
    vector = np.zeros(3)
    vector[axis] = shift
    fractional = (np.asarray(structure.scaled_positions, float) + vector) % 1.0
    return structure.replace(op="centred", positions=fractional @ np.asarray(structure.cell))


def solvated(
    calc: PwCalculation, relax: bool = False, fmax_ry: float | None = None
) -> PwCalculation:
    """``calc`` (an SCF) as Environ's pw.x runs it: without corrections of its own for periodic
    images, and with ``relax`` moving the atoms in the solvent (``fmax_ry``: Ry/bohr)."""
    params: dict[str, dict[str, Any]] = {
        name: {k: v for k, v in values.items() if k not in _REPLACED}
        for name, values in calc.params().items()
        if name not in ("ions", "cell")
    }
    control = {k: v for k, v in params.get("control", {}).items() if k not in _REPLACED_CONTROL}
    control["calculation"] = "relax" if relax else "scf"
    if relax:
        default = PRECISION_LEVELS["normal"].fmax_ev_ang / RY_BOHR_TO_EV_ANG
        control["forc_conv_thr"] = float(f"{fmax_ry or default:.3g}")
        params["ions"] = {"ion_dynamics": "bfgs"}
    params["control"] = control
    return dataclasses.replace(calc, structure=centred(calc.structure), parameters=params)


def environ_text(calc: PwCalculation, post: PostOptions, vacuum: bool = False) -> str:
    """``environ.in`` for ``calc``, in the solvent or in vacuum."""
    slab = is_slab(calc.structure)
    charge = total_charge(calc)
    model = cavity_model(calc, post)
    cavity = CAVITIES[model, int(np.sign(charge))]
    # the fitted cavity terms are for small molecules in water; Environ's own slab example, and
    # another solvent, go without
    fitted = not slab and abs(post.solvent_permittivity - WATER) < 1e-6
    tension, pressure = post.solvent_surface_tension, post.solvent_pressure
    if tension is None:
        tension = cavity.surface_tension if fitted else 0.0
    if pressure is None:
        pressure = cavity.pressure if fitted else 0.0
    if vacuum:
        permittivity, tension, pressure = 1.0, 0.0, 0.0
    else:
        permittivity = post.solvent_permittivity
    # Environ starts once the density is roughly right; the estimated error grows with the size
    threshold = max(0.1, round(0.01 * 2 * occupied_bands(calc), 2))
    axis = 3
    if slab:
        vector = np.asarray(calc.structure.cell, float)[normal_axis(calc.structure)]
        axis = int(np.argmax(np.abs(vector))) + 1
    lines = [
        "&ENVIRON",
        "  environ_type = 'input'",
        "  env_electrostatic = .true.",
        f"  environ_thr = {threshold:g}",
        f"  env_static_permittivity = {permittivity:g}",
        f"  env_surface_tension = {tension:g}",
        f"  env_pressure = {pressure:g}",
        "/",
        "&BOUNDARY",
    ]
    if model == "sccs":
        lines += [
            "  solvent_mode = 'full'",
            f"  rhomax = {cavity.rhomax:g}",
            f"  rhomin = {cavity.rhomin:g}",
        ]
    else:
        lines += [
            "  solvent_mode = 'ionic'",
            "  radius_mode = 'uff'",
            f"  alpha = {cavity.alpha:g}",
        ]
    lines += [
        "/",
        "&ELECTROSTATIC",
        "  pbc_correction = 'parabolic'",
        f"  pbc_dim = {2 if slab else 0}",
        f"  pbc_axis = {axis}",
        "/",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------- results
@dataclass(frozen=True)
class EnvironTerms:
    """Environ's parts of the last total energy (eV)."""

    embedding_ev: float  # interaction with the solvent and the correction for periodic images
    cavitation_ev: float
    pressure_ev: float


_TERMS = {
    "embedding_ev": "electrostatic embedding",
    "cavitation_ev": "cavitation energy",
    "pressure_ev": "PV energy",
}


def read_terms(output: Path) -> EnvironTerms:
    """The terms below the last converged energy of a pw.x output. Raises EnvironError for a run
    without Environ."""
    try:
        text = output.read_text(errors="replace")
    except OSError as exc:
        raise EnvironError(f"{output}: cannot read ({exc}).") from None
    if SUMMARY not in text:
        raise EnvironError(f"{output}: this pw.x ran without Environ, so in vacuum.")
    last = text[text.rfind("\n!") :]
    values = {}
    for name, label in _TERMS.items():
        match = re.search(rf"^\s+{label}\s+=\s+(\S+) Ry", last, re.MULTILINE)
        values[name] = float(match.group(1)) * RY_EV if match else 0.0
    return EnvironTerms(**values)


__all__ = [
    "CAVITIES",
    "ENVIRON_IN",
    "SHE_V",
    "SOLVENT_MODELS",
    "SUMMARY",
    "WATER",
    "Cavity",
    "EnvironError",
    "EnvironTerms",
    "cavity_model",
    "centred",
    "environ_issues",
    "environ_text",
    "is_slab",
    "normal_axis",
    "open_axes",
    "read_terms",
    "solvated",
    "total_charge",
    "unsupported",
]
