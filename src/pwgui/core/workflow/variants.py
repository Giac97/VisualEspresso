# SPDX-License-Identifier: GPL-3.0-or-later
"""Variant steps (M5 WP1, decision D1): pw.x runs of a parent's final structure and settings with
changes, for scans (convergence, equation of state, elastic constants).

A variant starts from scratch: it does not read its parent's outdir. Its changes
(:class:`VariantOptions`) are a strain or a volume factor on the parent's final structure, other
cutoffs or another k-spacing, and a relaxation of the ions at fixed cell (decision D3: strained
cells must relax their ions, or Si's C44 is a third too high). Every variant computes stress and
forces, which the scans' fits read.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pwgui.core.qe.kpoints import KGamma, KMesh, KPoints, mesh_from_spacing
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.structure import build, edit
from pwgui.core.structure.model import Structure
from pwgui.errors import StructureError, WorkflowError
from pwgui.units import RY_BOHR_TO_EV_ANG

#: force threshold (eV/Å) of a variant's ionic relaxation: tight, because stresses and energies
#: of strained cells are compared to each other (§0 of M5: Si at 0.005 eV/Å)
DEFAULT_VARIANT_FMAX = 0.005
#: electronic convergence (Ry) per atom of a run with a displaced atom. The forces are tiny: 1e-10
#: for 16 atoms of Si left a phonon at L 1 cm⁻¹ off, 1e-14 gives ph.x's frequencies to 0.05.
DISPLACED_CONV_THR_RY = 1e-15
#: the same with every atom displaced: larger forces, fitted by least squares
RANDOM_CONV_THR_RY = 1e-14
#: control variables of the parent that a variant sets itself
_MANAGED_CONTROL = frozenset(
    {"calculation", "forc_conv_thr", "etot_conv_thr", "nstep", "dt", "tstress", "tprnfor"}
)


#: a symmetric 3×3 strain, row by row
Tensor = tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]


def _tensor(eps: Any) -> Tensor:
    m = np.asarray(eps, dtype=float)
    rows = [(float(m[i, 0]), float(m[i, 1]), float(m[i, 2])) for i in range(3)]
    return (rows[0], rows[1], rows[2])


@dataclass(frozen=True)
class VariantOptions:
    """What a variant changes. ``strain`` is a symmetric 3×3 tensor (lattice vectors become
    (1 + ε)·a); ``volume_scale`` multiplies the volume. Cutoffs in Ry (as pw.x writes them),
    ``kspacing`` in Å⁻¹ including 2π. None keeps the parent's value; the parent's k-mesh is kept
    unless ``kspacing`` is set, so a scan over strains or volumes uses one mesh."""

    strain: Tensor | None = None
    volume_scale: float | None = None
    ecutwfc_ry: float | None = None
    ecutrho_ry: float | None = None
    kspacing: float | None = None
    relax_ions: bool = False
    fmax_ev_ang: float = DEFAULT_VARIANT_FMAX
    #: repeats of the cell; the k-mesh is divided by them
    supercell: tuple[int, int, int] | None = None
    #: atom of the parent's cell (one image of it moves) and its displacement (Å, Cartesian)
    displaced_atom: int | None = None
    displacement: tuple[float, float, float] | None = None
    #: every atom moved this far (Å) in a random direction (:func:`random_displacements`)
    random_distance: float | None = None
    random_seed: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON values (a step's ``options``); unchanged fields are left out."""
        out: dict[str, Any] = {}
        for f in dataclasses.fields(self):
            value = getattr(self, f.name)
            if value is None or value == f.default:
                continue
            if f.name == "strain":
                value = [list(row) for row in value]
            out[f.name] = list(value) if isinstance(value, tuple) else value
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> VariantOptions:
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(data) - names)
        if unknown:
            raise WorkflowError(f"Unknown variant option(s): {', '.join(unknown)}.")
        values = dict(data)
        strain = values.get("strain")
        if strain is not None:
            eps = np.asarray(strain, dtype=float)
            if eps.shape == (6,):
                eps = edit.voigt_strain(eps)
            if eps.shape != (3, 3):
                raise WorkflowError("A variant's strain is a 3×3 tensor or a Voigt 6-vector.")
            values["strain"] = _tensor(eps)
        for name, kind in (("supercell", int), ("displacement", float)):
            if (row := values.get(name)) is not None:
                if len(row) != 3:
                    raise WorkflowError(f"A variant's {name} has three values, not {len(row)}.")
                values[name] = tuple(kind(x) for x in row)
        if (values.get("displacement") is None) != (values.get("displaced_atom") is None):
            raise WorkflowError("A displacement needs an atom, and an atom a displacement.")
        if (values.get("random_distance") is None) != (values.get("random_seed") is None):
            raise WorkflowError("Random displacements need a distance and a seed.")
        return cls(**values)


def variant_structure(structure: Structure, options: VariantOptions) -> Structure:
    """``structure`` deformed as ``options`` says (strain, then volume)."""
    out = structure
    if options.strain is not None:
        out = edit.strained(out, options.strain)
    if options.volume_scale is not None:
        out = edit.volume_scaled(out, options.volume_scale)
    unit = out
    if options.supercell is not None:
        out = build.supercell(out, options.supercell)
    if options.displaced_atom is not None and options.displacement is not None:
        if not 0 <= options.displaced_atom < unit.nat:
            raise WorkflowError(f"There is no atom {options.displaced_atom + 1} to displace.")
        index = image_of(unit, out, options.displaced_atom)
        out = edit.translate(out, [index], options.displacement)
    if options.random_distance is not None and options.random_seed is not None:
        moves = random_displacements(out.nat, options.random_distance, options.random_seed)
        out = out.replace(op="displaced", positions=out.positions + moves)
    return out


def random_displacements(nat: int, distance: float, seed: int) -> NDArray[np.float64]:
    """``distance`` in a random direction for each atom. The same seed gives the same displacements
    with every version of numpy: ``RandomState`` is frozen, the newer generators are not."""
    vectors = np.random.RandomState(seed).normal(size=(nat, 3))
    return np.asarray(distance * vectors / np.linalg.norm(vectors, axis=1)[:, None])


def image_of(unit: Structure, supercell: Structure, atom: int) -> int:
    """The atom of ``supercell`` that is where ``atom`` of ``unit`` is."""
    target = unit.positions[atom] @ np.linalg.inv(supercell.cell)
    delta = supercell.scaled_positions - target
    delta -= np.round(delta)
    return int(np.argmin(np.linalg.norm(delta @ supercell.cell, axis=1)))


def _repeat_settings(
    system: dict[str, Any], kpoints: KPoints, repeats: tuple[int, int, int]
) -> KPoints:
    """Settings of the cell made those of its supercell: extensive values are multiplied, FFT
    grids left to pw.x, meshes in reciprocal space divided (rounded up)."""
    n = int(np.prod(repeats))
    for name in ("nbnd", "tot_charge", "tot_magnetization"):
        value = system.get(name)
        if value is not None and not (name == "tot_magnetization" and value < 0):  # -1: free
            system[name] = value * n
    for axis, repeat in enumerate(repeats, start=1):
        for name in (f"nr{axis}", f"nr{axis}s"):
            system.pop(name, None)
        if f"nqx{axis}" in system:
            system[f"nqx{axis}"] = -(-int(system[f"nqx{axis}"]) // repeat)
    if isinstance(kpoints, KMesh):
        mesh = [-(-m // r) for m, r in zip(kpoints.mesh, repeats, strict=True)]
        return KMesh((mesh[0], mesh[1], mesh[2]), kpoints.shift)
    if isinstance(kpoints, KGamma):
        return kpoints
    raise WorkflowError("A supercell needs a k-point mesh, not a list of k-points.")


def variant_calculation(
    parent: PwCalculation, structure: Structure, options: VariantOptions | Mapping[str, Any]
) -> PwCalculation:
    """The variant of ``parent`` on its final ``structure``: an SCF (or, with ``relax_ions``, a
    relaxation of the ions at fixed cell) with stress and forces. Raises WorkflowError when the
    options cannot be applied."""
    if not isinstance(options, VariantOptions):
        options = VariantOptions.from_dict(options)
    try:
        deformed = variant_structure(structure, options)
    except StructureError as exc:
        raise WorkflowError(f"Cannot deform the structure for this variant: {exc}") from None
    params = {nl: dict(v) for nl, v in parent.params().items() if nl not in ("ions", "cell")}
    control = {k: v for k, v in params.get("control", {}).items() if k not in _MANAGED_CONTROL}
    control["calculation"] = "scf"
    control["tstress"] = True
    control["tprnfor"] = True
    if options.relax_ions:
        if options.fmax_ev_ang <= 0:
            raise WorkflowError("A variant's force threshold must be positive (eV/Å).")
        control["calculation"] = "relax"
        control["forc_conv_thr"] = float(f"{options.fmax_ev_ang / RY_BOHR_TO_EV_ANG:.3g}")
        params["ions"] = {"ion_dynamics": "bfgs"}
    params["control"] = control
    system = params.setdefault("system", {})
    if options.ecutwfc_ry is not None:
        system["ecutwfc"] = float(options.ecutwfc_ry)
    if options.ecutrho_ry is not None:
        system["ecutrho"] = float(options.ecutrho_ry)
    if (
        options.displacement is not None or options.random_distance is not None
    ):  # small forces: they need a tight convergence
        electrons = params.setdefault("electrons", {})
        conv_thr = electrons.get("conv_thr")
        per_atom = DISPLACED_CONV_THR_RY if options.displacement is not None else RANDOM_CONV_THR_RY
        if isinstance(conv_thr, int | float):  # the parent's belongs to its number of atoms
            per_atom = min(per_atom, conv_thr / structure.nat)
        electrons["conv_thr"] = float(f"{per_atom * deformed.nat:.2g}")
    kpoints = parent.kpoints
    if options.supercell is not None:
        kpoints = _repeat_settings(system, kpoints, options.supercell)
    if options.kspacing is not None:
        if options.kspacing <= 0:
            raise WorkflowError("A variant's k-spacing must be positive (Å⁻¹).")
        mesh = mesh_from_spacing(deformed.cell, options.kspacing, deformed.pbc)
        shift = kpoints.shift if isinstance(kpoints, KMesh) else (0, 0, 0)
        kpoints = KGamma() if mesh == (1, 1, 1) and not any(deformed.pbc) else KMesh(mesh, shift)
    return dataclasses.replace(parent, structure=deformed, parameters=params, kpoints=kpoints)


def describe(options: VariantOptions | Mapping[str, Any]) -> str:
    """A short label for a variant: "strain e1 +0.50 %", "V × 0.97", "ecutwfc 40 Ry", …"""
    if not isinstance(options, VariantOptions):
        options = VariantOptions.from_dict(options)
    parts: list[str] = []
    if options.strain is not None:
        eps = np.asarray(options.strain)
        voigt = [eps[0, 0], eps[1, 1], eps[2, 2], 2 * eps[1, 2], 2 * eps[0, 2], 2 * eps[0, 1]]
        nonzero = [f"e{i + 1} {v * 100:+.2f} %" for i, v in enumerate(voigt) if abs(v) > 1e-12]
        parts.append("strain " + ", ".join(nonzero) if nonzero else "no strain")
    if options.volume_scale is not None:
        parts.append(f"V × {options.volume_scale:.4g}")
    if options.ecutwfc_ry is not None:
        parts.append(f"ecutwfc {options.ecutwfc_ry:g} Ry")
    if options.ecutrho_ry is not None:
        parts.append(f"ecutrho {options.ecutrho_ry:g} Ry")
    if options.kspacing is not None:
        parts.append(f"k-spacing {options.kspacing:g} Å⁻¹")
    if options.relax_ions:
        parts.append("ions relaxed")
    if options.supercell is not None:
        parts.append("{}×{}×{} cells".format(*options.supercell))
    if options.displaced_atom is not None and options.displacement is not None:
        shift = ", ".join(f"{x:+.4f}" for x in options.displacement)
        parts.append(f"atom {options.displaced_atom + 1} moved by ({shift}) Å")
    if options.random_distance is not None:
        parts.append(
            f"all atoms moved by {options.random_distance:g} Å (seed {options.random_seed})"
        )
    return ", ".join(parts) or "unchanged"


def strain_steps(
    voigt_patterns: Sequence[Sequence[float]], magnitudes: Sequence[float]
) -> list[VariantOptions]:
    """Variants for every pattern (Voigt direction) at every magnitude, without relaxation."""
    out = []
    for pattern in voigt_patterns:
        direction = np.asarray(pattern, dtype=float)
        for m in magnitudes:
            out.append(VariantOptions(strain=_tensor(edit.voigt_strain(direction * float(m)))))
    return out


__all__ = [
    "DEFAULT_VARIANT_FMAX",
    "VariantOptions",
    "describe",
    "strain_steps",
    "variant_calculation",
    "variant_structure",
]
