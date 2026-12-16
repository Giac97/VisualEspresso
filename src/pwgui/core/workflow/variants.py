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

from pwgui.core.qe.kpoints import KGamma, KMesh, mesh_from_spacing
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.structure import edit
from pwgui.core.structure.model import Structure
from pwgui.errors import StructureError, WorkflowError
from pwgui.units import RY_BOHR_TO_EV_ANG

#: force threshold (eV/Å) of a variant's ionic relaxation: tight, because stresses and energies
#: of strained cells are compared to each other (§0 of M5: Si at 0.005 eV/Å)
DEFAULT_VARIANT_FMAX = 0.005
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

    def to_dict(self) -> dict[str, Any]:
        """JSON values (a step's ``options``); unchanged fields are left out."""
        out: dict[str, Any] = {}
        for f in dataclasses.fields(self):
            value = getattr(self, f.name)
            if value is None or value == f.default:
                continue
            out[f.name] = [list(row) for row in value] if f.name == "strain" else value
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
        return cls(**values)


def variant_structure(structure: Structure, options: VariantOptions) -> Structure:
    """``structure`` deformed as ``options`` says (strain, then volume)."""
    out = structure
    if options.strain is not None:
        out = edit.strained(out, options.strain)
    if options.volume_scale is not None:
        out = edit.volume_scaled(out, options.volume_scale)
    return out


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
    kpoints = parent.kpoints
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
