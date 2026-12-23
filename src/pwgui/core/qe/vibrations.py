# SPDX-License-Identifier: GPL-3.0-or-later
"""Vibrations of a molecule in a box (M6 WP3): ph.x at Γ, then PWGui's own projection.

ph.x writes the force constants, ε∞ and the Born charges to ``<prefix>.dyn``. A finite basis and
real-space grid break the invariance under translations and rotations, which mixes a molecule's
soft modes with its rigid motions. Here those six (linear molecules: five) motions are projected
out of the mass-weighted force constants (Eckart conditions). dynmat.x's ``asr = 'zero-dim'``
corrects the force constants instead, and spoils real modes when the error is large: the bend of
water at 40 Ry went from 1617 to 1404 cm⁻¹, the projection gives 1617.

Infrared intensities come from the Born charges, so they need fixed occupations.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pwgui.core.qe import phonon
from pwgui.core.qe.kpoints import KGamma, KMesh
from pwgui.core.qe.options import PostOptions
from pwgui.core.qe.phonon import CM1_EV, PhononError
from pwgui.core.qe.pw_input import DEFAULT_OUTDIR, DEFAULT_PREFIX, PwCalculation
from pwgui.core.qe.validate import Issue
from pwgui.units import AMU_RY, BOHR_ANG, RY_EV

#: e·Å in debye, as in QE's dynmat_sub.f90
E_ANG_DEBYE = 4.80324
#: infrared intensity: (D/Å)²/amu in km/mol
IR_KM_MOL = 42.2561
#: rigid motions found above this (cm⁻¹) mean cutoffs too low for soft modes
MAX_RIGID_CM1 = 150.0


# ====================================================================== setup
def vibration_root(calc: PwCalculation) -> PwCalculation:
    """The SCF below ph.x: tightly converged, and Γ as a 1×1×1 mesh (ph.x refuses the Γ tricks)."""
    calc = phonon.phonon_root(calc)
    if isinstance(calc.kpoints, KGamma):
        calc = dataclasses.replace(calc, kpoints=KMesh((1, 1, 1)))
    return calc


def vibration_issues(scf: PwCalculation, post: PostOptions) -> list[Issue]:
    issues = [i for i in phonon.phonon_issues(scf, post, molecule=True) if i.code != "phonon.metal"]
    if scf.structure.nat < 2:
        issues.append(
            Issue("error", "vibrations.atom", "A single atom has no vibrations.", "structure")
        )
    if not (isinstance(scf.kpoints, KMesh) and tuple(scf.kpoints.mesh) == (1, 1, 1)):
        issues.append(
            Issue(
                "error",
                "vibrations.kpoints",
                "Vibrations are computed for a molecule in a box: use the Γ point only. For a "
                "crystal choose Phonons.",
                "kpoints",
            )
        )
    if phonon.is_metal(scf):
        issues.append(
            Issue(
                "warning",
                "vibrations.no_infrared",
                "With smearing ph.x computes no Born charges: no infrared intensities. Use "
                "fixed occupations for a molecule with a gap.",
                "system.occupations",
            )
        )
    return issues


def ph_text(
    scf: PwCalculation,
    post: PostOptions,
    outdir: str,
    extra: Mapping[str, Any] | None = None,
    recover: bool = False,
) -> str:
    """``ph.in`` for Γ only, with ε∞ and Z* where ph.x can compute them."""
    prefix = str(scf.get("control", "prefix", DEFAULT_PREFIX))
    managed: dict[str, Any] = {
        "prefix": prefix,
        "outdir": outdir or DEFAULT_OUTDIR,
        "fildyn": phonon.file_names(prefix)["fildyn"],
        "epsil": not phonon.is_metal(scf),
    }
    if recover:
        managed["recover"] = True
    values = {"tr2_ph": float(post.phonon_tr2)}
    text = phonon.namelist_text("INPUTPH", managed, values, extra or {})
    return "Vibrations at the zone centre\n" + text + "0.0 0.0 0.0\n"


# ====================================================================== results
@dataclass(frozen=True, eq=False)
class GammaMatrix:
    """What ph.x wrote for q = 0."""

    masses: NDArray[np.float64]  # amu, per atom
    positions: NDArray[np.float64]  # Å (nat, 3)
    cell: NDArray[np.float64]  # Å
    force_constants: NDArray[np.float64]  # Ry/bohr² (3 nat, 3 nat), symmetric
    born: NDArray[np.float64] | None  # e (nat, 3, 3): electric field, then displacement


_NUMBER = r"[-+]?\d+\.\d*(?:[EeDd][-+]?\d+)?"


def _rows(lines: list[str], start: int, columns: int) -> NDArray[np.float64]:
    rows = [[float(x) for x in re.findall(_NUMBER, lines[start + r])] for r in range(3)]
    out = np.array(rows, float)
    if out.shape != (3, columns):
        raise ValueError(f"line {start + 1}: expected a 3×{columns} block")
    return out


def read_gamma_matrix(path: Path) -> GammaMatrix:
    """Read ph.x's text dynamical matrix file for q = 0 (``write_dyn_on_file``)."""
    try:
        lines = path.read_text().splitlines()
        head = lines[2].split()
        ntyp, nat, ibrav = (int(x) for x in head[:3])
        alat = float(head[3]) * BOHR_ANG
        if ibrav != 0:
            raise ValueError(f"ibrav = {ibrav}, expected 0")
        cell = _rows(lines, 4, 3) * alat
        i = 7
        type_mass = [float(lines[i + t].rsplit("'", 1)[1]) / AMU_RY for t in range(ntyp)]
        i += ntyp
        atoms = [lines[i + a].split() for a in range(nat)]
        masses = np.array([type_mass[int(a[1]) - 1] for a in atoms])
        positions = np.array([[float(x) for x in a[2:5]] for a in atoms]) * alat
        i = next(k for k in range(i + nat, len(lines)) if "q = (" in lines[k])
        if np.any(np.abs(np.array(re.findall(_NUMBER, lines[i]), float)) > 1e-9):
            raise ValueError("the q-point is not Γ")
        i += 2
        c = np.zeros((3 * nat, 3 * nat))
        for _ in range(nat * nat):
            a, b = (int(x) - 1 for x in lines[i].split())
            c[3 * a : 3 * a + 3, 3 * b : 3 * b + 3] = _rows(lines, i + 1, 6)[:, ::2]
            i += 4
        born = None
        charges = [k for k, line in enumerate(lines) if "Effective Charges E-U" in line]
        if charges:
            at = [k for k in range(charges[0], len(lines)) if "atom #" in lines[k]][:nat]
            born = np.array([_rows(lines, k + 1, 3) for k in at])
            if len(born) != nat:
                raise ValueError("incomplete effective charges")
    except (OSError, ValueError, IndexError, StopIteration) as exc:
        raise PhononError(f"{path}: cannot read ph.x's dynamical matrix ({exc}).") from None
    return GammaMatrix(masses, positions, cell, (c + c.T) / 2, born)


def whole_molecule(positions: NDArray[np.float64], cell: NDArray[np.float64]) -> Any:
    """``positions`` with every atom at its image nearest to the atoms already placed: a molecule
    across the box's boundary would get wrong rotations."""
    shifts = np.array(np.meshgrid(*[[-1, 0, 1]] * 3, indexing="ij")).reshape(3, -1).T @ cell
    out = positions.copy()
    placed = [0]
    left = list(range(1, len(positions)))
    while left:
        images = out[left][:, None, None, :] + shifts[None, :, None, :] - out[placed][None, None]
        distance = np.linalg.norm(images, axis=-1)
        k, shift, _ = np.unravel_index(int(np.argmin(distance)), distance.shape)
        atom = left.pop(int(k))
        out[atom] += shifts[shift]
        placed.append(atom)
    return out


@dataclass(frozen=True, eq=False)
class MolecularModes:
    """The vibrations of a molecule, lowest first (imaginary ones negative)."""

    frequencies_cm1: NDArray[np.float64]
    displacements: NDArray[np.float64]  # (modes, nat, 3), Cartesian, each of unit length
    infrared: NDArray[np.float64] | None  # km/mol
    #: what the rigid motions got (cm⁻¹, signed): zero for converged cutoffs
    rigid_cm1: NDArray[np.float64]

    @property
    def zero_point_ev(self) -> float:
        """½ Σ ħω of the real modes."""
        return float(np.sum(self.frequencies_cm1[self.frequencies_cm1 > 0]) * CM1_EV / 2)

    @property
    def imaginary(self) -> bool:
        return bool(np.any(self.frequencies_cm1 < phonon.IMAGINARY_CM1))


def _wavenumbers(eigenvalues: NDArray[np.float64]) -> NDArray[np.float64]:
    """ω² (Ry²) → cm⁻¹, negative for imaginary modes."""
    out = np.sign(eigenvalues) * np.sqrt(np.abs(eigenvalues)) * RY_EV / CM1_EV
    return np.asarray(out, float)


def _rigid_motions(masses: NDArray[np.float64], r: NDArray[np.float64]) -> NDArray[np.float64]:
    """Orthonormal mass-weighted translations and rotations, as columns."""
    root = np.sqrt(masses)[:, None]
    r = r - (masses[:, None] * r).sum(axis=0) / masses.sum()
    motions = [(np.eye(3)[k] * root).ravel() for k in range(3)]
    inertia = (masses * (r**2).sum(axis=1)).sum() * np.eye(3) - (masses[:, None] * r).T @ r
    moments, axes = np.linalg.eigh(inertia)
    motions += [
        (np.cross(axes[:, k], r) * root).ravel()
        for k in range(3)
        if moments[k] > 1e-4 * moments[-1]  # a linear molecule has two rotations
    ]
    return np.linalg.qr(np.array(motions).T)[0]


def molecular_modes(matrix: GammaMatrix) -> MolecularModes:
    """Frequencies, displacements and infrared intensities with the rigid motions removed."""
    nat = len(matrix.masses)
    if nat < 2:
        raise PhononError("A single atom has no vibrations.")
    root = np.repeat(np.sqrt(matrix.masses * AMU_RY), 3)
    dynamical = matrix.force_constants / np.outer(root, root)
    rigid = _rigid_motions(matrix.masses, whole_molecule(matrix.positions, matrix.cell))
    n = rigid.shape[1]
    internal = np.linalg.qr(np.hstack([rigid, np.eye(3 * nat)]))[0][:, n : 3 * nat]
    values, vectors = np.linalg.eigh(internal.T @ dynamical @ internal)
    modes = (internal @ vectors).T  # mass-weighted
    infrared = None
    if matrix.born is not None:
        born = matrix.born
        # the charges must add up to the molecule's: share the error equally
        excess = born.sum(axis=0) - round(float(np.trace(born.sum(axis=0))) / 3) * np.eye(3)
        born = born - excess / nat
        per_mass = (modes / np.repeat(np.sqrt(matrix.masses), 3)).reshape(-1, nat, 3)
        dipole = np.einsum("aij,maj->mi", born, per_mass)  # e/√amu
        infrared = (dipole**2).sum(axis=1) * E_ANG_DEBYE**2 * IR_KM_MOL
    displacements = modes / root
    displacements /= np.linalg.norm(displacements, axis=1, keepdims=True)
    return MolecularModes(
        _wavenumbers(values),
        displacements.reshape(-1, nat, 3),
        infrared,
        _wavenumbers(np.linalg.eigvalsh(rigid.T @ dynamical @ rigid)),
    )


def infrared_spectrum(
    modes: MolecularModes, width_cm1: float = 10.0, points: int = 2000
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """(cm⁻¹, km/mol per cm⁻¹): Lorentzians of full width ``width_cm1`` with each mode's area."""
    if modes.infrared is None:
        raise PhononError("ph.x computed no Born charges: no infrared intensities.")
    top = max(float(np.max(modes.frequencies_cm1)), 0.0)
    x = np.linspace(0.0, 1.1 * top + 10 * width_cm1, points)
    half = width_cm1 / 2
    y = np.zeros_like(x)
    for f, area in zip(modes.frequencies_cm1, modes.infrared, strict=True):
        if f > 0:
            y += area * half / np.pi / ((x - f) ** 2 + half**2)
    return x, y


__all__ = [
    "MAX_RIGID_CM1",
    "GammaMatrix",
    "MolecularModes",
    "infrared_spectrum",
    "molecular_modes",
    "ph_text",
    "read_gamma_matrix",
    "vibration_issues",
    "vibration_root",
    "whole_molecule",
]
