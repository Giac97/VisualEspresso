# SPDX-License-Identifier: GPL-3.0-or-later
"""Elastic constants from stress and strain (M5 WP4).

Voigt notation throughout: strains (xx, yy, zz, yz, xz, xy) with **engineering** shears
(e4 = 2 ε_yz), stresses (xx, yy, zz, yz, xz, xy) in GPa with ASE's sign (tensile positive), so
σ = σ₀ + C e. Everything is in the standardized conventional frame (decision D4):

- :func:`symmetric_basis` spans the stiffness matrices the point group allows (the average of
  C over the group's rotations), so no table of conventions per Laue class is needed: cubic
  has 3 independent constants, hexagonal 5, … triclinic 21;
- :func:`strain_patterns` picks the single Voigt strains that determine them (cubic e1 and e4,
  hexagonal e1, e3 and e4, …);
- :func:`fit_elastic` fits the constants and σ₀ to every run by least squares, with a standard
  error per C_ij, and derives the Voigt, Reuss and Hill moduli and Born stability.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from pwgui.core.qe.validate import Issue

#: Voigt index → tensor indices
VOIGT = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
#: the order single strains are tried in (normal strains first, then shears)
PATTERN_ORDER = (0, 2, 3, 1, 4, 5)
PATTERN_NAMES = ("e1", "e2", "e3", "e4", "e5", "e6")
#: default strain magnitudes (applied with both signs)
DEFAULT_MAGNITUDES = (0.005, 0.01)
#: a stress at zero strain above this (GPa) means the structure was not relaxed
RESIDUAL_STRESS_GPA = 1.0

Matrix6 = NDArray[np.float64]


def to_tensor(c: ArrayLike) -> NDArray[np.float64]:
    """The 3×3×3×3 stiffness tensor of a 6×6 Voigt matrix (engineering strains)."""
    c6 = np.asarray(c, dtype=float)
    t = np.zeros((3, 3, 3, 3))
    for a, (i, j) in enumerate(VOIGT):
        for b, (k, m) in enumerate(VOIGT):
            for p, q in {(i, j), (j, i)}:
                for r, s in {(k, m), (m, k)}:
                    t[p, q, r, s] = c6[a, b]
    return t


def to_voigt(t: ArrayLike) -> Matrix6:
    tensor = np.asarray(t, dtype=float)
    return np.array([[tensor[i, j, k, m] for k, m in VOIGT] for i, j in VOIGT])


def rotate_stiffness(c: ArrayLike, rotation: ArrayLike) -> Matrix6:
    """C in a frame rotated by ``rotation`` (r' = R r)."""
    q = np.asarray(rotation, dtype=float)
    return to_voigt(np.einsum("ia,jb,kc,ld,abcd->ijkl", q, q, q, q, to_tensor(c)))


def strain_tensor(voigt: ArrayLike) -> NDArray[np.float64]:
    """The symmetric 3×3 strain of a Voigt vector with engineering shears."""
    e = np.asarray(voigt, dtype=float)
    return np.array(
        [[e[0], e[5] / 2, e[4] / 2], [e[5] / 2, e[1], e[3] / 2], [e[4] / 2, e[3] / 2, e[2]]]
    )


def stress_voigt(stress: ArrayLike) -> NDArray[np.float64]:
    s = np.asarray(stress, dtype=float)
    return np.array([s[i, j] for i, j in VOIGT])


def symmetric_basis(point_group: Sequence[ArrayLike]) -> list[Matrix6]:
    """An orthonormal basis of the symmetric 6×6 stiffness matrices invariant under the
    point group's (Cartesian) rotations."""
    rotations = [np.asarray(g, dtype=float) for g in point_group] or [np.eye(3)]
    upper = [(a, b) for a in range(6) for b in range(a, 6)]
    columns = []
    for a, b in upper:
        unit = np.zeros((6, 6))
        unit[a, b] = unit[b, a] = 1.0
        mean = np.mean([rotate_stiffness(unit, g) for g in rotations], axis=0)
        columns.append([mean[i, j] * (1.0 if i == j else math.sqrt(2)) for i, j in upper])
    u, sv, _ = np.linalg.svd(np.array(columns).T)
    rank = int(np.sum(sv > 1e-8 * sv[0]))
    basis = []
    for k in range(rank):
        m = np.zeros((6, 6))
        for value, (i, j) in zip(u[:, k], upper, strict=True):
            m[i, j] = m[j, i] = value / (1.0 if i == j else math.sqrt(2))
        basis.append(m)
    return basis


def strain_patterns(basis: Sequence[Matrix6]) -> list[int]:
    """The single Voigt strains (indices 0–5) that determine every constant of ``basis``."""
    rows: list[NDArray[np.float64]] = []
    chosen: list[int] = []
    rank = 0
    for j in PATTERN_ORDER:
        response = np.array([b[:, j] for b in basis]).T  # 6 stresses × constants
        trial = np.vstack([*rows, response]) if rows else response
        new = int(np.linalg.matrix_rank(trial, tol=1e-9))
        if new > rank:
            rows.append(response)
            chosen.append(j)
            rank = new
        if rank == len(basis):
            break
    return chosen


@dataclass(frozen=True)
class Moduli:
    """Polycrystalline averages (GPa) and Born stability of a stiffness matrix."""

    bulk_voigt: float
    bulk_reuss: float
    shear_voigt: float
    shear_reuss: float
    eigenvalues: tuple[float, ...]

    @property
    def bulk_hill(self) -> float:
        return (self.bulk_voigt + self.bulk_reuss) / 2

    @property
    def shear_hill(self) -> float:
        return (self.shear_voigt + self.shear_reuss) / 2

    @property
    def young_hill(self) -> float:
        k, g = self.bulk_hill, self.shear_hill
        return 9 * k * g / (3 * k + g)

    @property
    def poisson_hill(self) -> float:
        k, g = self.bulk_hill, self.shear_hill
        return (3 * k - 2 * g) / (2 * (3 * k + g))

    @property
    def stable(self) -> bool:
        """Born stability: every eigenvalue of C is positive."""
        return min(self.eigenvalues) > 0


def moduli(c: ArrayLike) -> Moduli:
    c6 = np.asarray(c, dtype=float)
    eigenvalues = tuple(float(x) for x in np.linalg.eigvalsh(c6))
    kv = (c6[0, 0] + c6[1, 1] + c6[2, 2] + 2 * (c6[0, 1] + c6[1, 2] + c6[0, 2])) / 9
    gv = (
        c6[0, 0] + c6[1, 1] + c6[2, 2] - (c6[0, 1] + c6[1, 2] + c6[0, 2])
        + 3 * (c6[3, 3] + c6[4, 4] + c6[5, 5])
    ) / 15  # fmt: skip
    try:
        s = np.linalg.inv(c6)
        kr = 1 / (s[0, 0] + s[1, 1] + s[2, 2] + 2 * (s[0, 1] + s[1, 2] + s[0, 2]))
        gr = 15 / (
            4 * (s[0, 0] + s[1, 1] + s[2, 2]) - 4 * (s[0, 1] + s[1, 2] + s[0, 2])
            + 3 * (s[3, 3] + s[4, 4] + s[5, 5])
        )  # fmt: skip
    except np.linalg.LinAlgError:
        kr = gr = float("nan")
    return Moduli(float(kv), float(kr), float(gv), float(gr), eigenvalues)


@dataclass(frozen=True)
class ElasticFit:
    """Elastic constants (GPa, standard frame) fitted to every strained run."""

    c: Matrix6
    errors: Matrix6  # standard error of each C_ij (NaN without spare data)
    residual_stress: NDArray[np.float64]  # σ₀ (Voigt, GPa)
    rms_gpa: float  # of the stress residuals
    independent: int
    moduli: Moduli
    issues: tuple[Issue, ...] = ()


def fit_elastic(
    strains: Sequence[ArrayLike], stresses: Sequence[ArrayLike], basis: Sequence[Matrix6]
) -> ElasticFit:
    """Fit σ = σ₀ + C e with C in the span of ``basis`` to Voigt ``strains`` (engineering) and
    ``stresses`` (GPa). Raises ValueError when the runs cannot determine every constant."""
    e = np.asarray(strains, dtype=float).reshape(-1, 6)
    s = np.asarray(stresses, dtype=float).reshape(-1, 6)
    if e.shape != s.shape:
        raise ValueError("There must be one stress per strain.")
    k = len(basis)
    rows, values = [], []
    for strain, stress in zip(e, s, strict=True):
        responses = np.array([b @ strain for b in basis]).T  # 6 × k
        rows.append(np.hstack([responses, np.eye(6)]))
        values.append(stress)
    a = np.vstack(rows) if rows else np.zeros((0, k + 6))
    b = np.concatenate(values) if values else np.zeros(0)
    if a.shape[0] == 0 or np.linalg.matrix_rank(a, tol=1e-9) < k + 6:
        raise ValueError(
            "The finished runs do not determine every elastic constant: each strain pattern "
            "needs runs at two or more different strains."
        )
    x, *_ = np.linalg.lstsq(a, b, rcond=None)
    residuals = b - a @ x
    dof = a.shape[0] - (k + 6)
    rms = float(np.sqrt(np.mean(residuals**2)))
    coef = x[:k]
    c: Matrix6 = np.einsum("k,kij->ij", coef, np.asarray(basis))
    errors = np.full((6, 6), float("nan"))
    if dof > 0:
        cov = float(residuals @ residuals) / dof * np.linalg.pinv(a.T @ a)[:k, :k]
        for i in range(6):
            for j in range(6):
                v = np.array([bk[i, j] for bk in basis])
                errors[i, j] = math.sqrt(max(float(v @ cov @ v), 0.0))
    sigma0 = x[k:]
    mod = moduli(c)
    issues: list[Issue] = []
    if not mod.stable:
        issues.append(
            Issue(
                "warning",
                "elastic.unstable",
                f"C has a negative eigenvalue ({min(mod.eigenvalues):.1f} GPa): the structure is "
                "mechanically unstable (Born criterion), or not at its minimum.",
                "elastic",
            )
        )
    if float(np.max(np.abs(sigma0))) > RESIDUAL_STRESS_GPA:
        issues.append(
            Issue(
                "warning",
                "elastic.residual_stress",
                f"The unstrained structure is under {float(np.max(np.abs(sigma0))):.1f} GPa of "
                "stress: relax the cell first (start from a vc-relax) so the constants refer to "
                "the equilibrium.",
                "elastic",
            )
        )
    noisy = np.nan_to_num(errors) > np.maximum(1.0, 0.05 * np.abs(c))
    if noisy.any():
        issues.append(
            Issue(
                "warning",
                "elastic.noisy",
                "Some constants have large errors (over 5 % or 1 GPa): converge the cutoff and "
                "k-points (a convergence test), or tighten the force threshold.",
                "elastic",
            )
        )
    return ElasticFit(c, errors, sigma0, rms, k, mod, tuple(issues))


__all__ = [
    "DEFAULT_MAGNITUDES",
    "PATTERN_NAMES",
    "VOIGT",
    "ElasticFit",
    "Moduli",
    "fit_elastic",
    "moduli",
    "rotate_stiffness",
    "strain_patterns",
    "strain_tensor",
    "stress_voigt",
    "symmetric_basis",
    "to_tensor",
    "to_voigt",
]
