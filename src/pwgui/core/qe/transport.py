# SPDX-License-Identifier: GPL-3.0-or-later
"""Semiclassical transport with BoltzTraP2 (M5 WP10): Seebeck coefficient, σ/τ and the
electronic κ/τ against chemical potential and temperature, from a dense pw.x ``nscf`` run.

BoltzTraP2's Quantum ESPRESSO loader reads ``<outdir>/<prefix>.save/data-file-schema.xml``. It
needs a symmetry-reduced (irreducible) mesh with the Fermi level in the file, so the ``nscf`` run
keeps pw.x's symmetry and uses smearing. pw.x knows only rotations about its own axes: in a cell
that lies otherwise it finds fewer than BoltzTraP2 does, which then stops with "inconsistent sets
of k points" (and it takes no list of k-points). Such cells are refused beforehand.
``btp2 interpolate`` fits the bands (the file ``interpolation.bt2``), ``btp2 integrate`` writes
``interpolation.trace`` (the tensors' trace) and ``interpolation.condtens`` (all components) for a
list of temperatures.

Everything is per relaxation time: σ/τ and κ_e/τ. τ is not computed; the results say so.
"""

from __future__ import annotations

import posixpath
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from pwgui.core.qe.options import PostOptions, build_nscf, occupied_bands
from pwgui.core.qe.pw_input import DEFAULT_OUTDIR, DEFAULT_PREFIX, PwCalculation
from pwgui.core.qe.validate import Issue
from pwgui.core.structure.model import Structure
from pwgui.core.structure.symmetry import crystal_rotations
from pwgui.errors import PwguiError
from pwgui.units import HA_EV, RY_EV

BT2 = "interpolation.bt2"
TRACE = "interpolation.trace"
CONDTENS = "interpolation.condtens"
AXES = ("xx", "yy", "zz")


class TransportError(PwguiError):
    """Transport that cannot be set up or read."""


def transport_issues(scf: PwCalculation, post: PostOptions) -> list[Issue]:
    issues: list[Issue] = []

    def error(code: str, message: str, where: str) -> None:
        issues.append(Issue("error", f"transport.{code}", message, where))

    if not all(scf.structure.pbc):
        error(
            "periodic",
            "BoltzTraP2 needs a 3D periodic crystal (it interpolates the bands over the whole "
            "Brillouin zone): slabs and molecules are not supported.",
            "structure",
        )
    elif not pw_finds_symmetry(scf.structure):
        error(
            "orientation",
            "pw.x does not see the full symmetry of this crystal, because its cell is turned away "
            "from the usual axes; BoltzTraP2 then refuses the k-points. Use the standardized "
            "primitive cell (Build → Supercell / Transform…, or 'pwgui build primitive').",
            "structure",
        )
    if not post.transport_temperatures or min(post.transport_temperatures) <= 0:
        error("temperature", "Give at least one temperature above 0 K.", "transport.temperatures")
    if post.transport_multiplier < 1:
        error("multiplier", "The interpolation multiplier must be at least 1.", "transport.m")
    if post.transport_window_ev <= 0:
        error("window", "The energy window must be positive.", "transport.window")
    if post.transport_kspacing <= 0:
        error("kspacing", "The k-spacing must be positive.", "transport.kspacing")
    if post.transport_nbnd is not None and post.transport_nbnd <= occupied_bands(scf):
        issues.append(
            Issue(
                "warning",
                "transport.bands",
                f"{post.transport_nbnd} bands leave no conduction bands: only p-type transport "
                "can be computed.",
                "transport.nbnd",
            )
        )
    return issues


def nscf_for(scf: PwCalculation, post: PostOptions) -> PwCalculation:
    """The dense nscf run: irreducible mesh (pw.x symmetry), smearing, empty bands."""
    return build_nscf(
        scf,
        PostOptions(
            nbnd=post.transport_nbnd,
            nscf_kspacing=post.transport_kspacing,
            nscf_occupations="smearing",
        ),
    )


def pw_finds_symmetry(structure: Structure) -> bool:
    """Does pw.x find all rotations of the crystal? Its table (``symm_base.f90``) has the cube's,
    with the edges along x, y, z, and the hexagonal prism's, with the axis along z and an edge
    along x."""
    cell = np.asarray(structure.cell)
    for w in crystal_rotations(structure):
        r = cell.T @ w @ np.linalg.inv(cell.T)  # Cartesian
        cube = np.allclose(np.abs(r), np.round(np.abs(r)), atol=1e-4)
        angle = np.degrees(np.arctan2(r[1, 0], r[0, 0])) / 60
        prism = abs(abs(r[2, 2]) - 1) < 1e-4 and abs(angle - round(angle)) < 1e-4
        if not cube and not prism:
            return False
    return True


def dft_directory(nscf: PwCalculation, nscf_step: str) -> str:
    """Where BoltzTraP2 finds the XML, relative to a sibling step directory."""
    control = nscf.params().get("control", {})
    outdir = str(control.get("outdir", DEFAULT_OUTDIR))
    prefix = str(control.get("prefix", DEFAULT_PREFIX))
    return posixpath.normpath(posixpath.join("..", nscf_step, outdir, f"{prefix}.save"))


def temperature_list(temperatures: tuple[float, ...] | list[float]) -> str:
    """``btp2 integrate`` takes ``300,400`` (a ``min:max:step`` range excludes its end)."""
    return ",".join(f"{t:g}" for t in temperatures)


def interpolate_arguments(directory: str, post: PostOptions) -> tuple[str, ...]:
    window = post.transport_window_ev / HA_EV  # btp2 takes hartree, relative to E_F
    return (
        "interpolate",
        "-m",
        f"{post.transport_multiplier:g}",
        "-e",
        f"{-window:.6g}",
        "-E",
        f"{window:.6g}",
        "-o",
        BT2,
        directory,
    )


def integrate_arguments(post: PostOptions) -> tuple[str, ...]:
    args = ["integrate"]
    if post.transport_scissor_ev is not None:
        args += ["-s", f"{post.transport_scissor_ev:g}"]
    args += [BT2, temperature_list(post.transport_temperatures)]
    return tuple(args)


# ====================================================================== results
@dataclass(frozen=True)
class TransportResult:
    """Coefficients on the grid (temperature, chemical potential), per relaxation time.

    ``mu_ry`` is absolute (as BoltzTraP2 writes it); ``n`` is its electron count relative to
    neutrality (positive: holes). ``sigma``, ``seebeck`` and ``kappa`` are the diagonal
    components xx, yy, zz of the tensors."""

    temperatures: NDArray[np.float64]  # (nT,) K
    mu_ry: NDArray[np.float64]  # (nmu,)
    n: NDArray[np.float64]  # (nT, nmu) e/cell
    sigma: NDArray[np.float64]  # (nT, nmu, 3) σ/τ, 1/(Ω m s)
    seebeck: NDArray[np.float64]  # (nT, nmu, 3) V/K
    kappa: NDArray[np.float64]  # (nT, nmu, 3) κe/τ, W/(m K s)

    def mu_ev(self, fermi_ev: float) -> NDArray[np.float64]:
        """The chemical potential relative to ``fermi_ev``."""
        return np.asarray(self.mu_ry * RY_EV - fermi_ev, dtype=float)

    def neutral_index(self, t: int) -> int:
        """Grid point nearest to charge neutrality at temperature index ``t``."""
        return int(np.argmin(np.abs(self.n[t])))


def read_condtens(path: Path) -> TransportResult:
    """``interpolation.condtens`` (σ, S, κ_e tensors) reduced to their diagonals."""
    try:
        data = np.loadtxt(path, comments="#", ndmin=2)
    except (OSError, ValueError) as exc:
        raise TransportError(f"{path}: cannot read the transport coefficients ({exc}).") from None
    if data.shape[1] != 30 or len(data) < 2:
        raise TransportError(f"{path.name} has no transport coefficients: did btp2 finish?")
    temperatures = np.unique(data[:, 1])
    nt = len(temperatures)
    if len(data) % nt:
        raise TransportError(f"{path.name}: the rows do not divide into {nt} temperatures.")
    # BoltzTraP2 writes every temperature at one chemical potential before the next
    rows = data[np.lexsort((data[:, 0], data[:, 1]))].reshape(nt, -1, 30)
    if not np.allclose(rows[:, :, 0], rows[0, :, 0]):
        raise TransportError(f"{path.name}: the chemical-potential grid differs between T.")

    def diag(first: int) -> NDArray[np.float64]:
        return np.stack([rows[:, :, first + i] for i in (0, 4, 8)], axis=-1)

    return TransportResult(rows[:, 0, 1], rows[0, :, 0], rows[:, :, 2], diag(3), diag(12), diag(21))


def read_transport(directory: Path) -> TransportResult:
    return read_condtens(directory / CONDTENS)


__all__ = [
    "AXES",
    "BT2",
    "CONDTENS",
    "TRACE",
    "TransportError",
    "TransportResult",
    "dft_directory",
    "integrate_arguments",
    "interpolate_arguments",
    "nscf_for",
    "read_condtens",
    "read_transport",
    "temperature_list",
    "transport_issues",
]
