# SPDX-License-Identifier: GPL-3.0-or-later
"""Thermoelectric figure of merit ZT = S²σT / (κe + κl) (M9 WP2) from BoltzTraP2's coefficients,
which are per relaxation time, a relaxation time the user gives, and the lattice conductivity of a
``phono3py`` study or a number."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from ase import Atoms
from numpy.typing import NDArray

from pwgui.core.structure.model import Structure
from pwgui.core.workflow.conductivity import KIND, Conductivity, ConductivityData, load_apart
from pwgui.core.workflow.studies import study_kind
from pwgui.core.workflow.transport_data import TransportData
from pwgui.errors import WorkflowError


def lattice_at(result: Conductivity, temperatures: NDArray[np.float64]) -> NDArray[np.float64]:
    """xx, yy, zz (W/(m·K)) at ``temperatures``, interpolated as powers of T; NaN outside the
    calculated range, never extrapolated."""
    known = np.log(result.temperatures)
    wanted = np.log(temperatures)
    out = np.empty((len(temperatures), 3))
    for k in range(3):
        values = np.log(np.maximum(result.tensor[:, k], 1e-12))
        out[:, k] = np.exp(np.interp(wanted, known, values, left=np.nan, right=np.nan))
    return out


def figure_of_merit(
    data: TransportData, tau_s: float, lattice: float | NDArray[np.float64]
) -> NDArray[np.float64]:
    """ZT along x, y and z: (temperature, μ, 3). ``tau_s`` is the carriers' relaxation time (s),
    ``lattice`` κl in W/(m·K): one number, or (temperature, 3)."""
    if data.seebeck is None or data.sigma is None or data.kappa is None:
        raise WorkflowError(data.error or "There are no transport coefficients.")
    if tau_s <= 0:
        raise WorkflowError("The relaxation time must be positive.")
    kl = np.asarray(lattice, dtype=float)
    if np.any(kl < 0):
        raise WorkflowError("The lattice thermal conductivity cannot be negative.")
    assert data.temperatures is not None
    kl = np.broadcast_to(kl if kl.ndim else kl[None, None], (len(data.temperatures), 3))
    power = data.seebeck**2 * data.sigma * tau_s
    heat = data.kappa * tau_s + kl[:, None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        zt = np.where(heat > 0, power * data.temperatures[:, None, None] / heat, 0.0)
    return np.where(np.isnan(heat), np.nan, zt)


def _composition(structure: Structure) -> str:
    """The same for every cell of a crystal."""
    return str(Atoms(numbers=structure.numbers).get_chemical_formula(mode="hill", empirical=True))


def load_lattice(workdir: str | Path, transport: str | Path) -> ConductivityData:
    """The conductivity study in ``workdir``, for the crystal of the workflow ``transport``."""
    from pwgui.core.run.workflow import WORKFLOW_FILE
    from pwgui.core.workflow.model import Workflow

    if study_kind(workdir) != KIND:
        raise WorkflowError(f"{workdir} is not a study of the lattice thermal conductivity.")
    data = load_apart(workdir)
    if data.result is None:
        raise WorkflowError(data.error)
    try:
        other = Workflow.load(Path(transport) / WORKFLOW_FILE).root.structure
    except (OSError, ValueError, KeyError) as exc:
        raise WorkflowError(f"{transport}: no workflow can be read ({exc}).") from None
    if _composition(other) != _composition(data.base):
        raise WorkflowError(
            f"The conductivity is of {data.base.formula}, the transport of {other.formula}."
        )
    return data


__all__ = ["figure_of_merit", "lattice_at", "load_lattice"]
