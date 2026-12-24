# SPDX-License-Identifier: GPL-3.0-or-later
"""Optical spectra of solids with ``epsilon.x`` (M5 WP8): independent-particle ε₁(ω), ε₂(ω), the
loss function and the integrated ε₂, along x, y and z.

``epsilon.x`` has no ``.def`` file: its two namelists are the typed model below, checked against
its source (``PP/src/epsilon.f90``, QE 7.5). It reads a pw.x ``nscf`` run that satisfies:

- a uniform k-mesh with every point present: ``nosym`` and ``noinv`` (else "non uniform kpt
  grid");
- empty bands (``nbnd`` above the occupied ones: "bad band number");
- norm-conserving pseudopotentials ("USPP are not implemented", PAW included).

It decides itself whether the system is a metal (smearing or tetrahedra: intraband terms with
``intrasmear``) from the nscf's occupations. Energies are in eV.

**QE 7.6** rewrote it: non-local terms of the pseudopotential are included (Si's ε₁(0) is about 15 %
lower than with 7.5), and without spin χ = ε - 1 comes out **4 times too large** (QE commit cb905445
corrects it after the release). :func:`corrected` undoes that.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pwgui.core.qe.fortran import format_value
from pwgui.core.qe.kpoints import KMesh, mesh_from_spacing
from pwgui.core.qe.options import PostOptions, build_optics_nscf, occupied_bands
from pwgui.core.qe.pw_input import DEFAULT_OUTDIR, DEFAULT_PREFIX, PwCalculation
from pwgui.core.qe.validate import Issue
from pwgui.errors import PwguiError

SMEAR_TYPES = ("gauss", "lorentz")
#: epsilon.x variables the writer sets (where the parent's data is, and the task)
MANAGED = frozenset({"prefix", "outdir", "calculation"})
FILES = ("epsr", "epsi", "eels", "ieps")


class OpticsError(PwguiError):
    """Optical spectra that cannot be set up or read."""


def nbnd_for(scf: PwCalculation, post: PostOptions) -> int:
    """Bands of the nscf run: the occupied ones and as many empty ones again (at least 8)."""
    if post.optics_nbnd is not None:
        return post.optics_nbnd
    n = occupied_bands(scf)
    return max(2 * n, n + 8)


def optics_issues(scf: PwCalculation, post: PostOptions) -> list[Issue]:
    issues: list[Issue] = []
    bad = sorted(
        {
            f"{kind} ({info.filename}, {info.pseudo_type})"
            for kind in scf.structure.kinds
            if (info := scf.pseudos.get(kind)) is not None and info.is_ultrasoft_or_paw
        }
    )
    if bad:
        issues.append(
            Issue(
                "error",
                "optics.uspp",
                "epsilon.x supports norm-conserving pseudopotentials only (it stops with 'USPP "
                f"are not implemented'): {', '.join(bad)}. Choose norm-conserving files "
                "(ONCV, PseudoDojo) for this calculation.",
                "pseudos",
            )
        )
    if post.optics_smeartype not in SMEAR_TYPES:
        issues.append(
            Issue(
                "error",
                "optics.smeartype",
                f"smeartype {post.optics_smeartype!r} is not one of {', '.join(SMEAR_TYPES)}.",
                "optics.smeartype",
            )
        )
    nbnd = nbnd_for(scf, post)
    if nbnd <= occupied_bands(scf):
        issues.append(
            Issue(
                "error",
                "optics.bands",
                f"{nbnd} bands are not more than the {occupied_bands(scf)} occupied ones: "
                "epsilon.x needs empty bands for the transitions (it stops with 'bad band "
                "number').",
                "optics.nbnd",
            )
        )
    if post.optics_wmax_ev <= post.optics_wmin_ev or post.optics_nw < 2:
        issues.append(
            Issue(
                "error",
                "optics.grid",
                "The energy grid needs wmax above wmin and at least 2 points.",
                "optics.wmax",
            )
        )
    if post.optics_smear_ev <= 0:
        issues.append(
            Issue("error", "optics.smear", "The broadening must be positive.", "optics.smear")
        )
    if not any(scf.structure.pbc):
        issues.append(
            Issue(
                "warning",
                "optics.molecule",
                "epsilon.x computes the response of a periodic solid; for a molecule use "
                "the TDDFT programs.",
                "structure",
            )
        )
    return issues


def mesh_for(scf: PwCalculation, post: PostOptions) -> tuple[int, int, int]:
    structure = scf.structure
    mesh = mesh_from_spacing(structure.cell, post.optics_kspacing, structure.pbc)
    return (mesh[0], mesh[1], mesh[2])


def nscf_for(scf: PwCalculation, post: PostOptions) -> PwCalculation:
    """The pw.x ``nscf`` run on the full uniform mesh without symmetry."""
    return build_optics_nscf(scf, KMesh(mesh_for(scf, post)), nbnd_for(scf, post))


def epsilon_parameters(post: PostOptions) -> dict[str, dict[str, Any]]:
    return {
        "energy_grid": {
            "smeartype": post.optics_smeartype,
            "intersmear": float(post.optics_smear_ev),
            "intrasmear": float(post.optics_intrasmear_ev),
            "wmin": float(post.optics_wmin_ev),
            "wmax": float(post.optics_wmax_ev),
            "nw": int(post.optics_nw),
            "shift": float(post.optics_shift_ev),
        }
    }


def epsilon_text(
    scf: PwCalculation,
    post: PostOptions,
    outdir: str | None = None,
    extra: Mapping[str, Mapping[str, Any]] | None = None,
) -> str:
    """``epsilon.in``: the parent's prefix and outdir, then the energy grid."""
    params = epsilon_parameters(post)
    for namelist, values in (extra or {}).items():
        params.setdefault(namelist.lower(), {}).update({k.lower(): v for k, v in values.items()})
    for values in params.values():
        for name in values:
            if name in MANAGED:
                raise OpticsError(
                    f"{name} is set by PWGui: epsilon.x reads the nscf calculation's prefix and "
                    "outdir. Remove it from the parameters."
                )
    control = scf.params().get("control", {})
    inputpp = {
        "calculation": "eps",
        "outdir": outdir if outdir is not None else control.get("outdir", DEFAULT_OUTDIR),
        "prefix": control.get("prefix", DEFAULT_PREFIX),
    }
    lines = ["&inputpp"]
    lines += [f"  {k} = {format_value(v)}" for k, v in sorted(inputpp.items())]
    lines.append("/")
    grid = params.get("energy_grid", {})
    order = ["smeartype", "intersmear", "intrasmear", "wmin", "wmax", "nw", "shift"]
    names = [n for n in order if n in grid] + sorted(n for n in grid if n not in order)
    lines.append("&energy_grid")
    lines += [f"  {n} = {format_value(grid[n])}" for n in names]
    lines.append("/")
    return "\n".join(lines) + "\n"


# ====================================================================== results
@dataclass(frozen=True)
class OpticsResult:
    """The spectra (columns x, y, z) on ``energies_ev``."""

    energies_ev: NDArray[np.float64]
    eps1: NDArray[np.float64]  # (nw, 3)
    eps2: NDArray[np.float64]
    loss: NDArray[np.float64]
    ieps: NDArray[np.float64]  # ε₁ on the imaginary frequency axis

    @property
    def static(self) -> NDArray[np.float64]:
        """ε₁ at ω = 0 along x, y, z (the static dielectric constant of an insulator, without
        local fields)."""
        return np.asarray(self.eps1[0], dtype=float)

    def peak(self, axis: int = 0) -> tuple[float, float]:
        """(energy in eV, value) of the largest ε₂ along ``axis``."""
        i = int(np.argmax(self.eps2[:, axis]))
        return float(self.energies_ev[i]), float(self.eps2[i, axis])


def _read_columns(path: Path) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    try:
        rows = [
            [float(x) for x in line.split()]
            for line in path.read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        data = np.array(rows, dtype=float)
    except (OSError, ValueError) as exc:
        raise OpticsError(f"{path}: cannot read the spectrum ({exc}).") from None
    if data.ndim != 2 or data.shape[1] < 4 or len(data) < 2:
        raise OpticsError(f"{path.name} has no spectrum: did epsilon.x finish?")
    return data[:, 0], data[:, 1:4]


def output_names(prefix: str = DEFAULT_PREFIX) -> dict[str, str]:
    return {key: f"{key}_{prefix}.dat" for key in FILES}


def read_epsilon(directory: Path, prefix: str = DEFAULT_PREFIX) -> OpticsResult:
    """The four files epsilon.x writes in ``directory``."""
    names = output_names(prefix)
    energies, eps1 = _read_columns(directory / names["epsr"])
    _, eps2 = _read_columns(directory / names["epsi"])
    _, loss = _read_columns(directory / names["eels"])
    _, ieps = _read_columns(directory / names["ieps"])
    return OpticsResult(energies, eps1, eps2, loss, ieps)


_BANNER = re.compile(r"Program\s+\S+\s+v\.(\S+)\s+starts")
_SPIN = re.compile(
    r"^\s*(?:nspin\s*=\s*[24]|noncolin\s*=\s*\.true\.)", re.IGNORECASE | re.MULTILINE
)
CORRECTION_NOTE = (
    "epsilon.x of QE 7.6 gives χ = ε - 1 four times too large without spin (a known error, "
    "corrected in later versions). These spectra are corrected; the files in the run's directory "
    "are not."
)


def needs_correction(epsilon_out: str, nscf_input: str) -> bool:
    """Whether a run's spectra have QE 7.6's factor of 4: from ``epsilon.out`` and the input of
    the pw.x run it read. Exactly 7.6 has it, and only without spin."""
    banner = _BANNER.search(epsilon_out)
    return banner is not None and banner.group(1) == "7.6" and _SPIN.search(nscf_input) is None


def corrected(result: OpticsResult) -> OpticsResult:
    """``result`` with χ divided by 4, and the loss function that follows from it."""
    eps1 = 1.0 + (result.eps1 - 1.0) / 4.0
    eps2 = result.eps2 / 4.0
    loss = eps2 / (eps1**2 + eps2**2)
    return OpticsResult(result.energies_ev, eps1, eps2, loss, 1.0 + (result.ieps - 1.0) / 4.0)


def is_finite(result: OpticsResult) -> bool:
    return bool(
        all(
            math.isfinite(float(v.sum()))
            for v in (result.eps1, result.eps2, result.loss, result.ieps)
        )
    )


__all__ = [
    "CORRECTION_NOTE",
    "MANAGED",
    "SMEAR_TYPES",
    "OpticsError",
    "OpticsResult",
    "corrected",
    "epsilon_parameters",
    "epsilon_text",
    "mesh_for",
    "nbnd_for",
    "needs_correction",
    "nscf_for",
    "optics_issues",
    "output_names",
    "read_epsilon",
]
