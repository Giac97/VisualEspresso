# SPDX-License-Identifier: GPL-3.0-or-later
"""Time-dependent DFT by linear response (TDDFPT, M5 WP8 part 2): optical absorption of molecules
(``turbo_lanczos.x`` → ``turbo_spectrum.x``) and electron energy loss of solids at a momentum q
(``turbo_eels.x`` → ``turbo_spectrum.x``).

The programs have ``.def`` files in ``TDDFPT/Doc`` but PWGui writes their namelists itself (a
handful of variables). Both read the SCF run's outdir in place (Lanczos coefficients are written
there) and both spectra are in eV.

Restrictions, from QE 7.5's sources and tested on real runs (each one is an issue):

- molecules: Γ point only (``K_POINTS gamma``), no PAW, no spin, no metals;
- EELS: norm-conserving pseudopotentials only, an automatic k-mesh, no spin, no metals, q ≠ 0.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pwgui.core.qe.fortran import format_value
from pwgui.core.qe.kpoints import KGamma, KMesh
from pwgui.core.qe.options import PostOptions
from pwgui.core.qe.pw_input import DEFAULT_OUTDIR, DEFAULT_PREFIX, PwCalculation
from pwgui.core.qe.validate import Issue
from pwgui.errors import PwguiError
from pwgui.units import HA_EV, RY_EV

Mode = str  # "molecule" or "eels"
EXTRAPOLATIONS = ("no", "osc", "bi-osc")
MANAGED = frozenset({"prefix", "outdir", "eels", "units"})


class TddfptError(PwguiError):
    """TDDFPT that cannot be set up or read."""


def tddfpt_issues(scf: PwCalculation, post: PostOptions, mode: Mode) -> list[Issue]:
    prefix = "eels" if mode == "eels" else "tddfpt"
    issues: list[Issue] = []

    def error(code: str, message: str, where: str = "calculation") -> None:
        issues.append(Issue("error", f"{prefix}.{code}", message, where))

    if mode == "eels":
        bad = sorted(
            f"{k} ({i.pseudo_type})"
            for k, i in scf.pseudos.items()
            if k in scf.structure.kinds and i.is_ultrasoft_or_paw
        )
        if bad:
            error(
                "uspp",
                "turbo_eels.x supports norm-conserving pseudopotentials only: "
                f"{', '.join(bad)}. Choose ONCV or PseudoDojo files.",
                "pseudos",
            )
        if not isinstance(scf.kpoints, KMesh):
            error(
                "kpoints",
                "turbo_eels.x needs an automatic k-point mesh (a Γ-only or listed set cannot "
                "give the states at k+q).",
                "kpoints",
            )
        if max(abs(x) for x in post.eels_q) == 0:
            error("q", "The momentum transfer q must not be zero (that is the optical limit).")
        if not any(scf.structure.pbc):
            error("solid", "EELS is for periodic solids; use the molecular absorption instead.")
    else:
        paw = sorted(
            k for k, i in scf.pseudos.items() if k in scf.structure.kinds and i.pseudo_type == "PAW"
        )
        if paw:
            error(
                "paw",
                f"turbo_lanczos.x does not support PAW pseudopotentials ({', '.join(paw)}). "
                "Use norm-conserving or ultrasoft files.",
                "pseudos",
            )
        if not isinstance(scf.kpoints, KGamma):
            error(
                "kpoints",
                "turbo_lanczos.x needs K_POINTS gamma (molecules and clusters in a large cell). "
                "Set the k-points to Γ only.",
                "kpoints",
            )
    nspin = scf.get("system", "nspin", 1)
    if nspin not in (1, None) or scf.get("system", "noncolin", False) is True:
        error("spin", "TDDFPT supports spin-unpolarized calculations only.", "system.nspin")
    if str(scf.get("system", "occupations", "fixed")) in (
        "smearing",
        "tetrahedra",
        "tetrahedra_opt",
    ):
        error(
            "metal",
            "TDDFPT with the Lanczos algorithm is for insulators: use fixed occupations.",
            "system.occupations",
        )
    if post.tddfpt_extrapolation not in EXTRAPOLATIONS:
        error(
            "extrapolation",
            f"extrapolation {post.tddfpt_extrapolation!r} is not one of "
            f"{', '.join(EXTRAPOLATIONS)}.",
            "tddfpt.extrapolation",
        )
    if post.tddfpt_itermax < 10:
        error("itermax", "At least 10 Lanczos iterations are needed.", "tddfpt.itermax")
    if post.tddfpt_wmax_ev <= post.tddfpt_wmin_ev or post.tddfpt_step_ev <= 0:
        error("grid", "The energy range needs wmax above wmin and a positive step.", "tddfpt.wmax")
    if post.tddfpt_smear_ev <= 0:
        error("smear", "The broadening must be positive.", "tddfpt.smear")
    return issues


def lanczos_text(
    scf: PwCalculation,
    post: PostOptions,
    mode: Mode,
    outdir: str | None = None,
    extra: Mapping[str, Mapping[str, Any]] | None = None,
) -> str:
    """The input of ``turbo_lanczos.x`` (molecules) or ``turbo_eels.x`` (EELS)."""
    control = scf.params().get("control", {})
    lr_input: dict[str, Any] = {
        "prefix": control.get("prefix", DEFAULT_PREFIX),
        "outdir": outdir if outdir is not None else control.get("outdir", DEFAULT_OUTDIR),
        "restart": False,
    }
    lr_control: dict[str, Any] = {"itermax": int(post.tddfpt_itermax)}
    if mode == "eels":
        q1, q2, q3 = post.eels_q
        lr_control.update(q1=float(q1), q2=float(q2), q3=float(q3))
    else:
        lr_control["ipol"] = 4  # all three directions: the full polarizability tensor
    return _namelists({"lr_input": lr_input, "lr_control": lr_control}, extra)


def spectrum_text(
    scf: PwCalculation,
    post: PostOptions,
    mode: Mode,
    outdir: str | None = None,
    extra: Mapping[str, Mapping[str, Any]] | None = None,
) -> str:
    """The input of ``turbo_spectrum.x``: the Lanczos chain, extrapolated, on an eV grid."""
    control = scf.params().get("control", {})
    lr_input: dict[str, Any] = {
        "prefix": control.get("prefix", DEFAULT_PREFIX),
        "outdir": outdir if outdir is not None else control.get("outdir", DEFAULT_OUTDIR),
        "itermax0": int(post.tddfpt_itermax),
        "itermax": int(post.tddfpt_itermax_extrapolated),
        "extrapolation": post.tddfpt_extrapolation,
        # always in Ry, whatever ``units`` says (turbo_spectrum.f90 converts only the grid)
        "epsil": round(float(post.tddfpt_smear_ev) / RY_EV, 10),
        "units": 1,
        "start": float(post.tddfpt_wmin_ev),
        "end": float(post.tddfpt_wmax_ev),
        "increment": float(post.tddfpt_step_ev),
    }
    if mode == "eels":
        lr_input["eels"] = True
    else:
        lr_input["ipol"] = 4
    return _namelists({"lr_input": lr_input}, extra)


def _namelists(
    params: dict[str, dict[str, Any]], extra: Mapping[str, Mapping[str, Any]] | None
) -> str:
    for namelist, values in (extra or {}).items():
        target = params.setdefault(namelist.lower(), {})
        for name, value in values.items():
            if name.lower() in MANAGED:
                raise TddfptError(
                    f"{name} is set by PWGui (the parent's files, the units and the task). "
                    "Remove it from the parameters."
                )
            target[name.lower()] = value
    lines: list[str] = []
    for namelist, values in params.items():
        lines.append(f"&{namelist}")
        lines += [f"  {k} = {format_value(v)}" for k, v in values.items()]
        lines.append("/")
    return "\n".join(lines) + "\n"


# ====================================================================== results
@dataclass(frozen=True)
class TddfptResult:
    """A TDDFPT spectrum on ``energies_ev``.

    Molecules: ``strength`` (oscillator-strength density, 1/eV) and the polarizability tensor
    ``chi_re``/``chi_im`` (nw, 3, 3). EELS: ``chi_re``/``chi_im`` (nw, 1, 1) and
    ``eps``/``loss`` columns."""

    mode: str
    energies_ev: NDArray[np.float64]
    strength: NDArray[np.float64] | None
    chi_re: NDArray[np.float64]
    chi_im: NDArray[np.float64]
    eps1: NDArray[np.float64] | None = None
    eps2: NDArray[np.float64] | None = None
    loss: NDArray[np.float64] | None = None

    @property
    def static_polarizability(self) -> float | None:
        """Mean polarizability α = Re χ(0) in bohr³ (χ is in e²a₀²/eV), molecules."""
        if self.mode != "molecule":
            return None
        return float(np.trace(self.chi_re[0]) / 3 * HA_EV)

    def peak(self) -> tuple[float, float]:
        """(energy in eV, value) of the strongest absorption (S) or loss peak."""
        values = self.strength if self.strength is not None else self.loss
        assert values is not None
        i = int(np.argmax(values))
        return float(self.energies_ev[i]), float(values[i])


_CHI = re.compile(r"chi_(\d+)_(\d+)=\s*(\S+)\s+(\S+)\s+(\S+)")


def _floats(path: Path, columns: int) -> NDArray[np.float64]:
    try:
        rows = [
            [float(x.replace("D", "E")) for x in line.split()]
            for line in path.read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        data = np.array(rows, dtype=float)
    except (OSError, ValueError) as exc:
        raise TddfptError(f"{path}: cannot read the spectrum ({exc}).") from None
    if data.ndim != 2 or data.shape[1] < columns or len(data) < 2:
        raise TddfptError(f"{path.name} has no spectrum: did turbo_spectrum.x finish?")
    return data


def _read_chi(path: Path) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    try:
        text = path.read_text()
    except OSError as exc:
        raise TddfptError(f"{path}: cannot read the spectrum ({exc}).") from None
    rows = [m.groups() for m in _CHI.finditer(text)]
    if not rows:
        raise TddfptError(f"{path.name} has no spectrum: did turbo_spectrum.x finish?")
    n = max(int(r[0]) for r in rows)
    m = max(int(r[1]) for r in rows)
    energies: list[float] = []
    re_parts: list[NDArray[np.float64]] = []
    im_parts: list[NDArray[np.float64]] = []
    current = np.zeros((n, m)), np.zeros((n, m))
    seen = 0
    for i, j, e, r, im in rows:
        if seen == 0:
            energies.append(float(e.replace("D", "E")))
            current = np.zeros((n, m)), np.zeros((n, m))
            re_parts.append(current[0])
            im_parts.append(current[1])
        current[0][int(i) - 1, int(j) - 1] = float(r)
        current[1][int(i) - 1, int(j) - 1] = float(im)
        seen = (seen + 1) % (n * m)
    count = len(energies)
    return np.array(energies), np.array(re_parts[:count]), np.array(im_parts[:count])


def read_spectrum(directory: Path, mode: Mode, prefix: str = DEFAULT_PREFIX) -> TddfptResult:
    """What turbo_spectrum.x wrote in ``directory``."""
    energies, chi_re, chi_im = _read_chi(directory / f"{prefix}.plot_chi.dat")
    if mode == "eels":
        eps = _floats(directory / f"{prefix}.plot_eps.dat", 5)
        return TddfptResult(
            mode, energies, None, chi_re, chi_im, eps1=eps[:, 3], eps2=eps[:, 4], loss=eps[:, 2]
        )
    strength = _floats(directory / f"{prefix}.plot_S.dat", 2)[:, 1]
    return TddfptResult(mode, energies, strength, chi_re, chi_im)


__all__ = [
    "EXTRAPOLATIONS",
    "TddfptError",
    "TddfptResult",
    "lanczos_text",
    "read_spectrum",
    "spectrum_text",
    "tddfpt_issues",
]
