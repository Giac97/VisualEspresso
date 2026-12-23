# SPDX-License-Identifier: GPL-3.0-or-later
"""Wannier90 through QE (M5 WP7): the setup of the steps and the readers of their outputs.

The recipe (core.workflow.recipes) is SCF → ``nscf`` on the full uniform mesh without symmetry →
``wannier90.x -pp`` (writes ``<seed>.nnkp``) → ``pw2wannier90.x`` (overlaps ``.mmn``,
projections ``.amn``, eigenvalues ``.eig``) → ``wannier90.x``. Projections are SCDM
(Vitale et al., npj Comput. Mater. 6, 66 (2020)) so that no orbitals have to be chosen:

- ``isolated``: an insulator's valence bands, ``num_wann`` = ``num_bands`` = occupied bands;
- ``erfc``: entangled bands, ``num_wann`` = the pseudopotentials' atomic wavefunctions
  (``PP_CHI``, Σ(2l+1)), weighted by an erfc of centre ``scdm_mu`` (the Fermi energy plus
  :attr:`~pwgui.core.qe.options.PostOptions.wannier_mu_ev`) and width ``scdm_sigma``, with
  the bands up to ``scdm_mu`` frozen (``dis_froz_max``);
- ``projections``: explicit Wannier90 projection lines (Expert).

Only collinear, non-spin-polarized calculations are supported: a spin-polarized one would need
a run per spin channel.
"""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pwgui.core.qe.kpath import KPath
from pwgui.core.qe.kpoints import KList, mesh_from_spacing
from pwgui.core.qe.options import (
    PostOptions,
    build_bands_at,
    build_wannier_nscf,
    occupied_bands,
)
from pwgui.core.qe.post import WANNIER_SEEDNAME
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.qe.validate import Issue
from pwgui.errors import PwguiError

#: Wannier90 keywords PWGui sets itself (``wannier_win`` replaces their values)
DEFAULT_NUM_ITER = 200
#: the run counts as converged when the last iteration changed the spread by less (Å²)
CONVERGED_DELTA = 1e-8
_CHI = re.compile(r"<PP_CHI\.\d+\b[^>]*>")
_CHI_L = re.compile(r"\bl=\"\s*(\d+)\s*\"")
_CHI_OCCUPATION = re.compile(r"\boccupation=\"\s*([-+\d.EeDd]+)\s*\"")
_RELWFC = re.compile(r"<PP_RELWFC\.\d+[^>]*>", re.S)
_CHI_J = re.compile(r'\bjchi\s*=\s*"\s*([\d.EeDd+-]+)', re.I)


class WannierError(PwguiError):
    """A Wannier90 run that cannot be set up or read."""


@dataclass(frozen=True)
class WannierSetup:
    """How many Wannier functions, from how many bands, on which mesh."""

    mode: str  # "isolated", "erfc" or "projections"
    num_wann: int
    num_bands: int
    mesh: tuple[int, int, int]
    exact_bands: bool  # nscf computes exactly ``num_bands`` bands (isolated)
    mu_offset_ev: float = 0.0
    sigma_ev: float = 2.0
    projections: tuple[str, ...] = ()
    win: Mapping[str, Any] = field(default_factory=dict)
    fit: bool = False  # erfc: μ, σ and the frozen window come from the projectability fit
    froz_ev: float | None = None  # absolute ``dis_froz_max`` once fitted

    @property
    def kpoints(self) -> NDArray[np.float64]:
        """The mesh's k-points (crystal), in Wannier90's order (the first index runs slowest)."""
        return mesh_points(self.mesh)


def mesh_points(mesh: tuple[int, int, int]) -> NDArray[np.float64]:
    n1, n2, n3 = mesh
    grid = np.array(
        [(i / n1, j / n2, k / n3) for i in range(n1) for j in range(n2) for k in range(n3)], float
    )
    return grid


def chi_count(calc: PwCalculation) -> int | None:
    """Σ(2l+1) over the atomic wavefunctions (``PP_CHI``) of every atom, or None when a file does
    not list them (UPF v1, or none): then the number of Wannier functions must be given."""
    cache: dict[Path, int | None] = {}
    total = 0
    for kind in calc.structure.kinds:
        info = calc.pseudos.get(kind)
        if info is None:
            return None
        if info.path not in cache:
            cache[info.path] = _file_chi(info.path)
        n = cache[info.path]
        if n is None:
            return None
        total += n
    return total or None


def _file_chi(path: Path) -> int | None:
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return None
    # fully relativistic files list j = l ± 1/2 apart: 2j+1 spinors, half as many without spin–orbit
    spinors = [_CHI_J.search(tag) for tag in _RELWFC.findall(text)]
    count = 0.0
    for i, tag in enumerate(_CHI.findall(text)):
        ell, occupation = _CHI_L.search(tag), _CHI_OCCUPATION.search(tag)
        # like QE (n_atom_wfc): a negative occupation marks an unbound function it ignores
        if occupation and float(re.sub("[Dd]", "e", occupation[1])) < 0:
            continue
        j = spinors[i] if i < len(spinors) else None
        if j is not None:
            count += float(re.sub("[Dd]", "e", j[1])) + 0.5
        elif ell:
            count += 2 * int(ell[1]) + 1
    return round(count) or None


def resolved_mode(scf: PwCalculation, post: PostOptions) -> str:
    if post.wannier_mode != "auto":
        return post.wannier_mode
    if post.wannier_projections:
        return "projections"
    return "isolated" if scf.get("system", "occupations", None) == "fixed" else "erfc"


def wannier_setup(
    scf: PwCalculation, post: PostOptions, coupling: bool = False
) -> tuple[WannierSetup | None, list[Issue]]:
    """The setup, or None with the issues that stop it. ``coupling``: for EPW, which also takes
    spinors and slabs (core.qe.epw)."""
    issues: list[Issue] = []
    system = scf.params().get("system", {})
    spinors = system.get("noncolin") is True
    if system.get("nspin") == 2 or (spinors and not coupling):
        issues.append(
            Issue(
                "error",
                "wannier.spin",
                "Wannier90 steps support spin-unpolarized calculations only: a spin-polarized "
                "one needs a run per spin channel. Use Spin treatment 'none'.",
                "system.nspin",
            )
        )
    structure = scf.structure
    if not all(structure.pbc) and not coupling:
        issues.append(
            Issue(
                "error",
                "wannier.periodic",
                "Wannier functions are computed on a full 3D k-mesh: the structure must be "
                "periodic in all three directions.",
                "structure",
            )
        )
    mode = resolved_mode(scf, post)
    if mode == "projections" and not post.wannier_projections:
        issues.append(
            Issue(
                "error",
                "wannier.no_projections",
                "Explicit projections need Wannier90 projection lines (for example 'Si:sp3'); "
                "set wannier_projections.",
                "wannier.projections",
            )
        )
    n_occ = occupied_bands(scf)
    num_wann = post.wannier_num_wann
    if num_wann is None:
        if mode == "isolated":
            num_wann = n_occ
        else:
            num_wann = chi_count(scf)
            if num_wann is not None and spinors:
                num_wann *= 2
            if num_wann is None:
                issues.append(
                    Issue(
                        "error",
                        "wannier.num_wann",
                        "The pseudopotentials list no atomic wavefunctions (PP_CHI), so the "
                        "number of Wannier functions cannot be chosen: set it explicitly.",
                        "wannier.num_wann",
                    )
                )
                num_wann = n_occ
    if num_wann < 1:
        issues.append(
            Issue("error", "wannier.num_wann", "Need at least one Wannier function.", "num_wann")
        )
    if mode == "isolated" and num_wann > n_occ:
        issues.append(
            Issue(
                "error",
                "wannier.isolated_bands",
                f"Isolated SCDM uses the {n_occ} occupied bands, so at most {n_occ} Wannier "
                f"functions (asked for {num_wann}). For conduction bands use the erfc mode.",
                "wannier.num_wann",
            )
        )
    if mode == "isolated" and system.get("occupations") != "fixed":
        issues.append(
            Issue(
                "warning",
                "wannier.isolated_metal",
                "Isolated bands assume an insulator (fixed occupations); a metal's bands "
                "cross the Fermi level, use the erfc mode.",
                "wannier.mode",
            )
        )
    if any(i.level == "error" for i in issues):
        return None, issues
    if mode == "isolated":
        num_bands = num_wann
    else:
        num_bands = max(post.nbnd or 0, math.ceil(1.5 * num_wann), n_occ + 8)
    mesh = mesh_from_spacing(structure.cell, post.wannier_kspacing, structure.pbc)
    setup = WannierSetup(
        mode,
        num_wann,
        num_bands,
        (mesh[0], mesh[1], mesh[2]),
        mode == "isolated",
        post.wannier_mu_ev,
        post.wannier_sigma_ev,
        tuple(post.wannier_projections),
        dict(post.wannier_win),
        fit=mode == "erfc" and post.wannier_fit,
    )
    return setup, issues


def nscf_for(scf: PwCalculation, setup: WannierSetup) -> PwCalculation:
    """The pw.x ``nscf`` run on the mesh, without symmetry."""
    points = setup.kpoints
    weights = np.full(len(points), 1.0 / len(points))
    klist = KList(points, weights, "crystal")
    return build_wannier_nscf(scf, klist, setup.num_bands, setup.exact_bands)


BAND_KPOINTS = f"{WANNIER_SEEDNAME}_band.kpt"


def read_band_kpoints(path: Path) -> NDArray[np.float64]:
    """The k-points (crystal) Wannier90 interpolated the bands at (``<seed>_band.kpt``)."""
    try:
        lines = path.read_text().splitlines()
        n = int(lines[0])
        points = np.array([[float(x) for x in line.split()[:3]] for line in lines[1 : n + 1]])
    except (OSError, ValueError, IndexError) as exc:
        raise WannierError(f"{path}: cannot read the interpolation k-points ({exc}).") from None
    if points.shape != (n, 3):
        raise WannierError(f"{path}: expected {n} k-points, found {len(points)}.")
    return points


def compare_nscf(
    scf: PwCalculation, setup: WannierSetup, points: NDArray[np.float64]
) -> PwCalculation:
    """The pw.x ``bands`` run at Wannier90's interpolation points (to compare with them)."""
    return build_bands_at(scf, KList(points, np.ones(len(points)), "crystal"), setup.num_bands)


# ============================================================== projectability fit
_PSI2 = re.compile(r"^\s*\|psi\|\^2\s*=\s*([-\d.]+)")
_EIG = re.compile(r"^={4}\s*e\(\s*\d+\)\s*=\s*([-\d.]+)\s*eV")
#: erfc(x) = 2 p at the projectability p that freezes a band (0.9: x = erfcinv(1.8))
FROZEN_PROJECTABILITY = 0.9
_ERFCINV_1_8 = -0.9061938024368232


@dataclass(frozen=True)
class ScdmFit:
    """The erfc weight ½·erfc((E − μ)/σ) fitted to the bands' projectability (eV)."""

    mu_ev: float
    sigma_ev: float
    froz_ev: float  # bands up to here project at least FROZEN_PROJECTABILITY on the wavefunctions
    states: int
    rms: float  # of the fit


def read_projectability(path: Path) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Eigenvalues (eV) and projectabilities |⟨ψ|Σφ⟩|² of every state in projwfc.x's output."""
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError as exc:
        raise WannierError(f"{path}: cannot read it ({exc.strerror or exc}).") from None
    energies: list[float] = []
    values: list[float] = []
    last: float | None = None
    for line in lines:
        if m := _EIG.match(line):
            last = float(m[1])
        elif (m := _PSI2.match(line)) and last is not None:
            energies.append(last)
            values.append(float(m[1]))
            last = None
    if not energies:
        raise WannierError(f"{path}: no projectabilities ('|psi|^2 = …'); did projwfc.x finish?")
    return np.array(energies), np.array(values)


def fit_scdm(energies: NDArray[np.float64], projectability: NDArray[np.float64]) -> ScdmFit:
    """Least-squares fit of p(E) = ½ erfc((E − μ)/σ) to the projectabilities (Vitale et al.:
    SCDM weights follow where the bands are made of the atomic functions). They then take
    ``scdm_mu`` = μ − 3σ, for SCDM without a frozen window; PWGui freezes the atomic bands and
    keeps μ, because there the shift does not help (Si: same bands; Al: 0.63 instead of 0.51 eV
    largest deviation, measured with QE 7.5). The frozen window
    ends where the fit drops to ``FROZEN_PROJECTABILITY``. Raises WannierError when the
    projectability never falls (no conduction states to separate) or never rises."""
    e = np.asarray(energies, float)
    p = np.clip(np.asarray(projectability, float), 0.0, 1.0)
    if e.size < 3:
        raise WannierError("Too few states to fit the projectability.")
    erfc = np.vectorize(math.erfc)

    def cost(mu: float, sigma: float) -> float:
        return float(np.mean((0.5 * erfc((e - mu) / sigma) - p) ** 2))

    span = float(e.max() - e.min())
    best = (math.inf, float(np.median(e)), 1.0)
    for mu in np.linspace(e.min(), e.max(), 121):
        for sigma in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
            c = cost(float(mu), sigma)
            if c < best[0]:
                best = (c, float(mu), sigma)
    _, mu, sigma = best
    step_mu, step_sigma = span / 120, sigma / 2
    for _ in range(60):  # shrinking pattern search
        improved = False
        for dm, ds in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            m2, s2 = mu + dm * step_mu, sigma + ds * step_sigma
            if s2 > 0.02 and cost(m2, s2) < best[0]:
                best = (cost(m2, s2), m2, s2)
                mu, sigma = m2, s2
                improved = True
        if not improved:
            step_mu, step_sigma = step_mu / 2, step_sigma / 2
    if sigma > span or not (e.min() < mu < e.max()):
        raise WannierError(
            "The projectability has no edge to fit: the bands are all (or none) made of the "
            "pseudopotentials' atomic wavefunctions. Set the erfc centre and width yourself."
        )
    froz = mu + sigma * _ERFCINV_1_8
    return ScdmFit(round(mu, 6), round(sigma, 6), round(froz, 6), int(e.size), math.sqrt(best[0]))


def pw2wannier_parameters(setup: WannierSetup, fermi_ev: float | None) -> dict[str, Any]:
    """The ``&INPUTPP`` variables beyond those PWGui manages (seed name, prefix, outdir)."""
    if setup.mode == "projections":
        return {}
    values: dict[str, Any] = {"scdm_proj": True, "scdm_entanglement": setup.mode}
    if setup.mode == "erfc":
        values["scdm_mu"] = round((fermi_ev or 0.0) + setup.mu_offset_ev, 6)
        values["scdm_sigma"] = setup.sigma_ev
    return values


def win_text(
    setup: WannierSetup,
    nscf: PwCalculation,
    path: KPath | None,
    fermi_ev: float | None,
) -> str:
    """``<seed>.win`` for ``nscf``'s structure and mesh."""
    structure = nscf.structure
    keys: dict[str, Any] = {
        "num_wann": setup.num_wann,
        "num_bands": int(nscf.get("system", "nbnd", setup.num_bands)),
        "num_iter": DEFAULT_NUM_ITER,
        "conv_tol": 1e-10,
        "mp_grid": " ".join(str(n) for n in setup.mesh),
        "bands_plot": path is not None,
    }
    if setup.mode != "projections":
        keys["auto_projections"] = True
    if setup.mode == "erfc":
        mu = (fermi_ev or 0.0) + setup.mu_offset_ev
        keys["dis_froz_max"] = round(setup.froz_ev if setup.froz_ev is not None else mu, 6)
        keys["dis_num_iter"] = 500
    if path is not None:
        keys["bands_num_points"] = max(1, int(path.counts[0][0]))
    keys.update({k.lower(): v for k, v in setup.win.items()})
    lines = [f"{k} = {win_value(v)}" for k, v in sorted(keys.items())]
    lines += ["", "begin unit_cell_cart", "ang"]
    lines += [" ".join(f"{x:.10f}" for x in row) for row in structure.cell]
    lines += ["end unit_cell_cart", "", "begin atoms_frac"]
    for symbol, frac in zip(structure.symbols, structure.scaled_positions, strict=True):
        lines.append(f"{symbol} " + " ".join(f"{x:.10f}" for x in frac))
    lines.append("end atoms_frac")
    if setup.mode == "projections":
        lines += ["", "begin projections", *setup.projections, "end projections"]
    if path is not None:
        lines += ["", "begin kpoint_path"]
        for labels in path.segments:
            for a, b in itertools.pairwise(labels):
                pa, pb = path.special_points[a], path.special_points[b]
                lines.append(
                    f"{a} "
                    + " ".join(f"{x:.10f}" for x in pa)
                    + f" {b} "
                    + " ".join(f"{x:.10f}" for x in pb)
                )
        lines.append("end kpoint_path")
    lines += ["", "begin kpoints"]
    lines += [" ".join(f"{x:.10f}" for x in k) for k in setup.kpoints]
    lines += ["end kpoints", ""]
    return "\n".join(lines)


def win_value(value: Any) -> str:
    if isinstance(value, bool):
        return ".true." if value else ".false."
    if isinstance(value, float):
        return f"{value:.10g}"
    return str(value)


# ====================================================================== readers
_CENTRE = re.compile(
    r"WF centre and spread\s+(\d+)\s+\(\s*([-\d.]+),\s*([-\d.]+),\s*([-\d.]+)\s*\)\s+([-\d.]+)"
)
_CONV = re.compile(r"^\s*(\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+<-- CONV")
_OMEGA = re.compile(r"(Omega\s+(?:I|D|OD|Total|IOD))\s*=\s*([-\d.]+)")


@dataclass(frozen=True)
class WannierResult:
    """What ``<seed>.wout`` says: the Wannier functions' centres (Å) and spreads (Å²), the
    spread's convergence and Ω (Å²) of the final state."""

    centres: NDArray[np.float64]  # (n, 3) Å, Cartesian
    spreads: NDArray[np.float64]  # (n,) Å²
    iterations: NDArray[np.int64]
    omega_history: NDArray[np.float64]  # total spread (Å²) per iteration
    gradient_history: NDArray[np.float64]  # RMS gradient per iteration
    omega: Mapping[str, float]  # "I", "D", "OD", "total"
    converged: bool

    @property
    def total_spread(self) -> float:
        return float(self.spreads.sum())


def read_wout(path: Path) -> WannierResult:
    """The final state of a Wannier90 run. Raises WannierError without one."""
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError as exc:
        raise WannierError(f"{path}: cannot read the Wannier90 log ({exc}).") from None
    final = next((i for i, line in enumerate(lines) if "Final State" in line), None)
    if final is None:
        raise WannierError(f"{path.name} has no 'Final State': the Wannier run did not finish.")
    rows = []
    for line in lines[final + 1 :]:
        m = _CENTRE.search(line)
        if m:
            rows.append([float(m.group(i)) for i in range(2, 6)])
        elif rows:
            break
    if not rows:
        raise WannierError(f"{path.name}: no Wannier function centres after 'Final State'.")
    data = np.array(rows)
    its, gradients, spreads, deltas = [], [], [], []
    for line in lines:
        c = _CONV.match(line)
        if c:
            its.append(int(c.group(1)))
            deltas.append(float(c.group(2)))
            gradients.append(float(c.group(3)))
            spreads.append(float(c.group(4)))
    omega: dict[str, float] = {}
    for line in lines[final:]:
        for name, value in _OMEGA.findall(line):
            key = name.split()[1].lower()
            omega["total" if key == "total" else key] = float(value)
    return WannierResult(
        data[:, :3],
        data[:, 3],
        np.array(its, dtype=np.int64),
        np.array(spreads),
        np.array(gradients),
        omega,
        bool(deltas) and abs(deltas[-1]) <= CONVERGED_DELTA,
    )


def read_band_dat(
    directory: Path, seed: str = WANNIER_SEEDNAME
) -> tuple[NDArray[np.float64], NDArray[np.float64], list[tuple[str, float]]]:
    """Wannier-interpolated bands: path distances (Å⁻¹, with 2π), energies ``(n_k, n_bands)``
    (eV) and the labelled points ``(label, distance)``. Raises WannierError when absent."""
    band = directory / f"{seed}_band.dat"
    try:
        text = band.read_text()
    except OSError as exc:
        raise WannierError(f"{band}: cannot read the interpolated bands ({exc}).") from None
    curves: list[NDArray[np.float64]] = []
    rows: list[list[float]] = []
    for line in [*text.splitlines(), ""]:
        if line.strip():
            rows.append([float(x) for x in line.split()[:2]])
        elif rows:
            curves.append(np.array(rows))
            rows = []
    if not curves:
        raise WannierError(f"{band.name} is empty.")
    distance = curves[0][:, 0]
    energies = np.stack([c[:, 1] for c in curves], axis=1)
    labels: list[tuple[str, float]] = []
    info = directory / f"{seed}_band.labelinfo.dat"
    if info.exists():
        for line in info.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 3:
                labels.append((parts[0], float(parts[2])))
    return distance, energies, labels


__all__ = [
    "BAND_KPOINTS",
    "CONVERGED_DELTA",
    "DEFAULT_NUM_ITER",
    "ScdmFit",
    "WannierError",
    "WannierResult",
    "WannierSetup",
    "chi_count",
    "compare_nscf",
    "fit_scdm",
    "mesh_points",
    "nscf_for",
    "pw2wannier_parameters",
    "read_band_dat",
    "read_band_kpoints",
    "read_projectability",
    "read_wout",
    "resolved_mode",
    "wannier_setup",
    "win_text",
]
