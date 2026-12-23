# SPDX-License-Identifier: GPL-3.0-or-later
"""Phonon-mediated superconductivity with EPW (M6 WP13): the Eliashberg function α²F(ω) and the
coupling λ, Tc from it, and the gap from the Eliashberg equations.

Steps of the ``superconductivity`` property: the phonon steps and the coupling of core.qe.epw, then
``a2f`` (α²F on fine meshes), ``tc`` (the linearized isotropic Eliashberg equation, whose largest
eigenvalue is 1 at Tc) and ``gap`` (the gap at a list of temperatures).

Facts of EPW 6.0 (QE 7.5's sources), checked in its sources and with real runs:

- α²F does not depend on μ*, so the ``a2f`` step runs with :data:`A2F_MUC` and PWGui applies μ*
  itself (:func:`tc_estimates`, EPW's formulas): another μ* only runs the last steps again. EPW
  stops ("initial guess for gap edge should be > 0") when its own estimate of Tc is too small.
- Without ``wscut`` EPW takes no Matsubara frequency at all: it is always written.
- The equations read ``<prefix>.a2f`` alone (isotropic) or the matrix elements in
  ``<prefix>.ephmat`` too (anisotropic), written by any number of processes.
- No Padé approximants (``lpade``): with a thousand frequencies they are NaN, and EPW starts the
  next temperature from them. The gap is that at the first Matsubara frequency.
- The first temperature that does not converge ends EPW's loop, with a successful exit.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from pwgui.core.qe import epw, wannier
from pwgui.core.qe.fortran import format_value
from pwgui.core.qe.kpoints import mesh_from_spacing
from pwgui.core.qe.options import PostOptions
from pwgui.core.qe.phonon import is_metal
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.qe.validate import Issue
from pwgui.core.structure.model import Structure

GAP_MODES = ("isotropic", "anisotropic", "none")
#: μ* of the ``a2f`` step: small, so that EPW does not stop at a weak coupling
A2F_MUC = 0.01
#: broadening of the phonon energies in α²F (meV)
PHONON_SMEARING_MEV = 0.5
#: phonons below this are left out (cm⁻¹): the acoustic ones at Γ, and imaginary ones
MIN_PHONON_CM1 = 5.0
FREQUENCY_POINTS = 500
#: an anisotropic solution takes 20 to 100 iterations, but hundreds just below its Tc
MAX_ITERATIONS = {"isotropic": 500, "anisotropic": 200}
#: change of the gap at which the equations count as solved
GAP_THRESHOLD = 1e-4
#: cutoff of the Matsubara frequencies, in highest phonon energies; the lower one where there would
#: be more than :data:`MAX_MATSUBARA` frequencies
CUTOFFS = (10.0, 5.0)
MAX_MATSUBARA = 1000
#: temperatures of the ``tc`` step, relative to the Allen–Dynes estimate
TC_RANGE = (0.5, 2.0)
TC_POINTS = 16
#: temperatures of the ``gap`` step when none are given, relative to the isotropic Tc
GAP_FRACTIONS = (0.2, 0.4, 0.55, 0.7, 0.8, 0.88, 0.94, 0.98)
#: an anisotropic gap closes above the isotropic Tc
ANISOTROPIC_FRACTIONS = (0.3, 0.6, 0.8, 1.0, 1.2, 1.5)
#: the Fermi window should hold this many electron smearings
MIN_WINDOW_SMEARINGS = 4.0
COARSE_FINE_MESH = 0.25
KB_MEV = 1000 * epw.KB_EV


class SupercondError(epw.EpwError):
    """A superconductivity run that cannot be set up or read."""


# ====================================================================== setup
def fine_meshes(
    structure: Structure, post: PostOptions
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """The interpolated k- and q-mesh; EPW needs the first to be a multiple of the second."""
    q = mesh_from_spacing(structure.cell, post.supercond_fine_qspacing, structure.pbc)
    k = mesh_from_spacing(structure.cell, post.supercond_fine_kspacing, structure.pbc)
    n1, n2, n3 = (b * math.ceil(a / b) for a, b in zip(k, q, strict=True))
    return (n1, n2, n3), (q[0], q[1], q[2])


def unsupported(scf: PwCalculation) -> Issue | None:
    """What excludes superconductivity whatever its settings (beyond the phonons' own limits)."""
    if (blocked := epw.coupling_unsupported(scf, "supercond")) is not None:
        return blocked
    if not is_metal(scf):
        return Issue(
            "error",
            "supercond.insulator",
            "Superconductivity needs a metal: use smearing occupations.",
            "system.occupations",
        )
    return None


def supercond_issues(scf: PwCalculation, post: PostOptions) -> list[Issue]:
    """What stops the superconductivity steps, and settings to reconsider."""
    blocked = unsupported(scf)
    if blocked is not None:
        return [blocked]
    _, issues = epw.epw_setup(scf, post)
    issues += epw.grid_issues(scf, "supercond")

    def add(level: str, code: str, message: str, where: str) -> None:
        issues.append(Issue(level, f"supercond.{code}", message, where))  # type: ignore[arg-type]

    if not 0 <= post.supercond_muc < 1:
        add("error", "muc", "The Coulomb pseudopotential μ* lies between 0 and 1 (usually 0.1 to "
            "0.16).", "supercond.muc")  # fmt: skip
    if post.supercond_gap not in GAP_MODES:
        add("error", "gap", f"The gap is {', '.join(GAP_MODES)}.", "supercond.gap")
    temperatures = post.supercond_temperatures
    if temperatures and min(temperatures) <= 0:
        add("error", "temperatures", "Temperatures must be above 0 K.", "supercond.t")
    elif len(temperatures) > epw.MAX_TEMPERATURES:
        add("error", "temperatures", f"EPW takes at most {epw.MAX_TEMPERATURES} temperatures.",
            "supercond.t")  # fmt: skip
    if post.supercond_smearing_ev <= 0:
        add("error", "smearing", "The electron smearing must be positive.", "supercond.smearing")
    if post.supercond_window_ev <= 0:
        add("error", "window", "The Fermi window must be positive.", "supercond.window")
    elif post.supercond_window_ev < MIN_WINDOW_SMEARINGS * post.supercond_smearing_ev:
        add(
            "warning",
            "window",
            "The Fermi window cuts off smeared states: use at least "
            f"{MIN_WINDOW_SMEARINGS * post.supercond_smearing_ev:.2g} eV "
            f"({MIN_WINDOW_SMEARINGS:g} times the electron smearing).",
            "supercond.window",
        )
    spacings = (post.supercond_fine_kspacing, post.supercond_fine_qspacing)
    if min(spacings) <= 0:
        add("error", "fine_mesh", "The fine mesh spacings must be positive.", "supercond.fine")
    elif spacings[0] > COARSE_FINE_MESH:
        points = "×".join(str(i) for i in fine_meshes(scf.structure, post)[0])
        add(
            "warning",
            "fine_mesh",
            f"The fine k-mesh ({points}) samples the Fermi surface coarsely: use a spacing of "
            f"{COARSE_FINE_MESH:g} Å⁻¹ or less and compare two.",
            "supercond.fine",
        )
    return issues


# ====================================================================== inputs
def _fine_values(structure: Structure, post: PostOptions) -> list[tuple[str, str]]:
    f = format_value
    k, q = fine_meshes(structure, post)
    values = [
        ("mp_mesh_k", f(True)),
        ("fsthick", f(float(post.supercond_window_ev))),
        ("degaussw", f(float(post.supercond_smearing_ev))),
        ("degaussq", f(PHONON_SMEARING_MEV)),
        ("nqstep", f(FREQUENCY_POINTS)),
        ("eps_acoustic", f(MIN_PHONON_CM1)),
    ]
    values += [(f"nkf{i + 1}", f(n)) for i, n in enumerate(k)]
    values += [(f"nqf{i + 1}", f(n)) for i, n in enumerate(q)]
    return values


def a2f_text(
    scf: PwCalculation, post: PostOptions, setup: wannier.WannierSetup, outdir: str
) -> str:
    """``epw.in`` of the ``a2f`` step: the coupling between states at the Fermi level on the fine
    meshes (kept for the anisotropic equations) and α²F."""
    f = format_value
    values = epw.common_values(scf, post, setup, outdir, f"./{epw.SAVE_DIR}")
    values += [
        ("epwwrite", f(False)),
        ("epwread", f(True)),
        ("wannierize", f(False)),
        ("ephwrite", f(True)),
        ("eliashberg", f(True)),
        ("restart_step", f(epw.RESTART_STEP)),
        ("temps", f(1.0)),
        ("muc", f"{f(A2F_MUC)}  ! PWGui applies the real one to the result"),
        *_fine_values(scf.structure, post),
    ]
    return epw.namelist_text("Eliashberg function", values)


def _solver_values(
    scf: PwCalculation,
    post: PostOptions,
    setup: wannier.WannierSetup,
    temperatures: Sequence[float],
    top_mev: float,
    outdir: str,
) -> list[tuple[str, str]]:
    f = format_value
    values = [
        (k, v)
        for k, v in epw.common_values(scf, post, setup, outdir, f"./{epw.SAVE_DIR}")
        if k != "elph"
    ]
    values += [
        ("ep_coupling", f(False)),
        ("elph", f(False)),
        ("epwwrite", f(False)),
        ("epwread", f(True)),
        ("wannierize", f(False)),
        ("ephwrite", f(False)),
        ("eliashberg", f(True)),
        ("limag", f(True)),
        ("muc", f(float(post.supercond_muc))),
        ("wscut", f(round(cutoff_ev(top_mev, min(temperatures)), 6))),
        ("nsiter", f(MAX_ITERATIONS.get(post.supercond_gap, 500))),
        ("nstemp", f(len(temperatures))),
        ("temps", ", ".join(f(float(t)) for t in temperatures)),
        *_fine_values(scf.structure, post),
    ]
    return values


def tc_text(
    scf: PwCalculation,
    post: PostOptions,
    setup: wannier.WannierSetup,
    temperatures: Sequence[float],
    top_mev: float,
    outdir: str,
    prefix: str,
) -> str:
    """``epw.in`` of the ``tc`` step; ``top_mev`` is the end of α²F."""
    f = format_value
    values = _solver_values(scf, post, setup, temperatures, top_mev, outdir)
    values += [("liso", f(True)), ("fila2f", f(f"{prefix}.a2f")), ("tc_linear", f(True))]
    return epw.namelist_text("Critical temperature, isotropic Eliashberg equation", values)


def gap_text(
    scf: PwCalculation,
    post: PostOptions,
    setup: wannier.WannierSetup,
    temperatures: Sequence[float],
    top_mev: float,
    outdir: str,
    prefix: str,
) -> str:
    """``epw.in`` of the ``gap`` step."""
    f = format_value
    values = _solver_values(scf, post, setup, temperatures, top_mev, outdir)
    values.append(("conv_thr_iaxis", f(GAP_THRESHOLD)))
    if post.supercond_gap == "anisotropic":
        values.append(("laniso", f(True)))
    else:
        values += [("liso", f(True)), ("fila2f", f(f"{prefix}.a2f"))]
    return epw.namelist_text(f"Superconducting gap, {post.supercond_gap}", values)


def solver_links(
    a2f_dir: Path, outdir: str, prefix: str, target: str, anisotropic: bool
) -> dict[str, Path]:
    """The ``a2f`` step's files for the equations; ``target`` is the run's own outdir."""
    names = [f"{prefix}.a2f", "crystal.fmt"]
    links = {name: a2f_dir / name for name in names}
    if anisotropic:
        links["selecq.fmt"] = a2f_dir / "selecq.fmt"
        links[f"{target}/{prefix}.ephmat"] = a2f_dir / outdir / f"{prefix}.ephmat"
    for path in links.values():
        if not path.exists():
            raise SupercondError(f"{path} is missing: the a2f step has to run again.")
    return links


# ====================================================================== α²F and Tc estimates
@dataclass(frozen=True, eq=False)
class Spectrum:
    """α²F(ω) and what EPW derives from it."""

    energies_mev: NDArray[np.float64]
    a2f: NDArray[np.float64]
    cumulative: NDArray[np.float64]  # λ(ω) = 2 ∫ α²F/ω up to ω
    summed_lambda: float  # λ from the matrix elements, without broadening the phonons
    electron_smearing_ev: float

    @property
    def coupling(self) -> float:
        return float(self.cumulative[-1])


def read_a2f(path: Path) -> Spectrum:
    """``<prefix>.a2f``: energies (meV), α²F at ten phonon broadenings, then λ(ω) at each."""
    try:
        lines = path.read_text().splitlines()
        rows = []
        for line in lines[1:]:
            fields = line.split()
            if len(fields) < 3 or not re.match(r"^[-+.\d]", fields[0]):
                break
            rows.append([float(x) for x in fields])
        data = np.array(rows, float)
        smearings = (data.shape[1] - 1) // 2
        tail = "\n".join(lines[len(rows) + 1 :])
        found = {
            key: float(re.search(rf"^\s*{re.escape(key)}\s*(\S+)", tail, re.M)[1])  # type: ignore[index]
            for key in ("Summed el-ph coupling", "Electron smearing (eV)")
        }
    except (OSError, ValueError, IndexError, TypeError) as exc:
        raise SupercondError(f"{path}: cannot read the Eliashberg function ({exc}).") from None
    if not np.isfinite(data).all():
        raise SupercondError(f"{path}: the Eliashberg function is not a number.")
    return Spectrum(
        data[:, 0],
        data[:, 1],
        data[:, 1 + smearings],
        found["Summed el-ph coupling"],
        found["Electron smearing (eV)"],
    )


@dataclass(frozen=True)
class TcEstimate:
    """Tc (K) from λ and two averages of the phonon energies; 0 where μ* outweighs λ."""

    muc: float
    omega_log_mev: float
    omega_2_mev: float
    mcmillan: float
    allen_dynes: float  # with the corrections for strong coupling and the spectrum's shape


def tc_estimates(spectrum: Spectrum, muc: float) -> TcEstimate:
    """McMillan's formula in Dynes' form, and that of Allen and Dynes (PRB 12, 905 (1975))."""
    w, a2f = spectrum.energies_mev, spectrum.a2f
    step = w[-1] / len(w)  # EPW's sums, to give its numbers
    lam = float(2 * step * np.sum(a2f / w))
    if lam <= 0:
        return TcEstimate(muc, 0.0, 0.0, 0.0, 0.0)
    log = math.exp(float(2 * step * np.sum(a2f * np.log(w) / w)) / lam)
    second = math.sqrt(float(2 * step * np.sum(a2f * w)) / lam)
    attraction = lam - muc * (1 + 0.62 * lam)
    if attraction <= 0:
        return TcEstimate(muc, log, second, 0.0, 0.0)
    tc = log / 1.2 * math.exp(-1.04 * (1 + lam) / attraction) / KB_MEV
    ratio = second / log
    strong = (1 + (lam / (2.46 * (1 + 3.8 * muc))) ** 1.5) ** (1 / 3)
    shape = 1 + (ratio - 1) * lam**2 / (lam**2 + (1.82 * (1 + 6.3 * muc) * ratio) ** 2)
    return TcEstimate(muc, log, second, tc, tc * strong * shape)


def lowest_temperature(top_mev: float) -> float:
    """The lowest temperature (K) at which the equations need at most :data:`MAX_MATSUBARA`
    frequencies."""
    return CUTOFFS[1] * top_mev / (2 * math.pi * KB_MEV * MAX_MATSUBARA)


def cutoff_ev(top_mev: float, temperature: float) -> float:
    """``wscut``: ten times the highest phonon energy, down to five at low temperatures."""
    high, low = (factor * top_mev for factor in CUTOFFS)
    return max(low, min(high, 2 * math.pi * KB_MEV * temperature * MAX_MATSUBARA)) / 1000


def nothing_to_solve(spectrum: Spectrum, muc: float) -> str:
    """Why there is no superconducting state to look for, or an empty string."""
    tc, floor = tc_estimates(spectrum, muc).allen_dynes, lowest_temperature(
        float(spectrum.energies_mev[-1])
    )  # fmt: skip
    if tc * TC_RANGE[1] > 2 * floor:
        return ""
    start = f"Not needed: λ = {spectrum.coupling:.2f} with μ* = {muc:g} gives "
    if not tc:
        return start + "no superconductivity."
    return (
        f"{start}a Tc of {tc:.2g} K only, below what the Eliashberg equations can resolve "
        f"({floor:.2g} K)."
    )


def tc_temperatures(spectrum: Spectrum, muc: float) -> tuple[float, ...]:
    """Around the Allen–Dynes estimate, evenly on a logarithmic scale."""
    tc = tc_estimates(spectrum, muc).allen_dynes
    floor = lowest_temperature(float(spectrum.energies_mev[-1]))
    low, high = max(floor, TC_RANGE[0] * tc), TC_RANGE[1] * tc
    return tuple(round(float(t), 4) for t in np.geomspace(low, high, TC_POINTS))


def gap_temperatures(post: PostOptions, tc: float, top_mev: float) -> tuple[float, ...]:
    """The temperatures given, or some below ``tc`` (K); rising, as EPW stops at the first one
    without a solution."""
    if post.supercond_temperatures:
        return tuple(sorted(post.supercond_temperatures))
    anisotropic = post.supercond_gap == "anisotropic"
    floor = lowest_temperature(top_mev)
    fractions = ANISOTROPIC_FRACTIONS if anisotropic else GAP_FRACTIONS
    return tuple(dict.fromkeys(round(max(floor, x * tc), 4) for x in fractions))


# ====================================================================== the equations' results
@dataclass(frozen=True, eq=False)
class Eigenvalues:
    """The largest eigenvalue of the linearized equation by temperature: above 1 the normal state is
    unstable."""

    temperatures: NDArray[np.float64]
    values: NDArray[np.float64]

    @property
    def tc(self) -> float | None:
        """Where it is 1, interpolated in log T; None outside the temperatures."""
        above = np.flatnonzero((self.values[:-1] >= 1) & (self.values[1:] < 1))
        if not len(above):
            return None
        i = int(above[0])
        (a, b), (x, y) = self.values[i : i + 2], np.log(self.temperatures[i : i + 2])
        return float(math.exp(x + (a - 1) / (a - b) * (y - x)))


_EIGENVALUE = re.compile(r"^\s+(\d+\.\d+)\s+(-?\d+\.\d{7})\s+\d+\s+\d+\.\d+\s+\d+\s*$")


def read_eigenvalues(path: Path) -> Eigenvalues:
    lines = _lines(path)
    rows = [(float(m[1]), float(m[2])) for line in lines if (m := _EIGENVALUE.match(line))]
    if not rows:
        raise SupercondError(f"{path}: no eigenvalues. Did EPW finish?")
    data = np.array(rows)
    return Eigenvalues(data[:, 0], data[:, 1])


@dataclass(frozen=True)
class Gap:
    """The solution at one temperature (meV). ``lowest`` and ``highest`` are those on the Fermi
    surface; of the isotropic equation they are the same."""

    temperature: float
    gap: float  # at the first Matsubara frequency
    lowest: float
    highest: float
    free_energy: float  # of the superconducting relative to the normal state
    iterations: int
    converged: bool


_TEMPERATURE = re.compile(r"^\s*temp\(\s*\d+\)\s*=\s*(\S+) K")
_ROW = re.compile(r"^\s+(\d+)((?:\s+-?\d\.\d+E[+-]\d+){3,5})\s*$")
_RANGE = re.compile(r"Min\. / Max\. values of superconducting gap =\s*(\S+)\s+(\S+) meV")
_FREE = re.compile(r"Free energy =\s*(\S+) meV")


def read_gaps(path: Path) -> list[Gap]:
    """The gap at each temperature that EPW came to."""
    out: list[Gap] = []
    blocks: list[tuple[float, list[str]]] = []
    for line in _lines(path):
        if m := _TEMPERATURE.match(line):
            blocks.append((float(m[1]), []))
        elif blocks:
            blocks[-1][1].append(line)
    for temperature, lines in blocks:
        text = "\n".join(lines)
        rows = [m for line in lines if (m := _ROW.match(line))]
        if not rows:
            continue
        gap = float(rows[-1][2].split()[2])
        ranges, free = _RANGE.search(text), _FREE.search(text)
        low, high = (float(ranges[1]), float(ranges[2])) if ranges else (gap, gap)
        out.append(
            Gap(
                temperature,
                gap,
                low,
                high,
                float(free[1]) if free else 0.0,
                int(rows[-1][1]),
                "Convergence was reached in nsiter" in text,
            )
        )
    if not out:
        raise SupercondError(f"{path}: no solution of the Eliashberg equations. Did EPW finish?")
    return out


def read_distribution(path: Path) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """``<prefix>.imag_aniso_gap0_<T>``: gaps (meV) and their weight on the Fermi surface, scaled to
    a maximum of 1."""
    try:
        data = np.loadtxt(path, comments="#", ndmin=2)
        return data[:, 1], data[:, 3]
    except (OSError, ValueError, IndexError) as exc:
        raise SupercondError(f"{path}: cannot read the gaps ({exc}).") from None


def distribution_files(directory: Path) -> dict[float, Path]:
    """By temperature, as EPW writes it into the name (``…gap0_004.50``)."""
    out = {}
    for path in sorted(directory.glob("*.imag_aniso_gap0_*")):
        try:
            out[float(path.name.rpartition("_")[2])] = path
        except ValueError:  # .frmsf, .cube
            continue
    return out


_DOS = re.compile(r"DOS\(states/spin/eV/Unit Cell\)\s*=\s*(\S+)")
_FERMI = re.compile(r"Fermi level \(eV\)\s*=\s*(\S+)")


def read_fermi_level(path: Path) -> tuple[float, float]:
    """(E_F in eV, states per spin and eV per cell there) on the fine mesh, from the ``a2f``
    step's output."""
    text = "\n".join(_lines(path))
    levels, dos = _FERMI.findall(text), _DOS.findall(text)
    if not levels or not dos:
        raise SupercondError(f"{path}: no Fermi level. Did EPW finish?")
    level, states = (float(x[-1].replace("D", "E")) for x in (levels, dos))
    return level, states


def dos_at(
    h: epw.Hamiltonian,
    mesh: tuple[int, int, int],
    fermi_ev: float,
    smearing_ev: float,
    spinors: bool = False,
) -> float:
    """States per spin and eV per cell at ``fermi_ev`` from the interpolated bands (Gaussian
    broadening, as EPW's). λ is proportional to it, so two meshes show how well one samples the
    Fermi surface."""
    x = (h.energies(wannier.mesh_points(mesh)) - fermi_ev) / smearing_ev
    total = float(np.sum(np.exp(-(x**2)))) / (math.sqrt(math.pi) * smearing_ev * len(x))
    return total / 2 if spinors else total


def _lines(path: Path) -> list[str]:
    try:
        return path.read_text(errors="replace").splitlines()
    except OSError as exc:
        raise SupercondError(f"{path}: cannot read it ({exc.strerror or exc}).") from None


__all__ = [
    "GAP_MODES",
    "Eigenvalues",
    "Gap",
    "Spectrum",
    "SupercondError",
    "TcEstimate",
    "a2f_text",
    "cutoff_ev",
    "distribution_files",
    "dos_at",
    "fine_meshes",
    "gap_temperatures",
    "gap_text",
    "lowest_temperature",
    "nothing_to_solve",
    "read_a2f",
    "read_distribution",
    "read_eigenvalues",
    "read_fermi_level",
    "read_gaps",
    "solver_links",
    "supercond_issues",
    "tc_estimates",
    "tc_temperatures",
    "tc_text",
    "unsupported",
]
