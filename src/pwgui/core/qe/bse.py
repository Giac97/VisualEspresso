# SPDX-License-Identifier: GPL-3.0-or-later
"""Optical absorption with excitons (M6 WP8): the Bethe–Salpeter equation in Yambo, on the G₀W₀
run of :mod:`pwgui.core.qe.gw`.

``yambo`` builds the electron-hole kernel (resonant part, static screening from the GW run) on the
GW run's k-mesh, with its quasiparticle energies, and diagonalizes it or, for large matrices,
gets the spectrum by the Haydock recursion. ``ypp`` then lists the excitons. Facts these rules
rest on, checked with Yambo 5.3.0:

- Databases of another step are found through ``-J "<own>,<other>"``, but **not in a directory
  named like its parent** (``../gw/gw``): yambo then recomputes the screening without a word.
- If the quasiparticle database cannot be read, yambo warns, goes on with the DFT energies and ends
  successfully: :func:`read_spectrum` refuses such a run.
- With spin polarization the list has the triplets too (dark); an unpolarized run only has
  the singlets. Solid He run both ways gives the same spectrum to 1e-6.
- ypp ends with "Game Over" even if it found no excitons: success is its table.
- With a truncated Coulomb interaction (slabs) the result is the 2D polarizability ``alpha`` (a
  length, in bohr), not ε, which would depend on the vacuum.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from pwgui.core.qe import gw
from pwgui.core.qe.options import PostOptions
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.qe.validate import Issue

#: job names (-J) of the BSE run and of the exciton list
JOB = "eh"
LIST_JOB = "sorted"
SOLVERS = ("diagonalization", "haydock")
#: electron-hole pairs above which the matrix gets too large to diagonalize without a thought
#: (single precision complex: 3 GB)
LARGE_MATRIX = 20_000
#: strength (relative to the strongest) above which an exciton counts as bright
BRIGHT = 0.01
STEP_EV = 0.01


class BseError(gw.GwError):
    """A spectrum that cannot be read."""


def pair_bands(scf: PwCalculation, post: PostOptions) -> tuple[int, int]:
    """First and last band of the electron-hole pairs (1-based), for both spins."""
    return gw.window(scf, post.bse_valence, post.bse_conduction)


def matrix_size(scf: PwCalculation, post: PostOptions) -> int:
    """Electron-hole pairs: k-points of the full mesh × valence × conduction bands, of each
    spin (light keeps the spin)."""
    first, last = pair_bands(scf, post)
    pairs = sum(max(0, n - first + 1) * (last - n) for n in gw.filled(scf))
    return math.prod(gw.mesh_for(scf, post)) * pairs


def bse_issues(scf: PwCalculation, post: PostOptions) -> list[Issue]:
    """What the BSE run adds to :func:`pwgui.core.qe.gw.gw_issues`."""
    issues: list[Issue] = []

    def add(level: str, code: str, message: str, where: str) -> None:
        issues.append(Issue(level, f"bse.{code}", message, where))  # type: ignore[arg-type]

    if post.bse_valence < 1 or post.bse_conduction < 1:
        add("error", "range", "Use at least one valence and one conduction band.", "bse.range")
    else:
        first, last = pair_bands(scf, post)
        low, high = gw.band_range(scf, post)
        if first < low or last > high:
            add(
                "error",
                "range",
                f"The electron-hole pairs use bands {first} to {last}, but GW corrects only bands "
                f"{low} to {high}: correct more bands or use fewer.",
                "bse.range",
            )
        size = matrix_size(scf, post)
        if post.bse_solver == "diagonalization" and size > LARGE_MATRIX:
            memory = 8 * size**2 / 1e9
            add(
                "warning",
                "size",
                f"The electron-hole matrix has {size} pairs (about {memory:.0f} GB to "
                "diagonalize). The Haydock solver needs far less, but lists no excitons.",
                "bse.solver",
            )
    if post.bse_solver not in SOLVERS:
        add("error", "solver", f"Unknown solver: use {' or '.join(SOLVERS)}.", "bse.solver")
    if post.bse_wmax_ev <= 0:
        add("error", "energies", "The highest energy must be positive.", "bse.wmax")
    if post.bse_broadening_ev <= 0:
        add("error", "broadening", "The broadening must be positive.", "bse.broadening")
    return issues


def bse_text(scf: PwCalculation, post: PostOptions, gw_job: str) -> str:
    """Yambo's input. ``gw_job``: the GW run's database directory, relative to the step's. The
    screening variables repeat the GW run's, so that its databases are used."""
    bands = gw.nbnd_for(scf, post)
    first, last = pair_bands(scf, post)
    axis = gw.slab_axis(scf.structure)
    # light polarized in the periodic directions
    field = " | ".join(f"{x:.6f}" for x in gw.field_direction(scf.structure))
    exchange = gw.exchange_ry(scf, post)
    lines = [
        "optics                           # linear response",
        "bse                              # Bethe-Salpeter equation",
        "bss                              # its solver",
        "ppa                              # screening: the GW run's plasmon-pole model",
        "rim_cut                          # Coulomb interaction: random integration, cutoff",
        "dipoles",
        "em1d",
        f"RandQpts= {post.gw_rim_points}",
        "RandGvec= 100              RL",
    ]
    if axis is not None:
        lines.append(f'CUTGeo= "slab {"xyz"[axis]}"')
    lines += [
        'Chimod= "HARTREE"',
        'BSKmod= "SEX"',
        'BSEmod= "resonant"',
        f'BSSmod= "{"h" if post.bse_solver == "haydock" else "d"}"',
        f"BSENGexx= {exchange:g}  Ry",
        f"BSENGBlk= {post.gw_block_ry:g}  Ry",
        f'KfnQPdb= "E < {gw_job}/ndb.QP"',
        "% BSEQptR",
        "  1 | 1 |",
        "%",
        "% BSEBands",
        f"  {first} | {last} |",
        "%",
        "% BEnRange",
        f"  0.0 | {post.bse_wmax_ev:g} | eV",
        "%",
        "% BDmRange",
        f"  {post.bse_broadening_ev:g} | {post.bse_broadening_ev:g} | eV",
        "%",
        f"BEnSteps= {round(post.bse_wmax_ev / STEP_EV) + 1}",
        "% BLongDir",
        f"  {field} |",
        "%",
        *gw.screening_lines(bands, post.gw_block_ry, field),
    ]
    if post.bse_solver == "diagonalization":
        lines.append("WRbsWF                           # exciton states, for ypp")
    return "\n".join(lines) + "\n"


# ====================================================================== results
@dataclass(frozen=True)
class Spectrum:
    """Absorption with and without the electron-hole interaction, both with GW energies."""

    quantity: str  # "epsilon", or "alpha" (2D polarizability, bohr)
    energies_ev: NDArray[np.float64]
    imaginary: NDArray[np.float64]
    real: NDArray[np.float64]
    imaginary_ip: NDArray[np.float64]  # independent quasiparticles
    real_ip: NDArray[np.float64]


@dataclass(frozen=True)
class Excitons:
    """Energies (ascending) and strengths relative to the strongest."""

    energies_ev: NDArray[np.float64]
    strengths: NDArray[np.float64]

    @property
    def lowest(self) -> float:
        return float(self.energies_ev[0])

    @property
    def lowest_bright(self) -> float | None:
        bright = np.flatnonzero(self.strengths >= BRIGHT)
        return float(self.energies_ev[bright[0]]) if len(bright) else None


def read_rows(path: Path, columns: int) -> NDArray[np.float64]:
    rows = []
    for line in path.read_text(errors="replace").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            row = [float(x) for x in line.split()[:columns]]
        except ValueError:
            raise BseError(f"{path}: unreadable line {line.strip()!r}.") from None
        if len(row) < columns:
            raise BseError(f"{path}: expected {columns} columns, found {len(row)}.")
        rows.append(row)
    table = np.array(rows, dtype=float)
    if not len(table) or not np.isfinite(table).all():
        raise BseError(f"{path}: no complete table of numbers.")
    return table


def read_spectrum(stepdir: str | Path) -> Spectrum:
    """The spectrum of a BSE step; the Haydock solver's extra columns (its previous iteration) are
    left out."""
    stepdir = Path(stepdir)
    report = gw.newest(stepdir, f"r-{JOB}_*")
    text = report.read_text(errors="replace") if report is not None else ""
    if "I/O problems in reading QP database" in text:
        raise BseError(
            f"{stepdir}: Yambo could not read the GW run's quasiparticle energies and used the "
            "DFT ones instead. Run the gw step again, then this one."
        )
    for quantity, stem in (("alpha", "alpha"), ("epsilon", "eps")):
        path = gw.newest(stepdir, f"o-{JOB}.{stem}_q1_*")
        if path is not None:
            t = read_rows(path, 5)
            return Spectrum(quantity, t[:, 0], t[:, 1], t[:, 2], t[:, 3], t[:, 4])
    raise BseError(f"{stepdir}: no o-{JOB}.eps or o-{JOB}.alpha file. Did yambo finish?")


def read_excitons(stepdir: str | Path) -> Excitons:
    path = gw.newest(Path(stepdir), f"o-{LIST_JOB}.exc_qpt1_E_sorted*")
    if path is None:
        raise BseError(f"{stepdir}: no list of excitons. Did ypp find the BSE run's databases?")
    t = read_rows(path, 2)
    order = np.argsort(t[:, 0], kind="stable")
    return Excitons(t[order, 0], t[order, 1])


__all__ = [
    "BRIGHT",
    "JOB",
    "LARGE_MATRIX",
    "LIST_JOB",
    "SOLVERS",
    "BseError",
    "Excitons",
    "Spectrum",
    "bse_issues",
    "bse_text",
    "matrix_size",
    "pair_bands",
    "read_excitons",
    "read_rows",
    "read_spectrum",
]
