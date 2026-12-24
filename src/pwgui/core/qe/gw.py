# SPDX-License-Identifier: GPL-3.0-or-later
"""Quasiparticle energies with Yambo (M6 WP7): one-shot G₀W₀ in the plasmon-pole approximation
(Godby–Needs) on top of a pw.x run of an insulator or semiconductor.

``nscf`` on a symmetry-reduced mesh with many empty bands → ``p2y`` (writes Yambo's ``SAVE``) →
``yambo`` without an input (its setup, which every other run needs) → ``yambo`` with the GW
input. Facts these rules rest on, checked with Yambo 5.3.0 and QE 7.5:

- p2y takes norm-conserving files and symmorphic symmetries only: the nscf run sets
  ``force_symmorphic``. Its SCF does not need it.
- Yambo's ⟨V_xc⟩ includes nonlinear core corrections and agrees with QE's (pw2bgw.x) to 1e-5 eV
  when ``VXCRLvcs`` spans the density cutoff; a smaller one would shift every level.
- p2y and yambo exit with status 0 on errors. Success is in their report files.
- ``%QPkrange`` ends at the last irreducible k-point even if it asks for more, so the number of
  points of the full mesh is a bound that needs no symmetry analysis.
- **Spin-polarized runs** (M6 WP15): p2y aborts on two Fermi energies (``tot_magnetization``), so
  the nscf run is smeared with one. Yambo's zero of energy is then the Fermi level: the tables are
  shifted to the valence band maximum. Up and down can have different numbers of filled bands.
- **Spin–orbit coupling:** a band holds one electron; numbers of bands to correct are doubled.
- A stopped run leaves its databases in ``qp/``; the same command continues from them.

The corrections E_QP - E_DFT vary slowly with k, the energies do not: bands along a path are the
DFT bands of a pw.x run there plus the interpolated corrections.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from pwgui.core.qe.electronic import BandStructure
from pwgui.core.qe.kpoints import KMesh, mesh_from_spacing
from pwgui.core.qe.options import PostOptions, build_gw_nscf, occupied_bands
from pwgui.core.qe.pw_input import PwCalculation
from pwgui.core.qe.pw_rules import functional_kind
from pwgui.core.qe.validate import Issue
from pwgui.core.structure.model import Structure
from pwgui.errors import PwguiError

#: job name (-J): Yambo's databases go to this directory, its results to ``o-qp.qp``. Not "gw": a
#: later step would not find its databases in ``../gw/gw`` (see core.qe.bse)
JOB = "qp"
#: empty states up to about this energy (eV, free electrons in the cell) when no number is given
DEFAULT_BAND_ENERGY_EV = 80.0
#: ħ²/2m in eV·Å²
_HBAR2_2M = 3.80998
#: share of the bands and of the block size in the convergence check's cheaper runs
CHECK_FRACTIONS = (0.5, 0.75)
#: largest disagreement of Yambo's and pw.x's DFT energies (eV): else they are not the same run
_MATCH_EV = 0.01


class GwError(PwguiError):
    """A GW calculation that cannot be set up or read."""


# ====================================================================== setup
def valence_count(calc: PwCalculation) -> float:
    by_kind = calc.pseudos
    valence = sum(by_kind[k].z_valence for k in calc.structure.kinds if k in by_kind)
    return valence - float(calc.get("system", "tot_charge", 0.0) or 0.0)


def is_polarized(scf: PwCalculation) -> bool:
    return int(scf.get("system", "nspin", 1) or 1) == 2


def is_spinor(scf: PwCalculation) -> bool:
    """Noncollinear, with or without spin–orbit coupling: a band holds one electron."""
    return bool(scf.get("system", "noncolin", False))


def _starting_moments(scf: PwCalculation) -> dict[str, float]:
    start = scf.per_kind.get("starting_magnetization", {})
    return {k: float(v) for k, v in start.items() if v and k in scf.structure.kinds}


def fixed_magnetization(scf: PwCalculation) -> float | None:
    """``tot_magnetization``, if the input sets it."""
    value = scf.get("system", "tot_magnetization", None)
    return None if value is None or float(value) <= -9999 else float(value)


def with_magnetization(scf: PwCalculation, total: float) -> PwCalculation:
    """``scf`` with the magnetization of its finished run, which tells how many bands each spin
    fills. For counting only: Yambo's runs never get it as an input."""
    electrons, whole = round(valence_count(scf)), round(total)
    if abs(total - whole) > 0.05 or (electrons + whole) % 2:
        raise GwError(
            f"The magnetization is {total:.2f} μB per cell. An insulator with {electrons} "
            f"electrons has an {'odd' if electrons % 2 else 'even'} whole number: this is a metal."
        )
    params = {name: dict(values) for name, values in scf.params().items()}
    params["system"]["tot_magnetization"] = whole
    return replace(scf, parameters=params)


def filled(scf: PwCalculation) -> tuple[int, ...]:
    """Filled bands, of each spin in a spin-polarized calculation. Without a magnetization
    (:func:`with_magnetization`) it is guessed from the starting moments."""
    if not is_polarized(scf):
        return (occupied_bands(scf),)
    electrons = round(valence_count(scf))
    total = fixed_magnetization(scf)
    if total is None:
        by_kind, start = scf.pseudos, _starting_moments(scf)
        total = sum(
            start.get(k, 0.0) * by_kind[k].z_valence for k in scf.structure.kinds if k in by_kind
        )
    # the closest value that fills whole bands
    up = min(max(round((electrons + total) / 2), 0), electrons)
    return up, electrons - up


def mesh_for(scf: PwCalculation, post: PostOptions) -> tuple[int, int, int]:
    s = scf.structure
    return mesh_from_spacing(s.cell, post.gw_kspacing, s.pbc)


def nbnd_for(scf: PwCalculation, post: PostOptions) -> int:
    """Bands in the screening and the self-energy: given, or the states of free electrons in the
    cell up to :data:`DEFAULT_BAND_ENERGY_EV` (it grows with the volume, vacuum included)."""
    if post.gw_nbnd is not None:
        return post.gw_nbnd
    volume = abs(float(np.linalg.det(scf.structure.cell)))
    free: float = volume * (DEFAULT_BAND_ENERGY_EV / _HBAR2_2M) ** 1.5 / (6 * math.pi**2)
    occupied = max(filled(scf))
    if is_spinor(scf):
        free *= 2
    return max(math.ceil(free), 2 * occupied, occupied + 8)


def band_range(scf: PwCalculation, post: PostOptions) -> tuple[int, int]:
    """First and last corrected band (1-based), for both spins."""
    first, last = window(scf, post.gw_valence, post.gw_conduction)
    return first, min(last, nbnd_for(scf, post))


def window(scf: PwCalculation, valence: int, conduction: int) -> tuple[int, int]:
    """Bands (1-based) that hold ``valence`` filled and ``conduction`` empty ones of each spin; with
    spin–orbit coupling twice as many, since each holds one electron."""
    if is_spinor(scf):
        valence, conduction = 2 * valence, 2 * conduction
    occupied = filled(scf)
    return max(1, min(occupied) - valence + 1), max(occupied) + conduction


def slab_axis(structure: Structure) -> int | None:
    """The Cartesian axis (0, 1, 2) along the normal of a slab whose vacuum direction is
    perpendicular to the other two cell vectors; None otherwise."""
    vacuum = [i for i, p in enumerate(structure.pbc) if not p]
    if len(vacuum) != 1:
        return None
    cell = np.asarray(structure.cell, float)
    across = cell[vacuum[0]]
    axis = int(np.argmax(np.abs(across)))
    others = np.delete(cell, vacuum[0], axis=0)
    tilt = np.delete(across, axis)
    if np.max(np.abs(tilt)) > 1e-4 or np.max(np.abs(others[:, axis])) > 1e-4:
        return None
    return axis


def gw_issues(scf: PwCalculation, post: PostOptions) -> list[Issue]:
    issues: list[Issue] = []

    def error(code: str, message: str, where: str) -> None:
        issues.append(Issue("error", f"gw.{code}", message, where))

    pseudos = scf.pseudos
    bad = sorted(
        {
            f"{kind} ({info.filename}, {info.pseudo_type})"
            for kind in scf.structure.kinds
            if (info := pseudos.get(kind)) is not None and info.is_ultrasoft_or_paw
        }
    )
    if bad:
        error(
            "uspp",
            f"Yambo reads norm-conserving pseudopotentials only: {', '.join(bad)}. Choose "
            "PseudoDojo or SG15 (ONCV) files.",
            "pseudos",
        )
    if is_spinor(scf) and _starting_moments(scf):
        error(
            "spin",
            "GW with noncollinear magnetism is not supported: use a collinear spin-polarized "
            "calculation, or remove the starting magnetization if the crystal is not magnetic.",
            "system.noncolin",
        )
    names = [str(scf.get("system", "input_dft", "") or "")]
    if not names[0]:
        names = [info.functional or "" for info in pseudos.values()]
    kind = next((k for n in names if (k := functional_kind(n)) != "semilocal"), None)
    if kind is not None:
        error(
            "functional",
            f"GW starts from an LDA or GGA calculation here, not from a {kind} functional: "
            "Yambo would subtract another exchange-correlation potential.",
            "system.input_dft",
        )
    if scf.hubbard is not None and any(scf.hubbard.u.values()):
        error(
            "hubbard",
            "GW on DFT+U is not supported: Yambo would not subtract the U term. Turn Hubbard U "
            "off.",
            "hubbard",
        )
    electrons = valence_count(scf)
    fixed = fixed_magnetization(scf) if is_polarized(scf) else None
    if pseudos and is_polarized(scf):
        if abs(electrons - round(electrons)) > 1e-6:
            error(
                "metal",
                f"{electrons:g} electrons cannot fill whole bands: this is a metal. GW is set up "
                "for insulators and semiconductors.",
                "structure",
            )
        elif fixed is not None and (
            abs(fixed - round(fixed)) > 1e-6 or (round(electrons) + round(fixed)) % 2
        ):
            error(
                "magnetization",
                f"{electrons:g} electrons with a total magnetization of {fixed:g} μB cannot fill "
                "whole bands of each spin.",
                "system.tot_magnetization",
            )
    elif pseudos and abs(electrons / 2 - round(electrons / 2)) > 1e-6:
        error(
            "metal",
            f"{electrons:g} electrons cannot fill bands in pairs: this is a metal without spin "
            "polarization. GW is set up for insulators and semiconductors.",
            "structure",
        )
    if sum(scf.structure.pbc) < 2:
        error(
            "periodic",
            "GW is set up for crystals and slabs: molecules and wires need another truncation "
            "of the Coulomb interaction.",
            "structure",
        )
    elif not all(scf.structure.pbc) and slab_axis(scf.structure) is None:
        error(
            "slab_axis",
            "The slab's vacuum direction must be along x, y or z and perpendicular to the "
            "surface: Yambo truncates the Coulomb interaction along a Cartesian axis.",
            "structure",
        )
    if post.gw_kspacing <= 0:
        error("kspacing", "The k-spacing must be positive.", "gw.kspacing")
    if post.gw_valence < 1 or post.gw_conduction < 1:
        error("range", "Correct at least one valence and one conduction band.", "gw.range")
    occupied = max(filled(scf))
    if nbnd_for(scf, post) < max(occupied + 1, window(scf, 1, post.gw_conduction)[1]):
        error(
            "bands",
            f"{nbnd_for(scf, post)} bands do not reach the conduction bands to correct "
            f"({occupied} are occupied): GW sums over many empty bands.",
            "gw.nbnd",
        )
    ecutrho = _ecutrho(scf)
    if not 0 < post.gw_block_ry <= ecutrho:
        error(
            "block",
            f"The size of the dielectric matrix must be between 0 and ecutrho ({ecutrho:g} Ry).",
            "gw.block",
        )
    if post.gw_exchange_ry is not None and not 0 < post.gw_exchange_ry <= ecutrho:
        error(
            "exchange",
            f"The exchange cutoff must be between 0 and ecutrho ({ecutrho:g} Ry).",
            "gw.exchange",
        )
    return issues


def _ecutrho(scf: PwCalculation) -> float:
    ecutwfc = float(scf.get("system", "ecutwfc", 0.0) or 0.0)
    return float(scf.get("system", "ecutrho", 4 * ecutwfc) or 4 * ecutwfc)


def nscf_for(scf: PwCalculation, post: PostOptions) -> PwCalculation:
    """The nscf run p2y reads: symmetry-reduced mesh, symmorphic operations, empty bands."""
    return build_gw_nscf(scf, KMesh(mesh_for(scf, post)), nbnd_for(scf, post))


@dataclass(frozen=True)
class CheckPoint:
    """A cheaper run of the convergence check: fewer bands or a smaller dielectric matrix."""

    name: str
    bands: int
    block_ry: float
    parameter: str  # "bands" or "block"


def check_points(scf: PwCalculation, post: PostOptions) -> list[CheckPoint]:
    bands, block = nbnd_for(scf, post), post.gw_block_ry
    least = max(filled(scf)) + 1
    points = [
        CheckPoint(f"gwb{round(100 * f)}", max(least, round(f * bands)), block, "bands")
        for f in CHECK_FRACTIONS
    ]
    points += [
        CheckPoint(f"gwg{round(100 * f)}", bands, round(f * block, 3), "block")
        for f in CHECK_FRACTIONS
    ]
    return points


def exchange_ry(scf: PwCalculation, post: PostOptions) -> float:
    return post.gw_exchange_ry if post.gw_exchange_ry is not None else _ecutrho(scf) / 2


def field_direction(structure: Structure) -> list[float]:
    """q → 0 averaged over the periodic directions: every one for a crystal."""
    axis = slab_axis(structure)
    return [0.0 if i == axis else 1.0 for i in range(3)]


def screening_lines(bands: int, block_ry: float, field: str) -> list[str]:
    """The variables of the plasmon-pole screening. A BSE run must repeat them exactly to use the
    GW run's databases."""
    return [
        "% BndsRnXp",
        f"  1 | {bands} |",
        "%",
        f"NGsBlkXp= {block_ry:g}  Ry",
        "% LongDrXp",
        f"  {field} |",
        "%",
        "PPAPntXp= 27.21138  eV",
    ]


def edge_bands(occupied: Sequence[int]) -> tuple[int, int]:
    """First and last band with the highest filled and the lowest empty one of each spin."""
    return max(1, min(occupied)), max(occupied) + 1


def gw_text(
    scf: PwCalculation,
    post: PostOptions,
    bands: int | None = None,
    block_ry: float | None = None,
    edges_only: bool = False,
) -> str:
    """Yambo's input. ``edges_only``: only the highest occupied and the lowest empty band (the
    convergence check)."""
    bands = nbnd_for(scf, post) if bands is None else bands
    block = post.gw_block_ry if block_ry is None else block_ry
    first, last = edge_bands(filled(scf)) if edges_only else band_range(scf, post)
    ecutrho = _ecutrho(scf)
    exchange = exchange_ry(scf, post)
    axis = slab_axis(scf.structure)
    field = " | ".join(f"{x:.6f}" for x in field_direction(scf.structure))
    lines = [
        "rim_cut                          # Coulomb interaction: random integration, cutoff",
        "HF_and_locXC                     # exchange and V_xc",
        "gw0                              # G0W0",
        "ppa                              # plasmon-pole model of the screening",
        "el_el_corr                       # electron-electron correlation",
        "dyson                            # quasiparticle equation",
        "em1d                             # dynamical inverse dielectric matrix",
        "ExtendOut                        # every column in o-qp.qp",
        f"RandQpts= {post.gw_rim_points}",
        "RandGvec= 100              RL",
    ]
    if axis is not None:
        lines.append(f'CUTGeo= "slab {"xyz"[axis]}"')
    lines += [
        f"EXXRLvcs= {exchange:g}  Ry",
        f"VXCRLvcs= {ecutrho:g}  Ry",
        'Chimod= "HARTREE"',
        *screening_lines(bands, block, field),
        "% GbndRnge",
        f"  1 | {bands} |",
        "%",
        f'GTermKind= "{"BG" if post.gw_terminator else "none"}"',
        'DysSolver= "n"',
        "%QPkrange",
        f"  1|{math.prod(mesh_for(scf, post))}|{first}|{last}|",
        "%",
    ]
    return "\n".join(lines) + "\n"


# ====================================================================== results
@dataclass(frozen=True)
class QpTable:
    """``o-qp.qp``: one row per state. ``dft_ev`` is relative to the DFT valence band maximum."""

    k: NDArray[np.int_]  # 1-based, pw.x's order
    band: NDArray[np.int_]  # 1-based
    dft_ev: NDArray[np.float64]
    correction_ev: NDArray[np.float64]
    z: NDArray[np.float64]  # renormalization factor (NaN if not written)
    #: G-vectors of the dielectric matrix: it grows by whole shells, so two cutoffs can give the
    #: same matrix (0: not written)
    block_size: int = 0
    spin: NDArray[np.int_] | None = None  # 0 up, 1 down; None without spin polarization


def read_mesh(xml: str | Path) -> tuple[int, int, int]:
    """The automatic mesh of a pw.x run, from its XML."""
    try:
        node = ET.parse(xml).getroot().find("input/k_points_IBZ/monkhorst_pack")
    except (OSError, ET.ParseError) as exc:
        raise GwError(f"{xml}: cannot read the pw.x XML ({exc}).") from None
    if node is None:
        raise GwError(f"{xml}: no automatic k-point mesh.")
    n = [int(node.get(f"nk{i}", "1")) for i in (1, 2, 3)]
    return n[0], n[1], n[2]


def newest(stepdir: Path, pattern: str) -> Path | None:
    """A resumed run writes ``…_01``, ``…_02`` next to the earlier files."""
    found = sorted(stepdir.glob(pattern), key=lambda p: (p.stat().st_mtime, p.name))
    return found[-1] if found else None


def read_qp(stepdir: str | Path) -> QpTable:
    """The quasiparticle table of a GW step; columns are found by their names."""
    path = newest(Path(stepdir), f"o-{JOB}.qp*")
    if path is None:
        raise GwError(f"{stepdir}: no o-{JOB}.qp file. Did yambo finish?")
    names: list[str] = []
    rows: list[list[float]] = []
    block_size = 0
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("#"):
            if (used := re.search(r"X G`s\s*:\s*(\d+)\s*\[used\]", line)) is not None:
                block_size = int(used[1])
            if "K-point" in line and "Band" in line and not names:
                names = [c.strip() for c in re.split(r"\s{2,}", line.lstrip("# ").strip())]
        elif line.strip():
            try:
                rows.append([float(x) for x in line.split()])
            except ValueError:
                raise GwError(f"{path}: unreadable line {line.strip()!r}.") from None
    if not names or not rows or any(len(r) != len(names) for r in rows):
        raise GwError(f"{path}: no quasiparticle table.")
    data = np.array(rows, float)

    def column(name: str) -> NDArray[np.float64] | None:
        return data[:, names.index(name)] if name in names else None

    k, band = column("K-point"), column("Band")
    dft, correction, z = column("Eo [eV]"), column("E-Eo [eV]"), column("Re(Z)")
    if k is None or band is None or dft is None or correction is None:
        raise GwError(f"{path}: columns {', '.join(names)} lack Eo and E-Eo.")
    if not np.all(np.isfinite(correction)):
        raise GwError(f"{path}: the quasiparticle equation has no solution for some states.")
    if z is None:
        z = np.full(len(k), np.nan)
    polarization = column("Spin_Pol")
    spin = None if polarization is None else np.where(polarization > 0, 0, 1)
    return QpTable(k.astype(int), band.astype(int), dft, correction, z, block_size, spin)


@dataclass(frozen=True, eq=False)
class QpEnergies:
    """Energies on the irreducible points of the mesh, relative to the DFT valence band maximum.
    Arrays are (k, band); ``bands`` are 1-based indices, ``kpoints`` crystal coordinates."""

    kpoints: NDArray[np.float64]
    bands: NDArray[np.int_]
    dft_ev: NDArray[np.float64]
    correction_ev: NDArray[np.float64]
    z: NDArray[np.float64]
    occupied: int
    mesh: tuple[int, int, int]
    #: the spin-down energies of a spin-polarized run (this object then has the spin-up ones), on
    #: the same zero of energy
    down: QpEnergies | None = None

    @property
    def qp_ev(self) -> NDArray[np.float64]:
        return np.asarray(self.dft_ev + self.correction_ev, dtype=float)

    def channels(self) -> tuple[QpEnergies, ...]:
        return (self,) if self.down is None else (self, self.down)

    def dft_gap(self) -> Gap:
        return spin_gap([(c.dft_ev, c.bands, c.occupied) for c in self.channels()])

    def qp_gap(self) -> Gap:
        return spin_gap([(c.qp_ev, c.bands, c.occupied) for c in self.channels()])


def arrange(
    table: QpTable,
    kpoints: NDArray[np.float64],
    energies_ev: NDArray[np.float64],
    occupied: int,
    mesh: tuple[int, int, int],
    zero: tuple[float, float] | None = None,
) -> QpEnergies:
    """The table on the nscf run's k-points: ``energies_ev`` (k, every band) are pw.x's, which
    must be the ones Yambo started from. ``zero``: the valence band maximum among pw.x's energies
    and in the table, by default this spin's."""
    bands = np.unique(table.band)
    shape = (len(kpoints), len(bands))
    if len(table.k) != shape[0] * shape[1] or int(np.max(table.k)) != shape[0]:
        raise GwError(
            f"The quasiparticle table has {len(table.k)} states, not {shape[1]} bands at "
            f"{shape[0]} k-points: it belongs to another nscf run."
        )
    order = np.lexsort((table.band, table.k))
    dft, correction, z = (
        np.asarray(a[order], float).reshape(shape)
        for a in (table.dft_ev, table.correction_ev, table.z)
    )
    if zero is None:
        top = dft[:, bands <= occupied]
        zero = float(np.max(energies_ev[:, occupied - 1])), float(np.max(top)) if top.size else 0.0
    dft = dft - zero[1]
    reference = energies_ev[:, bands - 1] - zero[0]
    if np.max(np.abs(reference - dft)) > _MATCH_EV:
        raise GwError(
            "Yambo's DFT energies are not those of the nscf run: its SAVE directory belongs to "
            "another calculation, or the DFT bands have no gap on this mesh."
        )
    return QpEnergies(kpoints, bands, dft, correction, z, occupied, mesh)


def filled_bands(bands: BandStructure) -> tuple[int, ...]:
    """Filled bands of each spin in the nscf run. Raises GwError for a metal."""
    if bands.nspin == 1:
        return (round(bands.nelec / (1 if bands.noncollinear else 2)),)
    if bands.fermi_ev is None:
        raise GwError("The nscf run has no Fermi energy.")
    below = np.sum(bands.energies_ev < bands.fermi_ev, axis=2)  # (spin, k)
    counts = tuple(int(n) for n in below[:, 0])
    if np.any(below != below[:, :1]) or sum(counts) != round(bands.nelec):
        raise GwError(
            "The bands of the two spins have no common gap on this mesh: this is a metal in DFT, "
            "and G₀W₀ here starts from an insulator."
        )
    return counts


def arrange_spins(
    table: QpTable, kpoints: NDArray[np.float64], bands: BandStructure, mesh: tuple[int, int, int]
) -> QpEnergies:
    """:func:`arrange` for the nscf run ``bands``, each spin by itself, relative to the valence
    band maximum of both."""
    occupied = filled_bands(bands)
    if (table.spin is None) != (len(occupied) == 1):
        raise GwError("The quasiparticle table and the nscf run differ in their spin treatment.")
    if table.spin is None:
        return arrange(table, kpoints, bands.energies_ev[0], occupied[0], mesh)
    tops, in_table = [], []
    for s, n in enumerate(occupied):
        if n:
            tops.append(float(np.max(bands.energies_ev[s][:, n - 1])))
            in_table.append(float(np.max(table.dft_ev[(table.spin == s) & (table.band <= n)])))
    zero = max(tops), max(in_table)
    parts = []
    for s, n in enumerate(occupied):
        rows = table.spin == s
        part = QpTable(
            table.k[rows],
            table.band[rows],
            table.dft_ev[rows],
            table.correction_ev[rows],
            table.z[rows],
            table.block_size,
        )
        parts.append(arrange(part, kpoints, bands.energies_ev[s], n, mesh, zero))
    return replace(parts[0], down=parts[1])


@dataclass(frozen=True)
class Gap:
    """Band edges over a set of k-points; ``gap_ev`` ≤ 0: the bands overlap."""

    vbm_ev: float
    cbm_ev: float
    vbm_k: int
    cbm_k: int
    direct_ev: float  # smallest vertical gap
    direct_k: int
    #: spin of each edge and of the direct gap (0 up, 1 down), in spin-polarized runs
    vbm_spin: int = 0
    cbm_spin: int = 0
    direct_spin: int = 0

    @property
    def gap_ev(self) -> float:
        return self.cbm_ev - self.vbm_ev


def gap(energies_ev: NDArray[np.float64], bands: NDArray[np.int_], occupied: int) -> Gap:
    """Edges of ``energies_ev`` (k, band), with ``occupied`` filled bands."""
    return spin_gap([(energies_ev, bands, occupied)])


def spin_gap(channels: Sequence[tuple[NDArray[np.float64], NDArray[np.int_], int]]) -> Gap:
    """Edges over every spin's ``(energies, bands, filled bands)``. The gap can lie between
    different spins; the direct gap keeps the spin, as light does. A spin may have no electrons."""
    nk = len(channels[0][0])
    top = np.full((len(channels), nk), -np.inf)
    bottom = np.full((len(channels), nk), np.inf)
    for s, (energies, bands, occupied) in enumerate(channels):
        if (bands <= occupied).any():
            top[s] = energies[:, bands <= occupied].max(axis=1)
        if (bands > occupied).any():
            bottom[s] = energies[:, bands > occupied].min(axis=1)
    vertical = bottom - top
    if not np.isfinite(vertical).any():
        raise GwError("A gap needs a valence and a conduction band among the corrected ones.")
    (vs, v), (cs, c), (ds, d) = (
        divmod(int(i), nk) for i in (np.argmax(top), np.argmin(bottom), np.argmin(vertical))
    )
    return Gap(float(top[vs, v]), float(bottom[cs, c]), v, c, float(vertical[ds, d]), d, vs, cs, ds)


# ====================================================================== along a path
def symmorphic_rotations(structure: Structure) -> NDArray[np.int_]:
    """The point operations without a fractional translation (crystal axes), which
    ``force_symmorphic`` leaves."""
    import spglib

    from pwgui.core.structure.symmetry import _spglib_cell

    cell, _ = _spglib_cell(structure)
    data = spglib.get_symmetry(cell, symprec=1e-4)
    if data is None:
        return np.eye(3, dtype=int)[None]
    shift = data["translations"] - np.rint(data["translations"])
    keep = np.max(np.abs(shift), axis=1) < 1e-4
    return np.asarray(data["rotations"][keep], dtype=int)


def full_mesh(
    kpoints: NDArray[np.float64], mesh: Sequence[int], rotations: NDArray[np.int_]
) -> NDArray[np.int_]:
    """Index of the irreducible point behind every point of the Γ-centred ``mesh`` (rotations and
    time reversal). Raises GwError when the points do not make up the mesh."""
    n = np.asarray(mesh, int)
    index = np.full(tuple(mesh), -1, dtype=int)
    for i, k in enumerate(kpoints):
        for sign in (1, -1):
            images = sign * (k @ rotations) * n
            grid = np.rint(images).astype(int)
            grid = grid[np.max(np.abs(images - grid), axis=1) < 1e-3] % n
            for point in grid:
                if index[tuple(point)] < 0:
                    index[tuple(point)] = i
    if (index < 0).any():
        raise GwError(
            f"The nscf run's {len(kpoints)} k-points do not make up its "
            f"{'×'.join(str(x) for x in mesh)} mesh."
        )
    return index


def interpolate_corrections(
    qp: QpEnergies, rotations: NDArray[np.int_], points: NDArray[np.float64]
) -> NDArray[np.float64]:
    """The corrections at ``points`` (crystal coordinates), (point, band): periodic cubic splines
    through the mesh, exact at its points."""
    from scipy.ndimage import map_coordinates

    index = full_mesh(qp.kpoints, qp.mesh, rotations)
    n = np.asarray(qp.mesh)
    axes = [a for a in range(3) if n[a] > 1]
    grid = np.squeeze(index, axis=tuple(a for a in range(3) if n[a] == 1))
    if not axes:
        return np.repeat(qp.correction_ev[:1], len(points), axis=0)
    where = (np.asarray(points, float)[:, axes] * n[axes]).T
    return np.column_stack(
        [
            map_coordinates(qp.correction_ev[grid, b], where, order=3, mode="grid-wrap")
            for b in range(len(qp.bands))
        ]
    )


# ====================================================================== why a run failed
def error_message(stepdir: str | Path) -> str | None:
    """The last ``[ERROR]`` of p2y's or yambo's newest log (parallel runs: in ``LOG/``)."""
    logs = [
        p
        for pattern in ("l_*", "l-*", "LOG/l*_CPU_1", "LOG/l*_CPU_1_[0-9]*")
        for p in Path(stepdir).glob(pattern)
        if p.is_file()
    ]
    if not logs:
        return None
    log = max(logs, key=lambda p: (p.stat().st_mtime, p.name))
    errors = re.findall(r"\[ERROR\]\s*(.+)", log.read_text(errors="replace"))
    return errors[-1].strip() if errors else None


__all__ = [
    "CHECK_FRACTIONS",
    "JOB",
    "CheckPoint",
    "Gap",
    "GwError",
    "QpEnergies",
    "QpTable",
    "arrange",
    "arrange_spins",
    "band_range",
    "check_points",
    "edge_bands",
    "error_message",
    "filled",
    "filled_bands",
    "fixed_magnetization",
    "full_mesh",
    "gap",
    "gw_issues",
    "gw_text",
    "interpolate_corrections",
    "is_polarized",
    "is_spinor",
    "mesh_for",
    "nbnd_for",
    "nscf_for",
    "read_mesh",
    "read_qp",
    "slab_axis",
    "spin_gap",
    "symmorphic_rotations",
    "window",
    "with_magnetization",
]
