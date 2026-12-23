# SPDX-License-Identifier: GPL-3.0-or-later
"""Carrier mobilities limited by phonons, with EPW (M6 WP9): electron-phonon coupling on coarse
meshes, interpolated with Wannier functions, then the Boltzmann equation on fine ones.

Steps of the ``mobility`` property: the phonon steps, a pw.x run on the full coarse k-mesh with its
projectability, ``epw`` (Wannier functions and coupling) and one EPW run per carrier.

Facts of EPW 5.9 (QE 7.5), checked with real runs:

- Every MPI process must be its own pool (core.codes.registry ``pool_per_rank``).
- It prints no ``JOB DONE``; success is ``Total program execution``.
- It reads ph.x's files under other names from one directory (:func:`coupling_links`).
- A carrier's run writes scratch into its outdir, so each has its own, with links to the
  coupling (:func:`mobility_links`).
- With a magnetic field (``bfieldz``) the last tables are the solution in the field; the drift
  mobility without it and the Hall factor are in the summary at the end.
- Slabs need the vacuum along z and ph.x's 2D Coulomb cutoff; ``ncarrier`` is then per cm².
- With one k-point along z, Wannier90 cannot tell a function at z = c/2 from one at −c/2 (the phase
  is −1) and spreads the functions over the cell: :func:`layer_root` puts the layer at z = 0.
- The energy window is centred on ``fermi_energy``, which has to lie at the band edge of the fine
  mesh: the coarse mesh can miss it by tenths of an eV. It comes from the Wannier Hamiltonian.
"""

from __future__ import annotations

import dataclasses
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from pwgui.core.qe import wannier
from pwgui.core.qe.fortran import format_value
from pwgui.core.qe.gw import slab_axis
from pwgui.core.qe.kpoints import KList, mesh_from_spacing
from pwgui.core.qe.options import PostOptions, build_wannier_nscf, occupied_bands
from pwgui.core.qe.phonon import cutoff_2d, is_metal, magnetic_spinors, q_mesh
from pwgui.core.qe.pw_input import DEFAULT_OUTDIR, DEFAULT_PREFIX, PwCalculation
from pwgui.core.qe.validate import Issue
from pwgui.core.structure.model import Structure
from pwgui.errors import PwguiError

Carrier = Literal["electrons", "holes"]
#: a layer's long-range dipole field without quadrupoles (Ponce et al., PRB 107, 155424)
SYSTEM_2D = "dipole_sp"
#: weak enough for a linear response (T); EPW divides it out
HALL_FIELD_T = 1e-10
HALL_AXES = ("x", "y", "z")
CARRIERS: tuple[Carrier, ...] = ("electrons", "holes")
#: ph.x's ``fildvscf``: the change of the potential, which EPW needs
DVSCF = "dvscf"
#: where the coupling step finds ph.x's files
SAVE_DIR = "save"
#: the coupling step's files besides ``<prefix>.ukk`` (EPW opens dmedata.fmt with either ``vme``)
COUPLING_FILES = tuple(f"{n}.fmt" for n in ("crystal", "epwdata", "vmedata", "dmedata", "wigner"))
#: fine meshes coarser than this (Å⁻¹ incl. 2π) say little about a mobility: with 0.1 a single point
#: per valley of silicon carries the current (5 to 10 times too small)
COARSE_FINE_MESH = 0.05
#: the window must hold the occupied tail of the band: this many k_B T
MIN_WINDOW_KT = 8.0
MAX_TEMPERATURES = 50
MAX_ITERATIONS = 100
#: fine q-points between two progress lines (20 costs no more time than 500)
RESTART_STEP = 20
MAX_WANNIER_ITERATIONS = 5000
#: states this close to a band edge are compared for symmetry
EDGE_RANGE_EV = 0.1
KB_EV = 8.617333262e-5
#: ħ²/m_e in eV Å²
HBAR2_ME = 7.619964
#: e²/(4π ε₀) in eV Å
COULOMB_EV_ANG = 14.399645
_FIELD_TOLERANCE = 1e-10
_DK = 1e-3  # Å⁻¹: step of the velocities
_BATCH = 4096
_NO_SYMMETRY = ("nosym", "noinv")


class EpwError(PwguiError):
    """An EPW run that cannot be set up or read."""


# ====================================================================== setup
def coarse_mesh(structure: Structure, post: PostOptions) -> tuple[int, int, int]:
    """The k-mesh of the Wannier functions: a multiple of the q-mesh, as EPW requires."""
    q = q_mesh(structure, post)
    k = mesh_from_spacing(structure.cell, post.wannier_kspacing, structure.pbc)
    n1, n2, n3 = (b * math.ceil(a / b) for a, b in zip(k, q, strict=True))
    return n1, n2, n3


def fine_mesh(structure: Structure, post: PostOptions) -> tuple[int, int, int]:
    """The interpolated k- and q-mesh (the same: the Boltzmann equation couples k and k+q)."""
    return mesh_from_spacing(structure.cell, post.mobility_fine_kspacing, structure.pbc)


def is_slab(structure: Structure) -> bool:
    return sum(map(bool, structure.pbc)) == 2


def layer_root(calc: PwCalculation) -> PwCalculation:
    """``calc`` with a slab's layer moved rigidly to z = 0, where its Wannier functions can be
    localized; unchanged for a crystal and for a layer already there."""
    s = calc.structure
    if not is_slab(s) or slab_axis(s) != 2:
        return calc
    height = float(np.linalg.norm(s.cell[2]))
    z = np.sort(np.asarray(s.positions)[:, 2] % height)
    gaps = np.diff(np.append(z, z[0] + height))
    widest = int(np.argmax(gaps))
    middle = z[widest] + gaps[widest] / 2 + height / 2  # opposite the middle of the vacuum
    shift = middle - height * round(middle / height)
    if abs(shift) < 1e-6:
        return calc
    positions = np.array(s.positions)
    positions[:, 2] -= shift
    positions[:, 2] -= height * np.round(positions[:, 2] / height)
    return dataclasses.replace(calc, structure=s.with_positions(positions))


def density(structure: Structure, post: PostOptions) -> float:
    """The carrier density: per cm³, or per cm² for a slab."""
    slab = is_slab(structure)
    return post.mobility_sheet_cm2 if slab else post.mobility_concentration_cm3


def carriers(post: PostOptions) -> tuple[Carrier, ...]:
    return tuple(c for c in CARRIERS if post.mobility_carriers in (c, "both"))


def epw_setup(
    scf: PwCalculation, post: PostOptions
) -> tuple[wannier.WannierSetup | None, list[Issue]]:
    """The Wannier functions of the coupling: valence and conduction bands, so never the
    occupied bands alone."""
    if wannier.resolved_mode(scf, post) != "projections":
        post = dataclasses.replace(post, wannier_mode="erfc")
    setup, issues = wannier.wannier_setup(scf, post, coupling=True)
    if setup is None:
        return None, issues
    occupied = occupied_bands(scf)
    # a metal's highest occupied band is a conduction band
    if setup.num_wann < occupied + (not is_metal(scf)):
        issues.append(
            Issue(
                "error",
                "mobility.num_wann",
                f"{setup.num_wann} Wannier functions leave no conduction band ({occupied} bands "
                "are occupied): set a larger number of Wannier functions.",
                "wannier.num_wann",
            )
        )
        return None, issues
    return dataclasses.replace(setup, mesh=coarse_mesh(scf.structure, post)), issues


def coupling_unsupported(scf: PwCalculation, prefix: str) -> Issue | None:
    """What excludes every property of the electron-phonon coupling; ``prefix`` starts the issues'
    codes."""
    system = scf.params().get("system", {})
    if system.get("nspin") == 2 or magnetic_spinors(scf):
        return Issue(
            "error",
            f"{prefix}.spin",
            "EPW does not support magnetic calculations: set Spin treatment to none or spin–orbit "
            "and remove the magnetic moments.",
            "system.nspin",
        )
    if not all(scf.structure.pbc) and slab_axis(scf.structure) != 2:
        return Issue(
            "error",
            f"{prefix}.periodic",
            "The electron-phonon coupling is computed for crystals, and for slabs whose vacuum is "
            "along z and perpendicular to the layer.",
            "structure",
        )
    if any(system.get(key) is True for key in (*_NO_SYMMETRY, "nosym_evc")):
        return Issue(
            "error",
            f"{prefix}.nosym",
            "EPW crashes when pw.x ran without symmetry: remove nosym, nosym_evc and noinv.",
            "system.nosym",
        )
    if scf.hubbard is not None and scf.hubbard.u:
        return Issue(
            "error",
            f"{prefix}.hubbard",
            "The electron-phonon coupling with Hubbard U is not supported by PWGui.",
            "hubbard",
        )
    return None


def grid_issues(scf: PwCalculation, prefix: str) -> list[Issue]:
    """EPW 6.0 (QE 7.5, ``dvscf_read``) takes the potential's change to the smooth grid before it
    adds the augmentation charges' part, which needs the dense one, and reads beyond its end. With
    two grids the coupling is wrong, often NaN, and depends on the number of processes."""
    system = scf.params().get("system", {})
    ecutwfc = float(system.get("ecutwfc") or 0)
    ecutrho = float(system.get("ecutrho") or 4 * ecutwfc)
    augmented = sorted(k for k, i in scf.pseudos.items() if i.is_ultrasoft_or_paw)
    if not augmented or ecutrho <= 4.0000001 * ecutwfc:
        return []
    return [
        Issue(
            "error",
            f"{prefix}.double_grid",
            f"EPW computes a wrong coupling with ultrasoft or PAW files ({', '.join(augmented)}) "
            f"when ecutrho is above 4 × ecutwfc: raise ecutwfc to {ecutrho / 4:g} Ry (and keep "
            f"ecutrho at {ecutrho:g} Ry), or choose norm-conserving files.",
            "system.ecutwfc",
        )
    ]


def unsupported(scf: PwCalculation) -> Issue | None:
    """What excludes a mobility whatever its settings (beyond the phonons' own limits)."""
    if (blocked := coupling_unsupported(scf, "mobility")) is not None:
        return blocked
    if is_slab(scf.structure) and not cutoff_2d(scf):
        return Issue(
            "error",
            "mobility.cutoff_2d",
            "The mobility of a slab needs the 2D Coulomb cutoff: set assume_isolated = '2D' "
            "(Expert).",
            "system.assume_isolated",
        )
    if is_slab(scf.structure) and scf.get("control", "tefield", False):
        return Issue(
            "error",
            "mobility.dipole",
            "The dipole correction cannot be combined with the 2D Coulomb cutoff of a slab's "
            "mobility: turn it off.",
            "control.tefield",
        )
    if is_metal(scf):
        return Issue(
            "error",
            "mobility.metal",
            "A mobility needs a band gap: use fixed occupations (an insulator or semiconductor).",
            "system.occupations",
        )
    return None


def mobility_issues(scf: PwCalculation, post: PostOptions) -> list[Issue]:
    """What stops the EPW steps, and settings to reconsider (the phonon steps check theirs)."""
    blocked = unsupported(scf)
    if blocked is not None:
        return [blocked]
    _, issues = epw_setup(scf, post)
    issues += grid_issues(scf, "mobility")

    def add(level: str, code: str, message: str, where: str) -> None:
        issues.append(Issue(level, f"mobility.{code}", message, where))  # type: ignore[arg-type]

    temperatures = post.mobility_temperatures
    if not temperatures or min(temperatures) <= 0:
        add("error", "temperatures", "Give at least one temperature above 0 K.", "mobility.t")
    elif len(temperatures) > MAX_TEMPERATURES:
        add("error", "temperatures", f"EPW takes at most {MAX_TEMPERATURES} temperatures.",
            "mobility.t")  # fmt: skip
    if not carriers(post):
        add("error", "carriers", "Use electrons, holes or both.", "mobility.carriers")
    slab = is_slab(scf.structure)
    n = density(scf.structure, post)
    field = "mobility.sheet" if slab else "mobility.concentration"
    if not 1e5 < n < math.inf:
        add("error", "concentration",
            f"EPW needs more than 1e5 carriers per {'cm²' if slab else 'cm³'}.", field)  # fmt: skip
    if post.mobility_hall not in ("", *HALL_AXES):
        add("error", "hall", "The magnetic field is along x, y or z.", "mobility.hall")
    elif slab and post.mobility_hall not in ("", "z"):
        add("error", "hall", "The magnetic field of a slab's Hall effect is along z.",
            "mobility.hall")  # fmt: skip
    impurities, charge = post.mobility_impurities_cm3, abs(post.mobility_impurity_charge)
    if not 0 <= impurities < math.inf:
        add("error", "impurities", "The impurity density cannot be negative.",
            "mobility.impurities")  # fmt: skip
    elif impurities and slab:
        add("error", "impurities_2d", "EPW treats ionized impurities in bulk crystals only.",
            "mobility.impurities")  # fmt: skip
    elif impurities and not charge:
        add("error", "impurity_charge", "Ionized impurities need a charge.",
            "mobility.impurity_charge")  # fmt: skip
    elif impurities and impurities * charge < 0.99 * n:
        add(
            "warning",
            "neutrality",
            f"{impurities:.3g} impurities per cm³ cannot supply {n:.3g} carriers: with every "
            "carrier from an ionized dopant both densities are the same.",
            "mobility.impurities",
        )
    if post.mobility_window_ev <= 0:
        add("error", "window", "The energy window must be positive.", "mobility.window")
    elif temperatures and post.mobility_window_ev < MIN_WINDOW_KT * KB_EV * max(temperatures):
        need = MIN_WINDOW_KT * KB_EV * max(temperatures)
        add(
            "warning",
            "window",
            f"The energy window cuts off carriers at {max(temperatures):g} K: use at least "
            f"{need:.2f} eV.",
            "mobility.window",
        )
    if post.mobility_fine_kspacing <= 0:
        add("error", "fine_mesh", "The fine mesh spacing must be positive.", "mobility.fine")
    elif post.mobility_fine_kspacing > COARSE_FINE_MESH:
        points = "×".join(str(i) for i in fine_mesh(scf.structure, post))
        add(
            "warning",
            "fine_mesh",
            f"The fine mesh ({points}) is too coarse for a mobility: few of its points lie where "
            f"the carriers are. Use a spacing of {COARSE_FINE_MESH:g} Å⁻¹ or less and compare two.",
            "mobility.fine",
        )
    return issues


def nscf_for(scf: PwCalculation, setup: wannier.WannierSetup) -> PwCalculation:
    """The pw.x run on the full coarse mesh, in the order EPW expects (first index slowest). Unlike
    Wannier90's it keeps the symmetry: pw.x leaves a complete mesh as it is, and EPW sizes its
    arrays by the operations this run records, then finds the crystal's own (``nosym`` makes it
    crash: "double free or corruption")."""
    points = setup.kpoints
    klist = KList(points, np.full(len(points), 1.0 / len(points)), "crystal")
    nscf = build_wannier_nscf(scf, klist, setup.num_bands, False)
    params = {namelist: dict(values) for namelist, values in nscf.params().items()}
    for key in _NO_SYMMETRY:
        params["system"].pop(key, None)
    return dataclasses.replace(nscf, parameters=params)


# ====================================================================== inputs
def namelist_text(title: str, values: Sequence[tuple[str, str]]) -> str:
    lines = [title, "&inputepw", *(f"  {k} = {v}" for k, v in values), "/"]
    return "\n".join(lines) + "\n"


def common_values(
    scf: PwCalculation, post: PostOptions, setup: wannier.WannierSetup, outdir: str, save: str
) -> list[tuple[str, str]]:
    q = q_mesh(scf.structure, post)
    f = format_value
    values = [
        ("prefix", f(str(scf.get("control", "prefix", DEFAULT_PREFIX)))),
        ("outdir", f(outdir)),
        ("dvscf_dir", f(save)),
        ("elph", f(True)),
        ("etf_mem", f(1)),
        ("vme", f("wannier")),
        # ph.x computes ε∞ and Z* for every insulator; where the charges vanish by symmetry this
        # changes nothing. A metal screens the long-range part
        ("lpolar", f(not is_metal(scf))),
        ("nbndsub", f(setup.num_wann)),
    ]
    if is_slab(scf.structure) and not is_metal(scf):
        values.append(("system_2d", f(SYSTEM_2D)))
    values += [(f"nk{i + 1}", f(n)) for i, n in enumerate(setup.mesh)]
    values += [(f"nq{i + 1}", f(n)) for i, n in enumerate(q)]
    return values


def coupling_text(
    scf: PwCalculation,
    post: PostOptions,
    setup: wannier.WannierSetup,
    outdir: str,
    fit: wannier.ScdmFit | None,
) -> str:
    """``epw.in`` of the coupling step. Without ``fit`` (not known yet) the erfc weight is the
    options', relative to 0."""
    f = format_value
    values = common_values(scf, post, setup, outdir, f"./{SAVE_DIR}")
    values += [
        ("epwwrite", f(True)),
        ("epwread", f(False)),
        ("wannierize", f(True)),
        ("num_iter", f(MAX_WANNIER_ITERATIONS)),
    ]
    # EPW goes on with functions that have not converged (load_mobility notes it): allow many
    # iterations, and stop once the spread is constant
    keywords = {
        "dis_num_iter": MAX_WANNIER_ITERATIONS,
        "conv_window": 5,
        "conv_tol": wannier.CONVERGED_DELTA / 10,
        **{k.lower(): v for k, v in setup.win.items()},
    }
    lines = (f"{k} = {wannier.win_value(v)}" for k, v in sorted(keywords.items()))
    values += [(f"wdata({i})", f(line)) for i, line in enumerate(lines, 1)]
    if setup.mode == "projections":
        values += [(f"proj({i})", f(p)) for i, p in enumerate(setup.projections, 1)]
    else:
        values += [
            ("auto_projections", f(True)),
            ("scdm_proj", f(True)),
            ("scdm_entanglement", f("erfc")),
            ("scdm_mu", f(fit.mu_ev if fit else setup.mu_offset_ev)),
            ("scdm_sigma", f(fit.sigma_ev if fit else setup.sigma_ev)),
        ]
        if fit is not None:
            values.append(("dis_froz_max", f(fit.froz_ev)))
    # one point: this step only writes the coupling in the Wannier basis
    values += [("fsthick", f(100.0)), ("degaussw", f(0.01)), ("temps", f(1.0))]
    values += [(f"n{m}f{i}", f(1)) for m in "kq" for i in (1, 2, 3)]
    mesh = "x".join(str(n) for n in setup.mesh)
    return namelist_text(f"Electron-phonon coupling, {mesh} k-points", values)


def mobility_text(
    scf: PwCalculation,
    post: PostOptions,
    setup: wannier.WannierSetup,
    carrier: Carrier,
    edge_ev: float,
    outdir: str,
) -> str:
    """``epw.in`` of one carrier's mobility; ``edge_ev`` is its band edge on the fine mesh."""
    f = format_value
    sign = 1 if carrier == "electrons" else -1
    values = common_values(scf, post, setup, outdir, f"./{SAVE_DIR}")
    values += [
        ("epwwrite", f(False)),
        ("epwread", f(True)),
        ("wannierize", f(False)),
        ("scattering", f(True)),
        ("scattering_serta", f(True)),
        ("iterative_bte", f(True)),
        ("mob_maxiter", f(MAX_ITERATIONS)),
        ("restart_step", f(RESTART_STEP)),
        ("broyden_beta", f(0.7)),
        ("int_mob", f(False)),
        ("carrier", f(True)),
        ("ncarrier", f(sign * density(scf.structure, post))),
        ("mp_mesh_k", f(True)),
        ("nstemp", f(len(post.mobility_temperatures))),
        ("temps", ", ".join(f(float(t)) for t in post.mobility_temperatures)),
        ("fsthick", f(float(post.mobility_window_ev))),
        ("degaussw", f(0.0)),  # adaptive broadening
        ("efermi_read", f(True)),
        ("fermi_energy", f(round(edge_ev, 6))),
    ]
    if post.mobility_hall:
        values.append((f"bfield{post.mobility_hall}", f(HALL_FIELD_T)))
    if post.mobility_impurities_cm3:
        values += [
            ("ii_g", f(True)),
            ("ii_scattering", f(True)),
            ("ii_n", f(float(post.mobility_impurities_cm3))),
            ("ii_charge", f(abs(float(post.mobility_impurity_charge)))),
        ]
    mesh = fine_mesh(scf.structure, post)
    values += [(f"n{m}f{i + 1}", f(n)) for m in "kq" for i, n in enumerate(mesh)]
    return namelist_text(f"Mobility of {carrier}, {mesh[0]}x{mesh[1]}x{mesh[2]} points", values)


# ====================================================================== files between steps
def irreducible_qpoints(dyn0: Path) -> int:
    """How many q-points ph.x computed (second line of ``<prefix>.dyn0``)."""
    try:
        return int(dyn0.read_text().split("\n")[1].split()[0])
    except (OSError, ValueError, IndexError) as exc:
        raise EpwError(f"{dyn0}: cannot read ph.x's list of q-points ({exc}).") from None


def coupling_links(ph_dir: Path, outdir: Path, prefix: str) -> dict[str, Path]:
    """The files the coupling step reads from ph.x's run, by the names EPW expects (what QE's
    ``epw_pp.py`` copies)."""
    scratch = outdir / "_ph0"
    links = {f"{SAVE_DIR}/{prefix}.phsave": scratch / f"{prefix}.phsave"}
    for q in range(1, irreducible_qpoints(ph_dir / f"{prefix}.dyn0") + 1):
        links[f"{SAVE_DIR}/{prefix}.dyn_q{q}"] = ph_dir / f"{prefix}.dyn{q}"
        where = scratch if q == 1 else scratch / f"{prefix}.q_{q}"
        for name in (DVSCF, f"{DVSCF}_paw"):
            # a serial build of ph.x writes no process number
            found = [p for s in ("1", "") if (p := where / f"{prefix}.{name}{s}").is_file()]
            if found:
                links[f"{SAVE_DIR}/{prefix}.{name}_q{q}"] = found[0]
            elif name == DVSCF:
                raise EpwError(
                    f"{where}: ph.x's potential changes ({prefix}.{DVSCF}1) are missing: the "
                    "phonon step has to run again."
                )
    return links


def mobility_links(epw_dir: Path, outdir: Path, prefix: str, target: str) -> dict[str, Path]:
    """The coupling step's results for a carrier's run; ``target`` is that run's own outdir."""
    links = {
        f"{target}/{prefix}.save": outdir / f"{prefix}.save",
        f"{target}/{prefix}.epmatwp": outdir / f"{prefix}.epmatwp",
        f"{prefix}.ukk": epw_dir / f"{prefix}.ukk",
        **{name: epw_dir / name for name in COUPLING_FILES},
    }
    for path in links.values():
        if not path.exists():
            raise EpwError(f"{path} is missing: the coupling step (epw) has to run again.")
    return links


# ====================================================================== band edges
@dataclass(frozen=True, eq=False)
class Hamiltonian:
    """Wannier90's ``<seed>_hr.dat``: H(R) in eV, already divided by the degeneracy of R."""

    vectors: NDArray[np.int64]  # (nr, 3)
    matrices: NDArray[np.complex128]  # (nr, n, n)

    def energies(self, kpoints: NDArray[np.float64]) -> NDArray[np.float64]:
        """Band energies (k-point, band) at crystal k-points."""
        n = self.matrices.shape[1]
        flat = self.matrices.reshape(len(self.vectors), n * n)
        out = np.empty((len(kpoints), n))
        for start in range(0, len(kpoints), _BATCH):
            k = kpoints[start : start + _BATCH]
            h = (np.exp(2j * np.pi * (k @ self.vectors.T)) @ flat).reshape(len(k), n, n)
            out[start : start + _BATCH] = np.linalg.eigvalsh((h + h.conj().swapaxes(1, 2)) / 2)
        return out


def read_hamiltonian(path: Path) -> Hamiltonian:
    try:
        lines = path.read_text().splitlines()
        n, nr = int(lines[1]), int(lines[2])
        rows = math.ceil(nr / 15)
        degeneracy = np.array([int(x) for line in lines[3 : 3 + rows] for x in line.split()])
        body = " ".join(lines[3 + rows : 3 + rows + nr * n * n])
        data = np.array(body.split(), float).reshape(nr, n * n, 7)
    except (OSError, ValueError, IndexError) as exc:
        raise EpwError(f"{path}: cannot read the Wannier Hamiltonian ({exc}).") from None
    if len(degeneracy) != nr:
        raise EpwError(f"{path}: malformed degeneracies.")
    # the first orbital index runs fastest
    matrices = (data[:, :, 5] + 1j * data[:, :, 6]).reshape(nr, n, n).swapaxes(1, 2)
    return Hamiltonian(data[:, 0, :3].astype(np.int64), matrices / degeneracy[:, None, None])


@dataclass(frozen=True)
class BandEdges:
    """Valence band maximum and conduction band minimum on the fine mesh (eV)."""

    vbm_ev: float
    cbm_ev: float

    @property
    def gap_ev(self) -> float:
        return self.cbm_ev - self.vbm_ev

    def of(self, carrier: Carrier) -> float:
        return self.cbm_ev if carrier == "electrons" else self.vbm_ev


def band_edges(h: Hamiltonian, mesh: tuple[int, int, int], occupied: int) -> BandEdges:
    if not 0 < occupied < h.matrices.shape[1]:
        raise EpwError(
            f"{h.matrices.shape[1]} Wannier functions do not hold {occupied} occupied bands and "
            "a conduction band."
        )
    energies = h.energies(wannier.mesh_points(mesh))
    edges = BandEdges(
        float(np.max(energies[:, occupied - 1])), float(np.min(energies[:, occupied]))
    )
    if edges.gap_ev <= 0:
        raise EpwError(
            f"The interpolated bands have no gap (valence band up to {edges.vbm_ev:.3f} eV, "
            f"conduction band from {edges.cbm_ev:.3f} eV): there is no mobility to compute, or "
            "the Wannier functions are bad."
        )
    return edges


def screening_wavevector(density_cm3: float, temperature: float, epsilon: float) -> float:
    """1/λ (Å⁻¹) of carriers that screen an impurity (Debye: q² = n e²/(ε₀ ε k_B T)). Impurities
    scatter by about this wavevector, so a fine mesh has to resolve it."""
    q2 = 4 * math.pi * COULOMB_EV_ANG * density_cm3 * 1e-24 / (epsilon * KB_EV * temperature)
    return math.sqrt(q2)


def conductivity_mass(
    h: Hamiltonian,
    cell: NDArray[np.float64],
    mesh: tuple[int, int, int],
    occupied: int,
    carrier: Carrier,
    temperature: float,
    dimensions: int = 3,
) -> float:
    """The mass (m_e) that the thermal carriers on ``mesh`` have in a conductivity, averaged over
    directions: d k_B T / <v²> in d dimensions. A mobility is proportional to its inverse, so
    comparing two meshes shows, without any coupling, how well one samples the band edge."""
    # E(k) = E(−k): half of the first axis is enough
    kpoints = wannier.mesh_points(mesh)
    first = np.rint(kpoints[:, 0] * mesh[0]).astype(int)
    half = 2 * first <= mesh[0]
    kpoints, first = kpoints[half], first[half]
    twice = np.where((first == 0) | (2 * first == mesh[0]), 1.0, 2.0)
    sign = 1.0 if carrier == "electrons" else -1.0
    bands = slice(occupied, None) if carrier == "electrons" else slice(0, occupied)
    energies = sign * h.energies(kpoints)[:, bands]
    kt = KB_EV * temperature
    x = (energies - np.min(energies)) / kt
    near = np.any(x < 2 * MIN_WINDOW_KT, axis=1)
    weights = np.exp(-x[near]) * twice[near, None]
    squared = np.zeros_like(weights)
    for axis in np.eye(3) * _DK:
        step = axis @ np.asarray(cell).T / (2 * np.pi)  # crystal coordinates
        above, below = (h.energies(kpoints[near] + s * step)[:, bands] for s in (1, -1))
        squared += ((above - below) / (2 * _DK)) ** 2
    mean = float(np.sum(weights * squared) / np.sum(weights))
    return dimensions * kt * HBAR2_ME / mean if mean > 1e-12 else math.inf


def symmetry_error(
    h: Hamiltonian,
    rotations: NDArray[np.int64],
    mesh: tuple[int, int, int],
    band: int,
    edge: Literal["top", "bottom"],
) -> float:
    """How far band ``band`` (from 0) breaks the crystal's symmetry near its edge (eV): the largest
    difference between k-points that ``rotations`` (of crystal coordinates) make equivalent.

    Wannier functions of a coarse k-mesh are not symmetric, and their interpolation can split
    equivalent valleys by more than k_B T, which moves the carriers into one of them."""
    kpoints = wannier.mesh_points(mesh)
    energies = h.energies(kpoints)[:, band]
    extreme = np.max(energies) if edge == "top" else np.min(energies)
    near = np.abs(energies - extreme) < EDGE_RANGE_EV
    return max(
        float(np.max(np.abs(h.energies(kpoints[near] @ w)[:, band] - energies[near])))
        for w in rotations
    )


def fermi_symmetry_error(
    h: Hamiltonian,
    rotations: NDArray[np.int64],
    mesh: tuple[int, int, int],
    fermi_ev: float,
    window_ev: float,
) -> float:
    """:func:`symmetry_error` of the states within ``window_ev`` of the Fermi level (eV)."""
    kpoints = wannier.mesh_points(mesh)
    energies = h.energies(kpoints)
    near = np.abs(energies - fermi_ev) < window_ev
    if not near.any():
        return 0.0
    points = np.any(near, axis=1)
    return max(
        float(np.max(np.abs(h.energies(kpoints[points] @ w) - energies[points])[near[points]]))
        for w in rotations
    )


# ====================================================================== results
@dataclass(frozen=True, eq=False)
class Mobility:
    """One carrier's mobility tensors (cm²/Vs) by temperature: from the Boltzmann equation and in
    the self-energy relaxation time approximation (SERTA)."""

    carrier: Carrier
    temperatures: NDArray[np.float64]
    fermi_ev: NDArray[np.float64]
    concentration_cm3: float
    bte: NDArray[np.float64]  # (temperature, 3, 3)
    serta: NDArray[np.float64]
    iterations: int
    converged: bool
    slab: bool = False  # in the plane xy; the concentration is then per cm²
    hall_axis: str = ""  # of the magnetic field; "" without one
    hall_factor: NDArray[np.float64] | None = None  # by temperature, positive as in a simple band

    def _average(self, tensor: NDArray[np.float64]) -> NDArray[np.float64]:
        n = 2 if self.slab else 3
        return np.asarray(np.trace(tensor[:, :n, :n], axis1=1, axis2=2) / n)

    @property
    def average(self) -> NDArray[np.float64]:
        """The mean over directions: the mobility of a cubic crystal or a polycrystal, or that in
        the plane of a slab."""
        return self._average(self.bte)

    @property
    def hall_mobility(self) -> NDArray[np.float64] | None:
        """Hall factor times the drift mobility across the field."""
        if self.hall_factor is None:
            return None
        a, b = _across(self.hall_axis)
        return np.asarray(self.hall_factor * (self.bte[:, a, a] + self.bte[:, b, b]) / 2)

    def asymmetry(self, cell: NDArray[np.float64], rotations: NDArray[np.int64]) -> float:
        """How far the tensors are from what the crystal's symmetry allows, relative to the
        average: an error estimate, as EPW imposes only the operations pw.x found."""
        a = np.asarray(cell, float).T
        inverse = np.linalg.inv(a)
        allowed = np.mean([(r := a @ w @ inverse) @ self.bte @ r.T for w in rotations], axis=0)
        off = np.max(np.abs(self.bte - allowed), axis=(1, 2))
        return float(np.max(off / np.abs(self.average)))

    @property
    def average_serta(self) -> NDArray[np.float64]:
        return self._average(self.serta)


def _across(axis: str) -> tuple[int, int]:
    """The two directions that follow a field's cyclically."""
    i = HALL_AXES.index(axis)
    return (i + 1) % 3, (i + 2) % 3


_HEADER = re.compile(r"Drift (Hole|Elec) mobility")
_ITERATION = re.compile(r"Iteration number:\s*(\d+)")
_EXPONENT = re.compile(r"(\d)([+-]\d{3})$")


def _float(text: str) -> float:
    """Fortran drops the E of a three-digit exponent: ``0.1-100``."""
    return float(_EXPONENT.sub(r"\1E\2", text))


def _table(lines: Sequence[str], start: int) -> list[tuple[list[float], NDArray[np.float64]]]:
    """The rows below a header: (T, E_F, density) and the tensor of every temperature."""
    rows: list[tuple[list[float], NDArray[np.float64]]] = []
    i = start
    while i < len(lines) and (not lines[i].strip() or "===" in lines[i] or "[K]" in lines[i]):
        i += 1
    while i + 2 < len(lines):
        first = lines[i].split()
        if len(first) != 7:
            break
        tensor = [first[4:], *(lines[i + j].split()[1:] for j in (1, 2))]
        rows.append(([_float(x) for x in first[:3]], np.array([[_float(x) for x in r]
                     for r in tensor])))  # fmt: skip
        i += 3
    return rows


def _converged(lines: Sequence[str]) -> bool:
    return not any("did not converge" in line for line in lines)


def _field_converged(lines: Sequence[str], bte: NDArray[np.float64]) -> bool:
    """EPW's own limit for the equation in a field is below the rounding errors, so it often says
    that it did not converge. What counts is the error against the field's effect: about
    4e-8 μ² (cm²/Vs) at :data:`HALL_FIELD_T`."""
    if _converged(lines):
        return True
    errors = [_float(line.split()[0]) for line in lines if line.rstrip().endswith("Max error")]
    smallest = float(np.min(np.trace(bte[:, :2, :2], axis1=1, axis2=2) / 2))
    return bool(errors) and errors[-1] < _FIELD_TOLERANCE * smallest**2


def _summary(lines: Sequence[str]) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    """The end of a run in a magnetic field: SERTA and full solution, each (temperature, 3, 3), of
    the drift mobility without the field and of the Hall factor."""
    start = next((i for i, line in enumerate(lines) if "Summary and Hall factor" in line), None)
    if start is None:
        return None
    drift, hall = [], []
    for i in range(start, len(lines)):
        if "Mobility tensor without magnetic field" in lines[i]:
            rows = [line.split("|")[0].split() for line in lines[i + 1 : i + 4]]
            drift.append([[_float(x) for x in row] for row in rows])
        elif lines[i].strip() == "Hall factor":
            hall.append([[_float(x) for x in line.split()] for line in lines[i + 1 : i + 4]])
    a, b = np.array(drift, float), np.array(hall, float)
    if not len(a) or len(a) % 2 or a.shape != b.shape or a.shape[1:] != (3, 3):
        raise ValueError("incomplete Hall summary")
    return a.reshape(2, -1, 3, 3), b.reshape(2, -1, 3, 3)


def read_mobility(path: Path, hall_axis: str = "", slab: bool = False) -> Mobility:
    """EPW's output of one carrier: the first table is SERTA, the last one the solution (in a
    field, ``hall_axis``, both come from the summary)."""
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError as exc:
        raise EpwError(f"{path}: cannot read it ({exc.strerror or exc}).") from None
    # with a field, EPW solves the equation without it first
    split = next((i for i, line in enumerate(lines) if "with B-field" in line), len(lines))
    tables, carrier, iterations = [], "", 0
    try:
        for i, line in enumerate(lines):
            if m := _HEADER.search(line):
                carrier = m[1]
                tables.append(_table(lines, i + 1))
            elif i < split and (m := _ITERATION.search(line)):
                iterations = int(m[1])
        summary = _summary(lines) if hall_axis else None
    except ValueError as exc:
        raise EpwError(f"{path}: malformed mobility table ({exc}).") from None
    if len(tables) < 2 or not tables[-1] or len(tables[0]) != len(tables[-1]):
        raise EpwError(f"{path}: no solution of the Boltzmann equation. Did EPW finish?")
    head = np.array([row[0] for row in tables[-1]])
    bte = np.array([row[1] for row in tables[-1]])
    serta = np.array([row[1] for row in tables[0]])
    factor = None
    if hall_axis:
        if summary is None or len(summary[0][0]) != len(bte):
            raise EpwError(f"{path}: no Hall factor. Did EPW finish?")
        serta, bte = summary[0]
        a, b = _across(hall_axis)
        # EPW's sign is that of the carriers' charge
        factor = (summary[1][1][:, a, b] - summary[1][1][:, b, a]) / 2
        factor = factor if carrier == "Hole" else -factor
        if not np.isfinite(factor).all():
            raise EpwError(f"{path}: the Hall factor is not a number.")
    if slab:  # EPW writes 1 for zz in its summary
        serta, bte = serta.copy(), bte.copy()
        serta[:, 2, 2] = bte[:, 2, 2] = 0.0
    if not np.isfinite(bte).all():
        raise EpwError(f"{path}: the mobility is not a number.")
    return Mobility(
        "holes" if carrier == "Hole" else "electrons",
        head[:, 0],
        head[:, 1],
        float(abs(head[0, 2])),
        bte,
        serta,
        iterations,
        _converged(lines[:split]) and _field_converged(lines[split:], bte),
        slab,
        hall_axis,
        factor,
    )


def outdir_of(calc: PwCalculation) -> str:
    return str(calc.get("control", "outdir", DEFAULT_OUTDIR))


__all__ = [
    "CARRIERS",
    "BandEdges",
    "Carrier",
    "EpwError",
    "Hamiltonian",
    "Mobility",
    "band_edges",
    "carriers",
    "coarse_mesh",
    "common_values",
    "conductivity_mass",
    "coupling_links",
    "coupling_text",
    "coupling_unsupported",
    "density",
    "epw_setup",
    "fermi_symmetry_error",
    "fine_mesh",
    "grid_issues",
    "irreducible_qpoints",
    "is_slab",
    "layer_root",
    "mobility_issues",
    "mobility_links",
    "mobility_text",
    "namelist_text",
    "nscf_for",
    "outdir_of",
    "read_hamiltonian",
    "read_mobility",
    "screening_wavevector",
    "symmetry_error",
    "unsupported",
]
