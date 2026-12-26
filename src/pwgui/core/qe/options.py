# SPDX-License-Identifier: GPL-3.0-or-later
"""Calculation options and smart defaults: one model for the GUI, the CLI and (M2) workflows.

:class:`CalcOptions` says *what* to compute, in PWGui's units (eV, Å, fs, GPa); :func:`build_pw`
turns it into a :class:`~pwgui.core.qe.pw_input.PwCalculation` in QE's units (Ry, bohr, Ry atomic
time, kbar). Only values that differ from pw.x's defaults are written, so inputs stay short.
Converted values are rounded to 3 significant figures: 0.136 eV of smearing is written as
``degauss = 0.01``.

The precision level (MedeA style) scales cutoffs, k-spacing and convergence thresholds together;
explicit fields win over it, and ``overrides`` (the Expert section, ``--set``) win over everything.

:func:`options_from` is the inverse: the options that rebuild an existing calculation (a project
calculation, a deck, an imported pw.x input), with whatever they cannot express as overrides.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, get_args

import numpy as np

from pwgui.core.qe import dipole, hp
from pwgui.core.qe.fortran import format_value
from pwgui.core.qe.kpath import DEFAULT_PATH_DENSITY
from pwgui.core.qe.kpoints import (
    KGamma,
    KList,
    KMesh,
    KPoints,
    mesh_from_spacing,
    reciprocal_lengths,
)
from pwgui.core.qe.pseudos import PseudoInfo, suggested_cutoffs
from pwgui.core.qe.pw_input import (
    DEFAULT_OUTDIR,
    DEFAULT_PREFIX,
    HubbardSpec,
    PwCalculation,
    pseudos_by_kind,
    starting_magnetization,
)
from pwgui.core.qe.pw_rules import CELL_CALCULATIONS, hybrid_parent, is_managed
from pwgui.core.run.local import RunSpec
from pwgui.core.structure.model import Structure
from pwgui.errors import PwguiError
from pwgui.units import RY_BOHR_TO_EV_ANG, RY_EV, RY_TIME_FS

Calculation = Literal["scf", "relax", "vc-relax", "md", "vc-md"]
PrecisionName = Literal["low", "normal", "high", "accurate"]
Spin = Literal["auto", "none", "collinear", "noncollinear", "soc"]
Occupations = Literal["smearing", "fixed", "tetrahedra_opt"]
CellFreedom = Literal["all", "ibrav", "shape", "volume", "2Dxy"]
#: what a workflow computes after the SCF (core.workflow.recipes.plan_workflow)
DipoleMode = Literal["auto", "on", "off"]
DIPOLE_MODES: tuple[str, ...] = ("auto", "on", "off")
Property = Literal[
    "bands",
    "dos",
    "pdos",
    "charge_density",
    "spin_density",
    "elf",
    "work_function",
    "hubbard_u",
    "wannier",
    "optics",
    "tddfpt",
    "eels",
    "bader",
    "transport",
    "fermi_surface",
    "phonons",
    "vibrations",
    "gw",
    "bse",
    "mobility",
    "superconductivity",
    "solvation",
]
WannierMode = Literal["auto", "isolated", "erfc", "projections"]
PROPERTIES: tuple[Property, ...] = get_args(Property)
#: scans of one structure (M5): their variants and fit (core.workflow.studies.plan_study)
StudyKind = Literal["convergence", "eos", "elastic", "neb", "phonopy", "qha", "phono3py"]
STUDY_KINDS: tuple[StudyKind, ...] = get_args(StudyKind)
#: what a convergence test scans
ScanParameter = Literal["ecutwfc", "ecutrho", "kspacing"]
SCAN_PARAMETERS: tuple[ScanParameter, ...] = get_args(ScanParameter)

CALCULATIONS: tuple[Calculation, ...] = ("scf", "relax", "vc-relax", "md", "vc-md")
RELAX_CALCULATIONS = frozenset({"relax", "vc-relax"})
MD_CALCULATIONS = frozenset({"md", "vc-md"})


class OptionsError(PwguiError):
    """Calculation options that cannot be turned into an input (e.g. an unknown level)."""


@dataclass(frozen=True)
class PrecisionLevel:
    """What one precision level sets. ``conv_thr`` stays in Ry per atom: it is pw.x's estimate of
    the SCF error, and these values are pinned by the M0 golden inputs."""

    name: PrecisionName
    label: str
    cutoff_factor: float  # × the pseudopotentials' suggested cutoffs
    kspacing: float  # Å⁻¹, including 2π
    conv_thr_ry_per_atom: float
    fmax_ev_ang: float  # relaxation: max force
    energy_ev_per_atom: float  # relaxation: energy change between ionic steps


PRECISION_LEVELS: Mapping[PrecisionName, PrecisionLevel] = {
    "low": PrecisionLevel("low", "Low", 0.8, 0.30, 1e-7, 0.05, 1e-3),
    "normal": PrecisionLevel("normal", "Normal", 1.0, 0.20, 1e-9, 0.02, 1e-4),
    "high": PrecisionLevel("high", "High", 1.2, 0.15, 1e-10, 0.01, 1e-5),
    "accurate": PrecisionLevel("accurate", "Accurate", 1.4, 0.10, 1e-11, 0.005, 1e-6),
}

#: 0.01 Ry, the usual metallic smearing, in eV
DEFAULT_DEGAUSS_EV = 0.01 * RY_EV
#: pw.x defaults; build_pw writes these variables only when the options differ
QE_DEFAULTS: Mapping[str, Any] = {
    "mixing_beta": 0.7,
    "mixing_mode": "plain",
    "electron_maxstep": 100,
    "diagonalization": "david",
    "nstep_relax": 50,
}


@dataclass(frozen=True)
class ScfOptions:
    """Electronic minimization. ``conv_thr_ev`` is the total estimated error (eV); None: from the
    precision level, scaled by the number of atoms."""

    conv_thr_ev: float | None = None
    mixing_beta: float = 0.7
    mixing_mode: Literal["plain", "TF", "local-TF"] = "plain"
    max_steps: int = 100
    diagonalization: Literal["david", "ppcg", "paro", "cg", "rmm-davidson"] = "david"


@dataclass(frozen=True)
class RelaxOptions:
    """Geometry optimization (relax, vc-relax). None: from the precision level."""

    fmax_ev_ang: float | None = None
    energy_ev: float | None = None  # total energy change between ionic steps
    algorithm: Literal["bfgs", "fire", "damp"] = "bfgs"
    cell: CellFreedom = "all"  # vc-relax only
    press_gpa: float = 0.0  # vc-relax only
    max_steps: int = 50


Thermostat = Literal["not_controlled", "initial", "svr", "berendsen", "andersen", "rescaling"]
#: thermostats with a time constant (``nraise``)
COUPLED_THERMOSTATS = frozenset({"svr", "berendsen", "andersen", "rescaling"})


@dataclass(frozen=True)
class MdOptions:
    """Molecular dynamics (md, vc-md)."""

    dt_fs: float = 1.0
    steps: int = 100
    #: "initial": velocities at ``temperature_k``, then constant energy; "not_controlled": from
    #: rest. pw.x's vc-md knows "rescaling" only and ignores svr, berendsen and andersen.
    thermostat: Thermostat = "initial"
    temperature_k: float = 300.0
    #: the thermostat's time (pw.x ``nraise``, whose default of one step would drown the dynamics)
    coupling_fs: float = 100.0


#: dos.x/projwfc.x energy step (eV). Their own default, 0.01 eV, made dos.x's tetrahedron DOS
#: take 80 s for Si on a 22³ mesh (its cost grows with the number of energies); 0.05 eV is
#: finer than a DOS plot shows.
DEFAULT_DOS_STEP_EV = 0.05


@dataclass(frozen=True)
class PostOptions:
    """Steps that reuse an SCF's charge density: the band structure (pw.x ``bands``) and the
    denser ``nscf`` run behind DOS and PDOS. See :func:`build_bands` and :func:`build_nscf`."""

    nbnd: int | None = None  # None: occupied bands plus empty ones (:func:`bands_with_empty`)
    path_density: float = DEFAULT_PATH_DENSITY  # k-path points per Å⁻¹, with 2π
    path: str | None = None  # custom path of special-point labels ("GX,LG"); None: standard
    nscf_kspacing: float | None = None  # Å⁻¹ incl. 2π; None: twice the SCF's mesh
    nscf_occupations: Literal["tetrahedra_opt", "smearing"] = "tetrahedra_opt"
    #: dos.x/projwfc.x energy step DeltaE (eV); None: the programs' default (0.01 eV)
    dos_step_ev: float | None = DEFAULT_DOS_STEP_EV
    #: Gaussian broadening of DOS and PDOS (eV); None: tetrahedra, or the SCF's smearing width
    dos_broadening_ev: float | None = None
    #: cell axis (0, 1, 2) across the slab for the work function; None: the widest vacuum
    work_function_axis: int | None = None
    #: hp.x (Hubbard U): q-point spacing (Å⁻¹ with 2π) and its conv_thr_chi
    hp_q_spacing: float = hp.DEFAULT_Q_SPACING
    hp_conv_thr_chi: float = hp.DEFAULT_CONV_THR_CHI
    #: Wannier90 (core.qe.wannier): "auto" is SCDM "isolated" for fixed occupations, else "erfc";
    #: "projections" takes ``wannier_projections`` (Wannier90's projection lines) instead of SCDM
    wannier_mode: WannierMode = "auto"
    wannier_num_wann: int | None = None  # None: occupied bands (isolated) or the PP_CHI count
    wannier_kspacing: float = 0.4  # Å⁻¹ incl. 2π: the full uniform mesh of the nscf run
    wannier_mu_ev: float = 0.0  # erfc: scdm_mu above the Fermi energy (eV)
    wannier_sigma_ev: float = 2.0  # erfc: scdm_sigma (eV)
    #: erfc: take the centre, width and frozen window from the projectability fit (projwfc.x
    #: on the nscf run, Vitale et al.) instead of ``wannier_mu_ev`` and ``wannier_sigma_ev``
    wannier_fit: bool = True
    wannier_projections: tuple[str, ...] = ()
    #: optical spectra (core.qe.optics, epsilon.x); energies in eV
    optics_kspacing: float = 0.25  # Å⁻¹ incl. 2π: the full uniform mesh of the nscf run
    optics_nbnd: int | None = None  # None: twice the occupied bands (at least 8 empty)
    optics_wmin_ev: float = 0.0
    optics_wmax_ev: float = 20.0
    optics_nw: int = 400
    optics_smeartype: Literal["gauss", "lorentz"] = "gauss"
    optics_smear_ev: float = 0.1  # interband broadening
    optics_intrasmear_ev: float = 0.1  # intraband (Drude) broadening, metals only
    optics_shift_ev: float = 0.0  # scissor shift of the empty bands
    #: TDDFPT (core.qe.tddfpt): Lanczos steps, then the spectrum in eV
    tddfpt_itermax: int = 500
    tddfpt_itermax_extrapolated: int = 10000
    tddfpt_extrapolation: Literal["no", "osc", "bi-osc"] = "osc"
    tddfpt_smear_ev: float = 0.1
    tddfpt_wmin_ev: float = 0.0
    tddfpt_wmax_ev: float = 30.0
    tddfpt_step_ev: float = 0.02
    eels_q: tuple[float, float, float] = (0.5, 0.0, 0.0)  # in 2π/a, Cartesian
    #: Bader charges (core.qe.bader): the partition algorithm and whether low density is vacuum
    bader_method: Literal["neargrid", "ongrid", "weight"] = "neargrid"
    bader_vacuum: Literal["off", "auto"] = "off"
    #: BoltzTraP2 transport (core.qe.transport): the dense nscf mesh, the interpolation and the
    #: temperatures (K)
    transport_kspacing: float = 0.25
    transport_nbnd: int | None = None  # None: occupied bands plus empty ones, as for the DOS
    transport_multiplier: float = 5.0  # interpolated k-points per DFT point
    transport_window_ev: float = 4.0  # bands within ± this of E_F are interpolated
    transport_temperatures: tuple[float, ...] = (300.0, 500.0, 700.0)
    transport_scissor_ev: float | None = None  # open the gap to this value (eV)
    #: Fermi surface (core.qe.fermi): the dense nscf mesh and IFermi's interpolation
    fermi_kspacing: float = 0.15
    fermi_nbnd: int | None = None  # None: as for the DOS
    fermi_interpolation: float = 5.0  # interpolated k-points per DFT point
    #: phonons (core.qe.phonon): ph.x's q-mesh and threshold (Ry²), the acoustic sum rule, and
    #: the interpolated mesh and frequency step of the DOS; the path is ``path_density``/``path``
    phonon_qspacing: float = 0.5  # Å⁻¹ incl. 2π
    phonon_tr2: float = 1e-14
    phonon_mixing: float | None = None  # alpha_mix(1); None: ph.x's 0.7
    phonon_asr: Literal["crystal", "simple", "no"] = "crystal"
    phonon_dos_qspacing: float = 0.1  # Å⁻¹ incl. 2π
    phonon_dos_step_cm1: float = 1.0
    #: quasiparticle energies (core.qe.gw, Yambo G0W0): the nscf mesh and bands, the size of the
    #: dielectric matrix, the bands to correct and the terminator of the empty-state sums
    gw_kspacing: float = 0.4  # Å⁻¹ incl. 2π
    gw_nbnd: int | None = None  # None: free-electron states up to gw.DEFAULT_BAND_ENERGY_EV
    gw_block_ry: float = 6.0  # NGsBlkXp
    gw_exchange_ry: float | None = None  # EXXRLvcs; None: half of ecutrho
    gw_valence: int = 4  # corrected bands below and above the gap
    gw_conduction: int = 4
    gw_terminator: bool = True  # Bruneval-Gonze
    gw_rim_points: int = 1_000_000  # RandQpts: random points of the Coulomb integration
    gw_check: bool = False  # cheaper runs that show how converged the gap is
    #: absorption with excitons (core.qe.bse, Yambo BSE) on the GW run's mesh and screening
    bse_valence: int = 3  # bands of the electron-hole pairs, all corrected by the GW run
    bse_conduction: int = 3
    bse_solver: str = "diagonalization"  # or "haydock": less memory, no list of excitons
    bse_wmax_ev: float = 10.0
    bse_broadening_ev: float = 0.1
    #: carrier mobility (core.qe.epw): the q-mesh is ``phonon_qspacing``'s, the coarse k-mesh the
    #: multiple of it that ``wannier_kspacing`` asks for
    mobility_carriers: str = "both"  # or "electrons", "holes"
    mobility_temperatures: tuple[float, ...] = (300.0,)
    mobility_fine_kspacing: float = 0.05  # Å⁻¹ incl. 2π: interpolated k- and q-mesh
    mobility_window_ev: float = 0.3  # states this close to the band edge carry current
    mobility_concentration_cm3: float = 1e13  # low doping: the mobility does not depend on it
    mobility_sheet_cm2: float = 1e10  # carriers of a slab, per area
    mobility_hall: str = ""  # Cartesian direction of the magnetic field: "x", "y", "z"
    mobility_impurities_cm3: float = 0.0  # ionized impurities that scatter the carriers
    mobility_impurity_charge: float = 1.0  # their charge (e)
    #: superconductivity (core.qe.supercond) on the same coarse meshes
    supercond_muc: float = 0.1  # μ*, the Coulomb pseudopotential
    supercond_gap: str = "isotropic"  # Eliashberg equations: or "anisotropic", "none"
    supercond_temperatures: tuple[float, ...] = ()  # of the gap (K); empty: chosen below Tc
    supercond_fine_kspacing: float = 0.15  # Å⁻¹ incl. 2π: interpolated meshes
    supercond_fine_qspacing: float = 0.3
    supercond_smearing_ev: float = 0.1  # of the electrons at the Fermi level
    supercond_window_ev: float = 0.4  # states this close to the Fermi level couple
    #: implicit solvent (core.qe.environ, Environ): the cavity from the density (SCCS) or from soft
    #: spheres on the atoms (SSCS); "auto" takes them for molecules, the density for slabs
    solvent_model: str = "auto"  # or "sccs", "sscs"
    solvent_permittivity: float = 78.3  # static; water
    #: cavity terms (dyn/cm and GPa); None: fitted to molecules in water, and none for slabs and
    #: other solvents
    solvent_surface_tension: float | None = None
    solvent_pressure: float | None = None
    solvent_relax: bool = False  # relax the atoms, in vacuum and in the solvent
    #: Expert: Wannier90 keywords that replace PWGui's (``{"num_iter": 500}``)
    wannier_win: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class NebOptions:
    """A transition-state search with neb.x (core.qe.neb); a ``neb`` step's options."""

    images: int = 7  # the two ends included
    climbing: bool = True
    interpolation: Literal["idpp", "linear"] = "idpp"
    fmax_ev_ang: float = 0.05  # largest force across the path
    max_steps: int = 100

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> NebOptions:
        """From a step's options (other keys are ignored)."""
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names})


@dataclass(frozen=True)
class ScanOptions:
    """Settings of a study (:attr:`CalcOptions.study`). Empty value lists: chosen around the
    calculation's own values (core.workflow.studies)."""

    #: what a convergence test scans; ``ecutrho`` only matters for US/PAW files
    convergence: tuple[ScanParameter, ...] = ("ecutwfc", "kspacing")
    ecutwfc_ry: tuple[float, ...] = ()
    #: duals (ecutrho / ecutwfc) of the ecutrho scan
    duals: tuple[float, ...] = ()
    kspacings: tuple[float, ...] = ()  # Å⁻¹ incl. 2π; each distinct mesh is run once
    #: equation of state: volumes V × (1 ± volume_range), ``volume_points`` of them, evenly spaced
    volume_range: float = 0.06
    volume_points: int = 7
    #: relax the ions at each volume or strain (decision D3); None: when symmetry leaves them free
    relax_ions: bool | None = None
    #: elastic constants: each strain pattern at ± these magnitudes
    strain_magnitudes: tuple[float, ...] = (0.005, 0.01)
    #: transition state: the other end of the path, and whether its atoms are already in order
    neb: NebOptions = field(default_factory=NebOptions)
    neb_final: Structure | None = None
    neb_keep_order: bool = False
    #: phonons by finite displacements (core.workflow.displacements): repeats of the cell (None:
    #: as many as make it ``phonon_width`` Å wide in every direction), and the displacement (Å)
    phonon_supercell: tuple[int, int, int] | None = None
    phonon_width: float = 10.0
    phonon_displacement: float = 0.01
    #: lattice thermal conductivity (core.workflow.conductivity): how far every atom is moved (Å),
    #: and the number of supercells (None: phono3py's estimate)
    conductivity_displacement: float = 0.03
    conductivity_runs: int | None = None


@dataclass(frozen=True)
class CalcOptions:
    """What to compute, in PWGui units. Every field has a sensible default; see :func:`build_pw`."""

    calculation: Calculation = "scf"
    precision: PrecisionName = "normal"
    title: str = ""
    prefix: str = DEFAULT_PREFIX
    ecutwfc_ry: float | None = None  # None: pseudopotential suggestion × precision factor
    ecutrho_ry: float | None = None  # None: keeps the suggested dual (≥ 4·ecutwfc)
    kspacing: float | None = None  # Å⁻¹ incl. 2π; None: from precision
    functional: str | None = None  # input_dft; None: from the pseudopotentials
    #: pseudopotential family key (families.FAMILIES): its files' cutoffs come from the
    #: family's recommendation instead of the UPF suggestions
    pseudo_family: str | None = None
    spin: Spin = "auto"  # auto: collinear when the structure has magnetic moments
    occupations: Occupations = "smearing"
    smearing: Literal["mv", "gaussian", "mp", "fd"] = "mv"
    degauss_ev: float = DEFAULT_DEGAUSS_EV
    vdw: str | None = None  # vdw_corr, e.g. "dft-d3"
    charge: float = 0.0
    hubbard: HubbardSpec | None = None
    #: slabs: "auto" turns it on for a work function or when the two surfaces differ (M3 D5)
    dipole_correction: DipoleMode = "auto"
    scf: ScfOptions = field(default_factory=ScfOptions)
    relax: RelaxOptions = field(default_factory=RelaxOptions)
    md: MdOptions = field(default_factory=MdOptions)
    post: PostOptions = field(default_factory=PostOptions)
    #: computed after the SCF or relaxation, as a workflow (empty: the calculation alone)
    properties: tuple[Property, ...] = ()
    #: a scan of this calculation instead (M5): convergence test, equation of state, elastic
    #: constants; ``scan`` holds its settings
    study: StudyKind | None = None
    scan: ScanOptions = field(default_factory=ScanOptions)
    kpoints: KPoints | None = None  # explicit k-points; win over kspacing
    #: Expert settings, {namelist: {variable: value}} in QE units; they win over everything.
    #: None removes the variable (it is not written, so pw.x uses its default).
    overrides: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    #: Expert per-kind arrays, {variable: {kind: value}} in QE units; each replaces the array
    #: derived from the structure (``starting_magnetization`` from the moments); {} removes it
    per_kind: Mapping[str, Mapping[str, float]] = field(default_factory=dict)

    @property
    def level(self) -> PrecisionLevel:
        try:
            return PRECISION_LEVELS[self.precision]
        except KeyError:
            names = ", ".join(PRECISION_LEVELS)
            raise OptionsError(
                f"Unknown precision {self.precision!r}; use one of {names}."
            ) from None

    @property
    def is_hybrid(self) -> bool:
        return bool(self.functional) and hybrid_parent(self.functional or "") is not None


def _sig3(x: float) -> float:
    """Round to 3 significant figures (converted thresholds and widths)."""
    return float(f"{x:.3g}")


def pseudo_functional(options: CalcOptions, default: str = "PBE") -> str:
    """Functional to look for in the pseudopotential library: a hybrid's parent (PBE0 → PBE), a
    semilocal ``functional`` itself, else ``default``."""
    if not options.functional:
        return default
    parent = hybrid_parent(options.functional)
    if parent is not None:
        return parent
    from pwgui.core.qe.pseudos import normalize_functional

    return normalize_functional(options.functional) or default


def prefer_norm_conserving(options: CalcOptions) -> bool:
    """True for hybrids: pw.x runs them faster, and with fewer limitations, on NC files
    (see ``pseudo.hybrid_uspp``)."""
    return options.is_hybrid


def cutoffs(
    pseudos: Mapping[str, PseudoInfo], options: CalcOptions
) -> tuple[float, float, tuple[str, ...]]:
    """(ecutwfc, ecutrho) in Ry and the files without a usable suggestion.

    Suggestions × the precision factor, rounded up; ecutrho is raised to ≥ 4·ecutwfc after
    rounding. A file a family lists (by md5) suggests the family's tested cutoffs instead of
    its header's (``pseudo_family`` first, else the lowest recommendation).
    An explicit ``ecutwfc_ry`` without ``ecutrho_ry`` keeps the suggested dual. An explicit
    ``ecutrho_ry`` is kept as given, so validation can report one below 4·ecutwfc.
    """
    from pwgui.core.qe.families import load_family, with_recommended_cutoffs

    if options.pseudo_family:
        load_family(options.pseudo_family)  # a family that is not available is an error
    selected = [with_recommended_cutoffs(p, options.pseudo_family) for p in pseudos.values()]
    base = suggested_cutoffs(selected)
    factor = options.level.cutoff_factor
    wfc = math.ceil(base.ecutwfc * factor)
    rho = max(math.ceil(base.ecutrho * factor), 4 * wfc)
    if options.ecutwfc_ry is not None:
        dual = rho / wfc
        wfc_f = float(options.ecutwfc_ry)
        if options.ecutrho_ry is not None:
            return wfc_f, float(options.ecutrho_ry), base.missing
        return wfc_f, float(max(wfc_f * dual, 4 * wfc_f)), base.missing
    if options.ecutrho_ry is not None:
        return float(wfc), float(options.ecutrho_ry), base.missing
    return float(wfc), float(rho), base.missing


def kpoints_for(structure: Structure, options: CalcOptions) -> KPoints:
    if options.kpoints is not None:
        return options.kpoints
    spacing = options.kspacing if options.kspacing is not None else options.level.kspacing
    mesh = mesh_from_spacing(structure.cell, spacing, structure.pbc)
    if mesh == (1, 1, 1) and not any(structure.pbc):
        return KGamma()
    return KMesh(mesh)


def build_pw(
    structure: Structure,
    pseudos: Mapping[str, PseudoInfo],
    options: CalcOptions | None = None,
    *,
    qe_version: str | None = None,
) -> PwCalculation:
    """The pw.x calculation for ``options`` (default: a Normal-precision SCF).

    ``pseudos`` may be keyed by kind or by element. Deterministic: the same arguments give a
    byte-identical ``to_text()``.
    """
    options = options or CalcOptions()
    level = options.level
    by_kind = pseudos_by_kind(structure, pseudos)
    present = {k: by_kind[k] for k in structure.species if k in by_kind}
    ecutwfc, ecutrho, _missing = cutoffs(present, options)
    calc = options.calculation
    if calc not in CALCULATIONS:
        raise OptionsError(f"Unknown calculation {calc!r}; use one of {', '.join(CALCULATIONS)}.")

    control: dict[str, Any] = {
        "calculation": calc,
        "prefix": options.prefix or DEFAULT_PREFIX,
        "outdir": DEFAULT_OUTDIR,
        "tprnfor": True,
        "tstress": True,
    }
    if options.title:
        control["title"] = options.title
    system: dict[str, Any] = {"ecutwfc": ecutwfc, "ecutrho": ecutrho}
    if options.functional:
        system["input_dft"] = options.functional
    system["occupations"] = options.occupations
    if options.occupations == "smearing":
        system["smearing"] = options.smearing
        system["degauss"] = _sig3(options.degauss_ev / RY_EV)
    per_kind: dict[str, dict[str, float]] = {}
    start = starting_magnetization(structure, by_kind)
    spin = options.spin
    if spin == "auto":
        spin = "collinear" if start else "none"
    if spin == "collinear":
        system["nspin"] = 2
        if start:
            per_kind["starting_magnetization"] = start
    elif spin in ("noncollinear", "soc"):
        system["noncolin"] = True
        if spin == "soc":
            system["lspinorb"] = True
    if options.vdw:
        system["vdw_corr"] = options.vdw
    if options.charge:
        system["tot_charge"] = options.charge
    for var, values in options.per_kind.items():
        per_kind[var] = dict(values)
    per_kind = {var: values for var, values in per_kind.items() if values}

    scf = options.scf
    conv = (
        _sig3(scf.conv_thr_ev / RY_EV)
        if scf.conv_thr_ev is not None
        else float(f"{level.conv_thr_ry_per_atom * structure.nat:.1g}")
    )
    electrons: dict[str, Any] = {"conv_thr": conv}
    for name, value in (
        ("mixing_beta", scf.mixing_beta),
        ("mixing_mode", scf.mixing_mode),
        ("electron_maxstep", scf.max_steps),
        ("diagonalization", scf.diagonalization),
    ):
        if value != QE_DEFAULTS[name]:
            electrons[name] = value

    params: dict[str, dict[str, Any]] = {
        "control": control,
        "system": system,
        "electrons": electrons,
    }
    if calc in RELAX_CALCULATIONS:
        relax = options.relax
        fmax = relax.fmax_ev_ang if relax.fmax_ev_ang is not None else level.fmax_ev_ang
        energy = (
            relax.energy_ev
            if relax.energy_ev is not None
            else level.energy_ev_per_atom * structure.nat
        )
        control["forc_conv_thr"] = _sig3(fmax / RY_BOHR_TO_EV_ANG)
        control["etot_conv_thr"] = _sig3(energy / RY_EV)
        if relax.max_steps != QE_DEFAULTS["nstep_relax"]:
            control["nstep"] = relax.max_steps
        params["ions"] = {"ion_dynamics": relax.algorithm}
        if calc in CELL_CALCULATIONS:
            cell: dict[str, Any] = {"cell_dynamics": "bfgs", "cell_dofree": relax.cell}
            if relax.press_gpa:
                cell["press"] = _sig3(relax.press_gpa * 10.0)  # GPa → kbar
            params["cell"] = cell
    elif calc in MD_CALCULATIONS:
        md = options.md
        # Thermostat velocities break the crystal symmetry (pw.x then aborts in checkallsym), and
        # symmetrized forces would keep an NVE trajectory artificially symmetric.
        system["nosym"] = True
        control["dt"] = _sig3(md.dt_fs / RY_TIME_FS)
        control["nstep"] = md.steps
        ions: dict[str, Any] = {"ion_temperature": md.thermostat}
        if md.thermostat != "not_controlled":
            ions["tempw"] = md.temperature_k
        if md.thermostat in COUPLED_THERMOSTATS:
            ions["nraise"] = max(1, round(md.coupling_fs / md.dt_fs))
        params["ions"] = ions
        if calc in CELL_CALCULATIONS:
            # pw.x's default for vc-md, 'none', keeps the cell fixed
            params["cell"] = {"cell_dynamics": "w", "cell_dofree": options.relax.cell}
            if options.relax.press_gpa:
                params["cell"]["press"] = _sig3(options.relax.press_gpa * 10.0)

    for namelist, values in _dipole_parameters(structure, options).items():
        params.setdefault(namelist, {}).update(values)

    for namelist, values in options.overrides.items():
        section = params.setdefault(namelist.lower(), {})
        for name, value in values.items():
            for key in [k for k in section if k.lower() == name.lower()]:
                del section[key]
            if value is not None:
                section[name] = value
    params = {namelist: values for namelist, values in params.items() if values}
    return PwCalculation(
        structure,
        by_kind,
        kpoints_for(structure, options),
        params,
        per_kind,
        hubbard=options.hubbard,
        qe_version=qe_version,
    )


def dipole_wanted(structure: Structure, options: CalcOptions) -> bool:
    """Whether ``options`` ask for a dipole correction on ``structure``: "on", or "auto" for a
    slab with a work function to compute or two different surfaces."""
    mode = options.dipole_correction
    if mode not in DIPOLE_MODES:
        raise OptionsError(
            f"Unknown dipole correction {mode!r}; use one of {', '.join(DIPOLE_MODES)}."
        )
    if mode != "auto":
        return mode == "on"
    if dipole.slab_axis(structure) is None:
        return False
    return "work_function" in options.properties or dipole.sides_differ(structure)


def _dipole_parameters(structure: Structure, options: CalcOptions) -> dict[str, dict[str, Any]]:
    if not dipole_wanted(structure, options):
        return {}
    saw = dipole.sawtooth(structure)
    if saw is not None:
        return saw.parameters()
    # "on" where no sawtooth fits: written as asked, and pw_checks says why it cannot work
    return {"control": {"tefield": True, "dipfield": True}, "system": {"eamp": 0.0}}


# ---------------------------------------------------------------------- bands and nscf steps
#: control variables of an SCF that a non-self-consistent run does not use
_SCF_ONLY_CONTROL = frozenset(
    {"tprnfor", "tstress", "forc_conv_thr", "etot_conv_thr", "nstep", "dt", "lfcp", "trism"}
)


def parse_temperatures(text: str) -> tuple[float, ...]:
    """Temperatures in K as a user writes them: ``100, 300`` and ranges ``100:500:50`` (both ends
    included). ValueError names the entry that is neither."""
    values: list[float] = []
    for part in (p.strip() for p in text.replace(";", ",").split(",")):
        if not part:
            continue
        try:
            numbers = [float(x) for x in part.split(":")]
            if not all(map(math.isfinite, numbers)):
                raise ValueError
            if len(numbers) == 1:
                values.append(numbers[0])
                continue
            start, stop, step = numbers
        except ValueError:
            raise ValueError(f"{part!r} is neither a temperature nor a range 100:500:50.") from None
        if step <= 0 or stop < start or (stop - start) / step > 1000:
            raise ValueError(f"{part!r}: a range goes up, as in 100:500:50.")
        count = math.floor((stop - start) / step + 1e-9) + 1
        values += [round(start + i * step, 6) for i in range(count)]
    return tuple(dict.fromkeys(values))


def format_temperatures(values: Sequence[float]) -> str:
    """The inverse of :func:`parse_temperatures`: four or more even steps become a range."""
    if len(values) > 3:
        step = round(values[1] - values[0], 6)
        text = f"{values[0]:g}:{values[-1]:g}:{step:g}"
        if step > 0 and parse_temperatures(text) == tuple(values):
            return text
    return ", ".join(f"{t:g}" for t in values)


def occupied_bands(calc: PwCalculation) -> int:
    """Bands that hold the valence electrons: ⌈N_e/2⌉ per spin channel, N_e when noncollinear.

    N_e is the pseudopotentials' valence charge of every atom minus ``tot_charge``."""
    by_kind = calc.pseudos
    valence = sum(by_kind[k].z_valence for k in calc.structure.kinds if k in by_kind)
    electrons = valence - float(calc.get("system", "tot_charge", 0.0) or 0.0)
    if calc.get("system", "noncolin") is True:
        return max(1, math.ceil(electrons - 1e-6))
    return max(1, math.ceil(electrons / 2 - 1e-6))


def bands_with_empty(calc: PwCalculation) -> int:
    """``nbnd`` for band structures and DOS: max(⌈1.2·N_occ⌉, N_occ + 8), the occupied bands plus
    enough empty ones to show the conduction bands (pw.x's own metal default is 1.2·N_occ)."""
    n = occupied_bands(calc)
    return max(math.ceil(1.2 * n), n + 8)


def _non_scf(
    scf: PwCalculation, calculation: str, kpoints: KPoints, post: PostOptions
) -> dict[str, dict[str, Any]]:
    params = {
        nl: dict(values)
        for nl, values in scf.params().items()
        if nl in ("control", "system", "electrons")
    }
    control = {k: v for k, v in params.get("control", {}).items() if k not in _SCF_ONLY_CONTROL}
    control["calculation"] = calculation
    # pw.x tells which k-point it works on only then (M6 WP10)
    control.setdefault("verbosity", "high")
    params["control"] = control
    system = params.setdefault("system", {})
    wanted = post.nbnd if post.nbnd is not None else bands_with_empty(scf)
    existing = system.get("nbnd")
    system["nbnd"] = max(wanted, existing) if isinstance(existing, int) else wanted
    # empty states as accurate as occupied ones (pw.x converges them loosely otherwise)
    params.setdefault("electrons", {})["diago_full_acc"] = True
    if str(system.get("occupations", "")).startswith("tetrahedra") and not isinstance(
        kpoints, KMesh
    ):
        system["occupations"] = "smearing"  # tetrahedra need a mesh (kpoints.tetrahedra_mesh)
        system.setdefault("smearing", "mv")
        system.setdefault("degauss", _sig3(DEFAULT_DEGAUSS_EV / RY_EV))
    return params


def build_bands(scf: PwCalculation, path: KList, post: PostOptions | None = None) -> PwCalculation:
    """The pw.x ``bands`` run along ``path`` (a ``crystal_b`` k-path) after ``scf``.

    Same structure, pseudopotentials, cutoffs, functional and spin as the SCF; more bands."""
    if not path.path:
        raise OptionsError("A band structure needs a k-path (K_POINTS crystal_b), not a k-list.")
    params = _non_scf(scf, "bands", path, post or PostOptions())
    return dataclasses.replace(scf, kpoints=path, parameters=params)


def build_nscf(scf: PwCalculation, post: PostOptions | None = None) -> PwCalculation:
    """The pw.x ``nscf`` run for DOS and PDOS after ``scf``: a denser mesh (twice the SCF's along
    the periodic directions, or ``post.nscf_kspacing``) and, by default, the optimized
    tetrahedron method, which needs no smearing width."""
    post = post or PostOptions()
    structure = scf.structure
    kpoints: KPoints
    if post.nscf_kspacing is not None:
        kpoints = KMesh(mesh_from_spacing(structure.cell, post.nscf_kspacing, structure.pbc))
    elif isinstance(scf.kpoints, KMesh):
        mesh = tuple(
            2 * n if p else n for n, p in zip(scf.kpoints.mesh, structure.pbc, strict=True)
        )
        kpoints = KMesh((mesh[0], mesh[1], mesh[2]))
    else:
        kpoints = scf.kpoints
    params = _non_scf(scf, "nscf", kpoints, post)
    system = params["system"]
    if post.nscf_occupations == "tetrahedra_opt" and isinstance(kpoints, KMesh):
        system["occupations"] = "tetrahedra_opt"
        system.pop("smearing", None)
        system.pop("degauss", None)
    elif system.get("occupations") != "smearing":
        system["occupations"] = "smearing"
        system["smearing"] = "mv"
        system.setdefault("degauss", _sig3(DEFAULT_DEGAUSS_EV / RY_EV))
    return dataclasses.replace(scf, kpoints=kpoints, parameters=params)


def build_bands_at(scf: PwCalculation, kpoints: KList, nbnd: int) -> PwCalculation:
    """A pw.x ``bands`` run at the explicit points ``kpoints`` (no path: eigenvalues only) with
    ``nbnd`` bands, after ``scf``."""
    params = _non_scf(scf, "bands", kpoints, PostOptions(nbnd=nbnd))
    return dataclasses.replace(scf, kpoints=kpoints, parameters=params)


def build_optics_nscf(scf: PwCalculation, kpoints: KMesh, nbnd: int) -> PwCalculation:
    """The pw.x ``nscf`` run behind epsilon.x: the automatic mesh with every point (``nosym``,
    ``noinv``) and ``nbnd`` bands."""
    params = _non_scf(scf, "nscf", kpoints, PostOptions(nbnd=nbnd))
    system = params["system"]
    system["nbnd"] = max(nbnd, int(system.get("nbnd", 0)))
    system["nosym"] = True
    system["noinv"] = True
    return dataclasses.replace(scf, kpoints=kpoints, parameters=params)


#: smearing of the spin-polarized run behind Yambo (eV): only finds the Fermi level in the gap
GW_DEGAUSS_EV = 0.05


def build_gw_nscf(scf: PwCalculation, kpoints: KMesh, nbnd: int) -> PwCalculation:
    """The pw.x ``nscf`` run behind Yambo: the irreducible points of ``kpoints``, ``nbnd`` bands
    and no fractional translations (p2y refuses them)."""
    params = _non_scf(scf, "nscf", kpoints, PostOptions(nbnd=nbnd))
    system = params["system"]
    system["force_symmorphic"] = True
    if str(system.get("occupations", "")).startswith("tetrahedra"):
        system["occupations"] = "fixed"  # GW runs are for insulators (gw.metal)
    if int(system.get("nspin", 1) or 1) == 2:
        # p2y aborts on the two Fermi energies of a fixed magnetization, and pw.x wants one with
        # fixed occupations: with a narrow smearing the filled bands stay the same
        system.pop("tot_magnetization", None)
        system.update(
            occupations="smearing", smearing="gaussian", degauss=_sig3(GW_DEGAUSS_EV / RY_EV)
        )
    return dataclasses.replace(scf, kpoints=kpoints, parameters=params)


def build_wannier_nscf(scf: PwCalculation, kpoints: KList, nbnd: int, exact: bool) -> PwCalculation:
    """The pw.x ``nscf`` run behind Wannier90: the explicit full uniform mesh ``kpoints``
    without symmetry (pw2wannier90 needs every k-point of the mesh, in Wannier90's order) and
    ``nbnd`` bands (``exact``: exactly that many, for isolated bands)."""
    params = _non_scf(scf, "nscf", kpoints, PostOptions(nbnd=nbnd))
    system = params["system"]
    if exact:
        system["nbnd"] = nbnd
    system["nosym"] = True
    system["noinv"] = True
    return dataclasses.replace(scf, kpoints=kpoints, parameters=params)


def same_kpoints(a: KPoints, b: KPoints) -> bool:
    """Equal k-point specifications (KList compares by value here)."""
    if isinstance(a, KList) and isinstance(b, KList):
        return (
            a.units == b.units
            and a.path == b.path
            and np.array_equal(a.kpts, b.kpts)
            and np.array_equal(a.weights, b.weights)
        )
    return a == b


def spacing_for_mesh(structure: Structure, mesh: tuple[int, int, int]) -> float | None:
    """A k-spacing (Å⁻¹, 3 decimals) that gives exactly ``mesh`` for this structure, or None.

    Each periodic direction allows spacings in [2π|b|/n, 2π|b|/(n−1)); a hand-made anisotropic
    mesh may have no common value. Non-periodic directions must be 1.
    """
    lengths = 2 * math.pi * reciprocal_lengths(structure.cell)
    lo, hi = 0.0, math.inf
    for length, n, periodic in zip(lengths, mesh, structure.pbc, strict=True):
        if not periodic:
            if n != 1:
                return None
            continue
        lo = max(lo, float(length) / n)
        if n > 1:
            hi = min(hi, float(length) / (n - 1))
    if lo == 0.0:  # nothing periodic
        return None
    for scale in (10, 20, 100, 1000):  # the roundest value that works: 0.3 before 0.291
        candidate = math.ceil(lo * scale - 1e-9) / scale
        for value in (candidate, candidate + 1 / scale):
            if value < hi and mesh_from_spacing(structure.cell, value, structure.pbc) == mesh:
                return round(value, 3)
    return None


def _from_qe(written: Any, to_qe: float) -> float | None:
    """The roundest value in PWGui units that ``build_pw`` writes as ``written`` (QE units):
    dt = 41.3 (Ry time) is 2 fs, not 1.998 fs. None if none does (an override keeps it)."""
    if isinstance(written, bool) or not isinstance(written, int | float) or written == 0:
        return None
    exact = float(written) * to_qe
    for digits in range(1, 8):
        value = float(f"{exact:.{digits}g}")
        if _sig3(value / to_qe) == float(written):
            return value
    return None


def _explicit_value(written: Any, level_value: float, to_qe: float) -> float | None:
    """A threshold in PWGui units, or None when it is the level's (or cannot round-trip)."""
    if written == _sig3(level_value / to_qe):
        return None
    return _from_qe(written, to_qe)


def _literal(value: Any, allowed: Any, default: Any) -> Any:
    return value if value in get_args(allowed) else default


def _same_value(a: Any, b: Any, type_: str | None) -> bool:
    """Equal as written to pw.in (40 and 40.0 are the same REAL)."""
    if a is None or b is None:
        return a is b
    try:
        return format_value(a, type_) == format_value(b, type_)
    except TypeError:
        return bool(a == b)


def _guess(calc: PwCalculation, precision: PrecisionName) -> CalcOptions:
    """Structured options for ``calc`` at one precision level; values the level already gives
    stay None. Whatever this misses, :func:`options_from` turns into overrides."""
    p = calc.params()
    control, system, electrons = p.get("control", {}), p.get("system", {}), p.get("electrons", {})
    ions, cell = p.get("ions", {}), p.get("cell", {})
    structure = calc.structure
    base = CalcOptions(precision=precision)
    level = base.level
    by_kind = pseudos_by_kind(structure, calc.pseudos)
    present = {k: by_kind[k] for k in structure.species if k in by_kind}

    calculation = _literal(control.get("calculation", "scf"), Calculation, "scf")
    options = dataclasses.replace(
        base,
        calculation=calculation,
        title=str(control.get("title", "")),
        prefix=str(control.get("prefix", DEFAULT_PREFIX)),
        functional=system.get("input_dft") or None,
        occupations=_literal(system.get("occupations", "fixed"), Occupations, "smearing"),
        smearing=_literal(
            system.get("smearing", "gaussian"), Literal["mv", "gaussian", "mp", "fd"], "mv"
        ),
        vdw=system.get("vdw_corr") or None,
        charge=float(system.get("tot_charge", 0.0) or 0.0),
        hubbard=calc.hubbard,
    )
    degauss = _from_qe(system.get("degauss"), RY_EV)
    if degauss is not None:
        options = dataclasses.replace(options, degauss_ev=degauss)
    # "auto" when it gives the same answer; the placement itself is left to with_leftovers
    lower = {k.lower(): v for k, v in control.items()}
    has_dipole = lower.get("tefield") is True and lower.get("dipfield") is True
    if has_dipole != dipole_wanted(structure, options):
        options = dataclasses.replace(options, dipole_correction="on" if has_dipole else "off")

    # cutoffs: None while the level gives the same numbers
    wfc, rho = system.get("ecutwfc"), system.get("ecutrho")
    level_wfc, _level_rho, _ = cutoffs(present, options)
    if isinstance(wfc, int | float) and float(wfc) != level_wfc:
        options = dataclasses.replace(options, ecutwfc_ry=float(wfc))
    if isinstance(rho, int | float) and float(rho) != cutoffs(present, options)[1]:
        options = dataclasses.replace(options, ecutrho_ry=float(rho))

    if not same_kpoints(kpoints_for(structure, options), calc.kpoints):
        spacing = None
        if isinstance(calc.kpoints, KMesh) and calc.kpoints.shift == (0, 0, 0):
            spacing = spacing_for_mesh(structure, calc.kpoints.mesh)
        if spacing is not None:
            options = dataclasses.replace(options, kspacing=spacing)
        else:
            options = dataclasses.replace(options, kpoints=calc.kpoints)

    if system.get("noncolin"):
        spin: Spin = "soc" if system.get("lspinorb") else "noncollinear"
    else:
        spin = "collinear" if system.get("nspin") == 2 else "none"
    moments = bool(starting_magnetization(structure, by_kind))
    if spin == ("collinear" if moments else "none"):
        spin = "auto"
    options = dataclasses.replace(options, spin=spin)

    scf = ScfOptions(
        mixing_beta=float(electrons.get("mixing_beta", QE_DEFAULTS["mixing_beta"])),
        mixing_mode=_literal(
            electrons.get("mixing_mode", "plain"), Literal["plain", "TF", "local-TF"], "plain"
        ),
        max_steps=int(electrons.get("electron_maxstep", QE_DEFAULTS["electron_maxstep"])),
        diagonalization=_literal(
            electrons.get("diagonalization", "david"),
            Literal["david", "ppcg", "paro", "cg", "rmm-davidson"],
            "david",
        ),
    )
    conv = electrons.get("conv_thr")
    level_conv = float(f"{level.conv_thr_ry_per_atom * structure.nat:.1g}")
    if conv != level_conv:
        scf = dataclasses.replace(scf, conv_thr_ev=_from_qe(conv, RY_EV))
    options = dataclasses.replace(options, scf=scf)

    if calculation in RELAX_CALCULATIONS:
        relax = RelaxOptions(
            algorithm=_literal(
                ions.get("ion_dynamics", "bfgs"), Literal["bfgs", "fire", "damp"], "bfgs"
            ),
            cell=_literal(cell.get("cell_dofree", "all"), CellFreedom, "all"),
            max_steps=int(control.get("nstep", QE_DEFAULTS["nstep_relax"])),
        )
        press = _from_qe(cell.get("press"), 0.1)  # kbar → GPa
        if press is not None:
            relax = dataclasses.replace(relax, press_gpa=press)
        fmax = _explicit_value(control.get("forc_conv_thr"), level.fmax_ev_ang, RY_BOHR_TO_EV_ANG)
        energy = _explicit_value(
            control.get("etot_conv_thr"), level.energy_ev_per_atom * structure.nat, RY_EV
        )
        relax = dataclasses.replace(relax, fmax_ev_ang=fmax, energy_ev=energy)
        options = dataclasses.replace(options, relax=relax)
    elif calculation in MD_CALCULATIONS:
        md = MdOptions(
            steps=int(control.get("nstep", MdOptions().steps)),
            thermostat=_literal(
                ions.get("ion_temperature", "not_controlled"),
                Thermostat,
                "not_controlled",
            ),
            temperature_k=float(ions.get("tempw", MdOptions().temperature_k)),
        )
        dt = _from_qe(control.get("dt"), RY_TIME_FS)
        if dt is not None:
            md = dataclasses.replace(md, dt_fs=dt)
        if md.thermostat in COUPLED_THERMOSTATS:
            steps = int(ions.get("nraise", 1))
            if steps != max(1, round(md.coupling_fs / md.dt_fs)):
                md = dataclasses.replace(md, coupling_fs=steps * md.dt_fs)
        options = dataclasses.replace(options, md=md)
        if calculation in CELL_CALCULATIONS:
            cell_free = _literal(cell.get("cell_dofree", "all"), CellFreedom, "all")
            press = _from_qe(cell.get("press"), 0.1)
            options = dataclasses.replace(
                options, relax=RelaxOptions(cell=cell_free, press_gpa=press or 0.0)
            )
    return options


def with_leftovers(calc: PwCalculation, options: CalcOptions) -> CalcOptions:
    """``options`` plus the overrides and per-kind arrays that make ``build_pw`` give ``calc``'s
    parameters (added to the ones ``options`` already has). The setup dialog uses it when its
    fields cannot show a value exactly."""
    built = build_pw(calc.structure, calc.pseudos, options, qe_version=calc.qe_version)
    want, got = calc.params(), built.params()
    schema = calc.schema
    overrides: dict[str, dict[str, Any]] = {
        namelist.lower(): {name.lower(): value for name, value in values.items()}
        for namelist, values in options.overrides.items()
    }
    for namelist in sorted(set(want) | set(got)):
        w, g = want.get(namelist, {}), got.get(namelist, {})
        for name in sorted(set(w) | set(g)):
            if is_managed(name):
                continue
            var = schema.find(name.split("(", 1)[0], namelist)
            if not _same_value(w.get(name), g.get(name), var.type if var else None):
                overrides.setdefault(namelist, {})[name] = w.get(name)
    per_kind = {array: dict(values) for array, values in options.per_kind.items()}
    for array in sorted(set(calc.per_kind) | set(built.per_kind)):
        w_values = dict(calc.per_kind.get(array, {}))
        if w_values != dict(built.per_kind.get(array, {})):
            per_kind[array] = w_values
    return dataclasses.replace(options, overrides=overrides, per_kind=per_kind)


def _explicit(options: CalcOptions) -> int:
    """How much of ``options`` is not the precision level's (to pick the closest level)."""
    fields = (
        options.ecutwfc_ry,
        options.ecutrho_ry,
        options.kspacing,
        options.kpoints,
        options.scf.conv_thr_ev,
        options.relax.fmax_ev_ang,
        options.relax.energy_ev,
    )
    n_overrides = sum(len(v) for v in options.overrides.values()) + len(options.per_kind)
    return sum(f is not None for f in fields) + 2 * n_overrides


def options_from(calc: PwCalculation) -> tuple[CalcOptions, list[str]]:
    """The options that rebuild ``calc``, and notes on what they cannot carry over.

    ``build_pw(calc.structure, calc.pseudos, options, qe_version=calc.qe_version)`` writes the
    same pw.in as ``calc`` (``pseudo_dir`` aside, which is a run setting) when the notes are
    empty. The precision level is the one that leaves the fewest explicit values; settings the
    options have no field for become ``overrides`` (Expert) and ``per_kind`` arrays.
    """
    best: CalcOptions | None = None
    for precision in ("normal", "high", "low", "accurate"):
        candidate = with_leftovers(calc, _guess(calc, precision))
        if best is None or _explicit(candidate) < _explicit(best):
            best = candidate
    assert best is not None
    rebuilt = build_pw(calc.structure, calc.pseudos, best, qe_version=calc.qe_version)
    notes: list[str] = []
    if not same_kpoints(rebuilt.kpoints, calc.kpoints):
        notes.append("The k-points could not be carried over.")
    if rebuilt.hubbard != calc.hubbard:
        notes.append("The Hubbard corrections could not be carried over.")
    if dict(rebuilt.pseudos) != dict(calc.pseudos):
        notes.append("Some pseudopotentials could not be carried over.")
    return best, notes


def irreducible_kpoints(calc: PwCalculation) -> int:
    """Number of k-points pw.x will use (irreducible wedge, via spglib), ×2 for nspin=2."""
    kpts = calc.kpoints
    if isinstance(kpts, KGamma):
        n = 1
    elif isinstance(kpts, KMesh):
        import spglib

        from pwgui.core.structure.symmetry import _spglib_cell  # kinds/moments lower symmetry

        cell, _ = _spglib_cell(calc.structure)
        mapping, _grid = spglib.get_ir_reciprocal_mesh(
            list(kpts.mesh), cell, is_shift=list(kpts.shift)
        )
        n = len(set(int(i) for i in mapping))
    else:
        n = len(kpts.weights)
    return 2 * n if calc.get("system", "nspin") == 2 else n


def suggest_resources(calc: PwCalculation, cores: int) -> RunSpec:
    """MPI processes and k-point pools for ``cores``: the largest number of pools that divides
    the process count and is at most the number of k-points (pools are the cheapest
    parallelization in pw.x while each pool still has a whole k-point)."""
    cores = max(1, int(cores))
    nks = irreducible_kpoints(calc)
    npool = max(d for d in range(1, cores + 1) if cores % d == 0 and d <= nks)
    return RunSpec(nprocs=cores, npool=npool if npool > 1 else None)


__all__ = [
    "CALCULATIONS",
    "DEFAULT_DEGAUSS_EV",
    "DEFAULT_DOS_STEP_EV",
    "DIPOLE_MODES",
    "PRECISION_LEVELS",
    "SCAN_PARAMETERS",
    "STUDY_KINDS",
    "CalcOptions",
    "MdOptions",
    "NebOptions",
    "OptionsError",
    "PostOptions",
    "PrecisionLevel",
    "RelaxOptions",
    "ScanOptions",
    "ScanParameter",
    "ScfOptions",
    "StudyKind",
    "bands_with_empty",
    "build_bands",
    "build_bands_at",
    "build_nscf",
    "build_optics_nscf",
    "build_pw",
    "build_wannier_nscf",
    "cutoffs",
    "dipole_wanted",
    "irreducible_kpoints",
    "kpoints_for",
    "occupied_bands",
    "options_from",
    "prefer_norm_conserving",
    "pseudo_functional",
    "same_kpoints",
    "spacing_for_mesh",
    "suggest_resources",
    "with_leftovers",
]
