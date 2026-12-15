# SPDX-License-Identifier: GPL-3.0-or-later
"""Calculation options and smart defaults: one model for the GUI, the CLI and (M2) workflows.

:class:`CalcOptions` says *what* to compute, in PWGui's units (eV, Å, fs, GPa); :func:`build_pw`
turns it into a :class:`~pwgui.core.qe.pw_input.PwCalculation` in QE's units (Ry, bohr, Ry atomic
time, kbar). Only values that differ from pw.x's defaults are written, so inputs stay short.
Converted values are rounded to 3 significant figures: 0.136 eV of smearing is written as
``degauss = 0.01``.

The precision level (MedeA style) scales cutoffs, k-spacing and convergence thresholds together;
explicit fields win over it, and ``overrides`` (the Expert section, ``--set``) win over everything.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from pwgui.core.qe.kpoints import KGamma, KMesh, KPoints, mesh_from_spacing
from pwgui.core.qe.pseudos import PseudoInfo, suggested_cutoffs
from pwgui.core.qe.pw_input import (
    DEFAULT_OUTDIR,
    DEFAULT_PREFIX,
    HubbardSpec,
    PwCalculation,
    pseudos_by_kind,
    starting_magnetization,
)
from pwgui.core.qe.pw_rules import CELL_CALCULATIONS, hybrid_parent
from pwgui.core.run.local import RunSpec
from pwgui.core.structure.model import Structure
from pwgui.errors import PwguiError
from pwgui.units import RY_BOHR_TO_EV_ANG, RY_EV, RY_TIME_FS

Calculation = Literal["scf", "relax", "vc-relax", "md", "vc-md"]
PrecisionName = Literal["low", "normal", "high", "accurate"]
Spin = Literal["auto", "none", "collinear", "noncollinear", "soc"]
Occupations = Literal["smearing", "fixed", "tetrahedra_opt"]
CellFreedom = Literal["all", "ibrav", "shape", "volume", "2Dxy"]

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


@dataclass(frozen=True)
class MdOptions:
    """Molecular dynamics (md, vc-md)."""

    dt_fs: float = 1.0
    steps: int = 100
    thermostat: Literal["not_controlled", "svr", "berendsen", "andersen"] = "not_controlled"
    temperature_k: float = 300.0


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
    spin: Spin = "auto"  # auto: collinear when the structure has magnetic moments
    occupations: Occupations = "smearing"
    smearing: Literal["mv", "gaussian", "mp", "fd"] = "mv"
    degauss_ev: float = DEFAULT_DEGAUSS_EV
    vdw: str | None = None  # vdw_corr, e.g. "dft-d3"
    charge: float = 0.0
    hubbard: HubbardSpec | None = None
    scf: ScfOptions = field(default_factory=ScfOptions)
    relax: RelaxOptions = field(default_factory=RelaxOptions)
    md: MdOptions = field(default_factory=MdOptions)
    #: Expert settings, {namelist: {variable: value}} in QE units; they win over everything
    overrides: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)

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

    Suggestions × the precision factor, rounded up; ecutrho is raised to ≥ 4·ecutwfc after rounding.
    An explicit ``ecutwfc_ry`` without ``ecutrho_ry`` keeps the suggested dual. An explicit
    ``ecutrho_ry`` is kept as given, so validation can report one below 4·ecutwfc.
    """
    base = suggested_cutoffs(pseudos.values())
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
        params["ions"] = ions
        if calc in CELL_CALCULATIONS:
            params["cell"] = {"cell_dofree": options.relax.cell}

    for namelist, values in options.overrides.items():
        section = params.setdefault(namelist.lower(), {})
        for name, value in values.items():
            for key in [k for k in section if k.lower() == name.lower()]:
                del section[key]
            section[name] = value
    return PwCalculation(
        structure,
        by_kind,
        kpoints_for(structure, options),
        params,
        per_kind,
        hubbard=options.hubbard,
        qe_version=qe_version,
    )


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
    "PRECISION_LEVELS",
    "CalcOptions",
    "MdOptions",
    "OptionsError",
    "PrecisionLevel",
    "RelaxOptions",
    "ScfOptions",
    "build_pw",
    "cutoffs",
    "irreducible_kpoints",
    "kpoints_for",
    "prefer_norm_conserving",
    "pseudo_functional",
    "suggest_resources",
]
