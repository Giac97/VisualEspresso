# SPDX-License-Identifier: GPL-3.0-or-later
"""``pwgui`` command-line entry point.

The desktop application is started with ``pwgui-gui`` (or ``python -m pwgui.gui``), so this module
stays GUI-free. Each subcommand is a thin wrapper over :mod:`pwgui.core` / :mod:`pwgui.config`.
"""

from __future__ import annotations

import argparse
import dataclasses
import shlex
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pwgui import __version__
from pwgui.config import ENV_PSEUDO_DIRS, KEYS, Config, default_config_path, default_runs_dir
from pwgui.core.qe.kpoints import effective_spacing, mesh_from_spacing
from pwgui.core.qe.schema.registry import PROGRAMS, lookup
from pwgui.core.qe.version import detect_qe_version
from pwgui.errors import PwguiError

if TYPE_CHECKING:  # imported lazily at run time, to keep `pwgui --help` fast
    from pwgui.core.project.store import CalculationRecord, Project, WorkflowRecord
    from pwgui.core.qe.options import CalcOptions, PostOptions, ScanOptions
    from pwgui.core.qe.pseudos import PseudoInfo, PseudoLibrary
    from pwgui.core.qe.pw_input import HubbardSpec, PwCalculation
    from pwgui.core.run.local import LocalJob, RunSpec
    from pwgui.core.run.workflow import WorkflowJob
    from pwgui.core.structure.model import Structure
    from pwgui.core.workflow.flow import Flow
    from pwgui.core.workflow.model import Workflow


def build_parser() -> argparse.ArgumentParser:
    from pwgui.core.qe import hp  # its defaults

    parser = argparse.ArgumentParser(
        prog="pwgui",
        description="PWGui command-line tools for Quantum ESPRESSO.",
        epilog="Start the desktop application with 'pwgui-gui'.",
    )
    parser.add_argument("--version", action="version", version=f"pwgui {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    config = sub.add_parser("config", help="show or change the configuration")
    csub = config.add_subparsers(dest="action", metavar="ACTION", required=True)
    csub.add_parser("show", help="print the effective configuration (file + environment)")
    csub.add_parser("path", help="print the configuration file path")
    csub.add_parser("keys", help="list the configuration keys with their meaning")
    get = csub.add_parser("get", help="print one value")
    get.add_argument("key", choices=list(KEYS), metavar="KEY")
    set_ = csub.add_parser("set", help="set one value in the configuration file")
    set_.add_argument("key", choices=list(KEYS), metavar="KEY")
    set_.add_argument("value", help="new value; an empty string resets it")

    doc = sub.add_parser("doc", help="show the documentation of a QE input variable")
    doc.add_argument("variable", help="variable name, e.g. ecutrho or celldm(1)")
    doc.add_argument("--program", choices=PROGRAMS, default="pw", help="QE program (default pw)")
    doc.add_argument("--qe-version", help="QE version of the schema (default: newest bundled)")

    info = sub.add_parser("info", help="summarize a structure file (cell, kinds, symmetry, k-mesh)")
    info.add_argument("structure", type=Path, help="CIF, POSCAR, extXYZ, pw.x input, …")
    info.add_argument("--format", help="file format (ASE name), if not guessed from the name")
    info.add_argument(
        "--kspacing",
        type=float,
        default=0.2,
        help="k-spacing in 1/Å including 2π, like VASP KSPACING (default 0.2)",
    )
    info.add_argument("--vacuum", type=float, help="box cell-less molecules with this vacuum (Å)")

    one_structure = argparse.ArgumentParser(add_help=False)
    one_structure.add_argument(
        "structure", type=Path, help="structure file (CIF, POSCAR, xyz, pw.in, …)"
    )
    calc_options = argparse.ArgumentParser(add_help=False)
    calc_options.add_argument("--format", help="file format if it cannot be guessed (ASE name)")
    calc_options.add_argument(
        "--vacuum", type=float, help="box molecules without a cell with this vacuum (Å)"
    )
    calc_options.add_argument(
        "--pseudo",
        action="append",
        default=[],
        metavar="EL=FILE",
        help="pseudopotential for an element: file name in the library, md5 or path (repeatable)",
    )
    calc_options.add_argument(
        "--functional",
        default="PBE",
        help="functional of the pseudopotentials to prefer (default PBE)",
    )
    calc_options.add_argument(
        "--family",
        metavar="FAMILY",
        help="follow this pseudopotential family: its files first, its tested cutoffs, e.g. "
        "sssp-1.3-pbe-efficiency (see `pwgui pseudo families`). Default: the first family "
        "whose files the library holds for every element; 'none' turns that off",
    )
    calc_options.add_argument(
        "--xc",
        metavar="INPUT_DFT",
        help="exchange-correlation override, e.g. pbe0 or hse (pw.x input_dft); hybrids prefer "
        "norm-conserving pseudopotentials of their parent functional",
    )
    calc_options.add_argument(
        "--calc",
        dest="calculation",
        choices=["scf", "relax", "vc-relax", "md", "vc-md"],
        default="scf",
        help="calculation type (scf)",
    )
    calc_options.add_argument(
        "--precision",
        choices=["low", "normal", "high", "accurate"],
        default="normal",
        help="sets cutoffs, k-spacing and thresholds together (normal)",
    )
    calc_options.add_argument(
        "--kspacing", type=float, help="k-spacing in 1/Å incl. 2π (default: from precision)"
    )
    calc_options.add_argument(
        "--spin",
        choices=["auto", "none", "collinear", "noncollinear", "soc"],
        default="auto",
        help="auto: spin-polarized when the structure has magnetic moments",
    )
    calc_options.add_argument(
        "--insulator", action="store_true", help="fixed occupations instead of smearing"
    )
    calc_options.add_argument(
        "--dipole-correction",
        choices=["auto", "on", "off"],
        default="auto",
        help="slabs: auto turns it on for a work function or when the two surfaces differ",
    )
    calc_options.add_argument(
        "--fmax", type=float, help="relaxation: max force in eV/Å (default: from precision)"
    )
    calc_options.add_argument(
        "--cell",
        choices=["all", "ibrav", "shape", "volume", "2Dxy"],
        default="all",
        help="vc-relax: cell degrees of freedom (all)",
    )
    calc_options.add_argument(
        "--press", type=float, default=0.0, help="vc-relax, vc-md: target pressure in GPa (0)"
    )
    calc_options.add_argument(
        "--md-steps", type=int, default=100, metavar="N", help="md, vc-md: time steps (100)"
    )
    calc_options.add_argument(
        "--md-dt", type=float, default=1.0, metavar="FS", help="md, vc-md: time step in fs (1)"
    )
    calc_options.add_argument(
        "--md-temperature", type=float, default=300.0, metavar="K", help="md, vc-md: in K (300)"
    )
    calc_options.add_argument(
        "--md-thermostat",
        choices=["initial", "svr", "berendsen", "andersen", "rescaling", "not_controlled"],
        help="initial: velocities at the temperature, then constant energy (the default); svr: "
        "canonical sampling (md only); rescaling: for vc-md; not_controlled: from rest",
    )
    calc_options.add_argument(
        "--md-coupling",
        type=float,
        default=100.0,
        metavar="FS",
        help="the thermostat's time in fs (100)",
    )
    calc_options.add_argument(
        "--hubbard",
        metavar="LIST",
        help="DFT+U: comma-separated KIND-MANIFOLD=U in eV, e.g. Fe1-3d=4.3,Fe2-3d=4.3; with "
        "--properties hubbard, U = 0 computes U from the plain functional",
    )
    calc_options.add_argument(
        "--hubbard-projector",
        choices=["ortho-atomic", "atomic", "norm-atomic", "wf", "pseudo"],
        default="ortho-atomic",
        help="DFT+U projectors (ortho-atomic)",
    )
    calc_options.add_argument(
        "--set",
        dest="settings",
        action="append",
        default=[],
        metavar="NS.VAR=VALUE",
        help="set a variable, e.g. system.ecutwfc=50 or starting_magnetization(Fe1)=0.5",
    )

    properties = argparse.ArgumentParser(add_help=False)
    properties.add_argument(
        "--properties",
        metavar="LIST",
        help="also compute these, as a workflow after the SCF or relaxation: comma-separated "
        "bands, dos, pdos, density, spin, elf, workfunction, hubbard (U of the --hubbard "
        "manifolds by linear response, hp.x), wannier (Wannier90, SCDM projections), "
        "optics (epsilon.x: ε(ω) of a solid, norm-conserving pseudopotentials only), "
        "tddfpt (absorption of a molecule, turbo_lanczos.x), eels (loss function at --eels-q), "
        "bader (Bader charges per atom), transport (BoltzTraP2: S, σ/τ, κe/τ), "
        "fermi_surface (IFermi; see 'pwgui fermi'), "
        "phonons (ph.x: dispersion, DOS, harmonic free energy), "
        "vibrations (of a molecule: ph.x at Γ, infrared intensities), "
        "gw (Yambo G0W0: quasiparticle gap and bands, norm-conserving pseudopotentials only), "
        "bse (Yambo: absorption with excitons, after the same GW run), "
        "mobility (EPW: phonon-limited electron and hole mobilities of a semiconductor), "
        "superconductivity (EPW: coupling, Tc and gap of a metal), "
        "solvation (Environ: energy of a molecule or slab in an implicit solvent, work function)",
    )
    properties.add_argument(
        "--gw-kspacing",
        type=float,
        default=0.4,
        metavar="D",
        help="gw: spacing of the k-mesh in 1/Å incl. 2π (0.4)",
    )
    properties.add_argument(
        "--gw-bands",
        type=int,
        metavar="N",
        help="gw: bands in the screening and the self-energy (free-electron states up to 80 eV)",
    )
    properties.add_argument(
        "--gw-block",
        type=float,
        default=6.0,
        metavar="RY",
        help="gw: size of the dielectric matrix (6)",
    )
    properties.add_argument(
        "--gw-range",
        type=int,
        nargs=2,
        default=(4, 4),
        metavar=("V", "C"),
        help="gw: valence and conduction bands to correct, of each spin (4 4)",
    )
    properties.add_argument(
        "--mobility-carriers",
        choices=("both", "electrons", "holes"),
        default="both",
        help="mobility: carriers to compute (both)",
    )
    properties.add_argument(
        "--mobility-temperatures",
        type=_temperatures,
        default=(300.0,),
        metavar="T,T,…",
        help="mobility: temperatures in K (300), also as ranges 100:500:50",
    )
    properties.add_argument(
        "--mobility-fine-kspacing",
        type=float,
        default=0.05,
        metavar="D",
        help="mobility: spacing of the interpolated k- and q-mesh in 1/Å incl. 2π (0.05); the "
        "coarse meshes are --phonon-qspacing and --wannier-kspacing",
    )
    properties.add_argument(
        "--mobility-window",
        type=float,
        default=0.3,
        metavar="EV",
        help="mobility: states this close to the band edge are included (0.3)",
    )
    properties.add_argument(
        "--mobility-concentration",
        type=float,
        metavar="N",
        help="mobility: carriers per cm³ (1e13), per cm² for a slab (1e10)",
    )
    properties.add_argument(
        "--mobility-hall",
        choices=("x", "y", "z"),
        default="",
        help="mobility: also the Hall factor and mobility in a magnetic field along this axis",
    )
    properties.add_argument(
        "--mobility-impurities",
        type=float,
        default=0.0,
        metavar="N",
        help="mobility: ionized impurities per cm³ that scatter the carriers too (0)",
    )
    properties.add_argument(
        "--mobility-impurity-charge",
        type=float,
        default=1.0,
        metavar="E",
        help="mobility: charge of an ionized impurity (1)",
    )
    properties.add_argument(
        "--supercond-muc",
        type=float,
        default=0.1,
        metavar="MU",
        help="superconductivity: Coulomb pseudopotential μ* (0.1; usually 0.1 to 0.16)",
    )
    properties.add_argument(
        "--supercond-gap",
        choices=("isotropic", "anisotropic", "none"),
        default="isotropic",
        help="superconductivity: Eliashberg equations for the gap (isotropic); anisotropic ones "
        "give it on the Fermi surface and take much longer",
    )
    properties.add_argument(
        "--supercond-temperatures",
        type=_temperatures,
        default=(),
        metavar="T,T,…",
        help="superconductivity: temperatures of the gap in K, also as ranges 1:8:1 (chosen from "
        "Tc)",
    )
    properties.add_argument(
        "--supercond-fine-kspacing",
        type=float,
        default=0.15,
        metavar="D",
        help="superconductivity: spacing of the interpolated k-mesh in 1/Å incl. 2π (0.15); the "
        "coarse meshes are --phonon-qspacing and --wannier-kspacing",
    )
    properties.add_argument(
        "--supercond-fine-qspacing",
        type=float,
        default=0.3,
        metavar="D",
        help="superconductivity: spacing of the interpolated q-mesh in 1/Å incl. 2π (0.3)",
    )
    properties.add_argument(
        "--supercond-smearing",
        type=float,
        default=0.1,
        metavar="EV",
        help="superconductivity: smearing of the electrons at the Fermi level (0.1)",
    )
    properties.add_argument(
        "--supercond-window",
        type=float,
        default=0.4,
        metavar="EV",
        help="superconductivity: states this close to the Fermi level are included (0.4)",
    )
    properties.add_argument(
        "--bse-range",
        type=int,
        nargs=2,
        default=(3, 3),
        metavar=("V", "C"),
        help="bse: valence and conduction bands of the electron-hole pairs, of each spin (3 3)",
    )
    properties.add_argument(
        "--bse-solver",
        choices=("diagonalization", "haydock"),
        default="diagonalization",
        help="bse: haydock needs less memory but lists no excitons",
    )
    properties.add_argument(
        "--bse-wmax", type=float, default=10.0, metavar="EV", help="bse: highest energy (10)"
    )
    properties.add_argument(
        "--bse-broadening", type=float, default=0.1, metavar="EV", help="bse: broadening (0.1)"
    )
    properties.add_argument(
        "--gw-check",
        action="store_true",
        help="gw: also run with 50 and 75 %% of the bands and of the matrix size, to see how "
        "converged the gap is",
    )
    properties.add_argument(
        "--phonon-qspacing",
        type=float,
        default=0.5,
        metavar="D",
        help="phonons: spacing of ph.x's q-mesh in 1/Å incl. 2π (0.5)",
    )
    properties.add_argument(
        "--phonon-mixing",
        type=float,
        metavar="BETA",
        help="phonons: ph.x's mixing alpha_mix(1) (0.7); lower it when ph.x does not converge",
    )
    properties.add_argument(
        "--phonon-tr2",
        type=float,
        default=1e-14,
        metavar="THR",
        help="phonons: ph.x's self-consistency threshold tr2_ph (1e-14)",
    )
    properties.add_argument(
        "--phonon-asr",
        choices=["crystal", "simple", "no"],
        default="crystal",
        help="phonons: acoustic sum rule (crystal)",
    )
    properties.add_argument(
        "--optics-kspacing",
        type=float,
        default=0.25,
        metavar="D",
        help="optics: spacing of the full uniform k-mesh in 1/Å incl. 2π (0.25)",
    )
    properties.add_argument(
        "--optics-wmax", type=float, default=20.0, metavar="EV", help="optics: highest energy (20)"
    )
    properties.add_argument(
        "--optics-smear", type=float, default=0.1, metavar="EV", help="optics: broadening (0.1)"
    )
    properties.add_argument(
        "--transport-temperatures",
        type=_temperatures,
        default=(300.0, 500.0, 700.0),
        metavar="T,T,…",
        help="transport: temperatures in K (300,500,700), also as ranges 100:900:100",
    )
    properties.add_argument(
        "--transport-kspacing",
        type=float,
        default=0.25,
        metavar="D",
        help="transport: k-spacing of the dense nscf mesh in 1/Å incl. 2π (0.25)",
    )
    properties.add_argument(
        "--fermi-kspacing",
        type=float,
        default=0.15,
        metavar="D",
        help="fermi_surface: k-spacing of the dense nscf mesh in 1/Å incl. 2π (0.15)",
    )
    properties.add_argument(
        "--eels-q",
        type=float,
        nargs=3,
        default=(0.5, 0.0, 0.0),
        metavar=("QX", "QY", "QZ"),
        help="eels: momentum transfer in 2π/a, Cartesian (0.5 0 0)",
    )
    properties.add_argument(
        "--tddfpt-iterations",
        type=int,
        default=500,
        metavar="N",
        help="tddfpt, eels: Lanczos iterations (500)",
    )
    properties.add_argument(
        "--tddfpt-wmax",
        type=float,
        default=30.0,
        metavar="EV",
        help="tddfpt, eels: top energy (30)",
    )
    properties.add_argument(
        "--solvent-model",
        choices=["auto", "sccs", "sscs"],
        default="auto",
        help="solvation: cavity from the density (sccs) or from soft spheres on the atoms (sscs, "
        "automatic for molecules)",
    )
    properties.add_argument(
        "--solvent-permittivity",
        type=float,
        default=78.3,
        metavar="EPS",
        help="solvation: static permittivity of the solvent (78.3, water)",
    )
    properties.add_argument(
        "--solvent-surface-tension",
        type=float,
        metavar="G",
        help="solvation: effective surface tension in dyn/cm (fitted to molecules in water; 0 for "
        "slabs and other solvents)",
    )
    properties.add_argument(
        "--solvent-pressure",
        type=float,
        metavar="GPA",
        help="solvation: effective pressure in GPa (as the surface tension)",
    )
    properties.add_argument(
        "--solvent-relax",
        action="store_true",
        help="solvation: relax the atoms in vacuum and in the solvent",
    )
    properties.add_argument(
        "--wannier-mode",
        choices=["auto", "isolated", "erfc", "projections"],
        default="auto",
        help="wannier: SCDM for isolated bands (insulators) or entangled bands, or explicit "
        "--wannier-projections (auto: isolated with fixed occupations, else erfc)",
    )
    properties.add_argument(
        "--wannier-num-wann",
        type=int,
        metavar="N",
        help="wannier: number of Wannier functions (default: the occupied bands, or the "
        "pseudopotentials' atomic wavefunctions for entangled bands)",
    )
    properties.add_argument(
        "--wannier-no-fit",
        action="store_true",
        help="wannier erfc: skip the projectability fit (projwfc.x) and use mu = E_F, sigma = 2 eV",
    )
    properties.add_argument(
        "--wannier-kspacing",
        type=float,
        default=0.4,
        metavar="D",
        help="wannier: spacing of the full uniform k-mesh in 1/Å incl. 2π (0.4)",
    )
    properties.add_argument(
        "--wannier-projections",
        metavar="LIST",
        help="wannier: projections in Wannier90 syntax, separated by ';' (Si:sp3; O:p)",
    )
    properties.add_argument(
        "--q-spacing",
        type=float,
        default=hp.DEFAULT_Q_SPACING,
        metavar="D",
        help=f"hubbard: hp.x q-point spacing in 1/Å incl. 2π ({hp.DEFAULT_Q_SPACING:g})",
    )
    properties.add_argument(
        "--conv-thr-chi",
        type=float,
        default=hp.DEFAULT_CONV_THR_CHI,
        metavar="X",
        help=f"hubbard: hp.x response threshold ({hp.DEFAULT_CONV_THR_CHI:g})",
    )
    properties.add_argument(
        "--flow",
        metavar="FLOW",
        help="run a custom workflow (a .json file, or a name `pwgui flow list` prints): its own "
        "settings win over the other options",
    )
    properties.add_argument(
        "--study",
        choices=["convergence", "eos", "elastic", "neb", "phonopy", "qha", "phono3py"],
        help="run a scan of the calculation instead: convergence (ecutwfc, and the k-point "
        "mesh; the dual too with --scan) prints the suggested values; eos (volumes around the "
        "structure, ions relaxed when symmetry leaves them free) prints the Birch-Murnaghan fit; "
        "elastic (strain patterns of the Laue class in the standard frame) prints Cij and moduli; "
        "neb (a transition state between the structure and --final, with neb.x) prints the barrier;"
        " phonopy (phonons from the forces in displaced supercells, for what ph.x cannot do: "
        "hybrids, meta-GGA) prints frequencies and the vibrational free energy; qha (the same "
        "phonons at the volumes of an equation of state) prints the thermal expansion; "
        "phono3py (random displacements in supercells) prints the lattice thermal conductivity, "
        "see also 'pwgui conductivity'",
    )
    properties.add_argument(
        "--final", type=Path, metavar="FILE", help="neb: structure at the other end of the path"
    )
    properties.add_argument(
        "--images", type=int, default=7, metavar="N", help="neb: images, both ends included (7)"
    )
    properties.add_argument(
        "--no-climbing", action="store_true", help="neb: no image climbs to the saddle point"
    )
    properties.add_argument(
        "--interpolation",
        choices=["idpp", "linear"],
        default="idpp",
        help="neb: first guess of the path (idpp keeps atoms apart)",
    )
    properties.add_argument(
        "--path-threshold",
        type=float,
        default=0.05,
        metavar="F",
        help="neb: largest force across the path at convergence, eV/Å (0.05)",
    )
    properties.add_argument(
        "--path-steps", type=int, default=100, metavar="N", help="neb: most path steps (100)"
    )
    properties.add_argument(
        "--keep-order",
        action="store_true",
        help="neb: pair the atoms of the two ends by their order, not by distance",
    )
    properties.add_argument(
        "--supercell",
        type=int,
        nargs=3,
        metavar=("A", "B", "C"),
        help="phonopy, qha, phono3py: repeats of the cell (default: see --supercell-width)",
    )
    properties.add_argument(
        "--supercell-width",
        type=float,
        default=10.0,
        metavar="L",
        help="phonopy, qha, phono3py: without --supercell, repeat the cell until this wide, Å (10)",
    )
    properties.add_argument(
        "--displacement",
        type=float,
        metavar="D",
        help="phonopy, qha: how far one atom is moved, Å (0.01); phono3py: every atom (0.03)",
    )
    properties.add_argument(
        "--displaced-runs",
        type=int,
        metavar="N",
        help="phono3py: number of supercells (default: its own estimate)",
    )
    properties.add_argument(
        "--strains",
        metavar="LIST",
        default="0.005,0.01",
        help="elastic: strain magnitudes, applied with both signs (0.005,0.01)",
    )
    properties.add_argument(
        "--volume-range",
        type=float,
        default=0.06,
        metavar="F",
        help="eos, qha: volumes V x (1 +/- F) (0.06)",
    )
    properties.add_argument(
        "--volume-points", type=int, default=7, metavar="N", help="eos, qha: number of volumes (7)"
    )
    properties.add_argument(
        "--scan",
        metavar="LIST",
        help="what a convergence study scans: comma-separated ecutwfc, ecutrho, kspacing "
        "(default ecutwfc,kspacing)",
    )

    inp = sub.add_parser(
        "input",
        parents=[one_structure, calc_options],
        help="build and validate a pw.x input for a structure",
    )
    inp.add_argument("-o", "--output", type=Path, help="write here instead of standard output")
    inp.add_argument("--force", action="store_true", help="write even if there are errors")

    export = sub.add_parser(
        "export",
        parents=[one_structure, calc_options, properties],
        help="write a portable input deck (pw.in, pseudos, run.sh); with --properties, every "
        "step of the workflow",
    )
    export.add_argument("dest", type=Path, help="deck directory (new or empty)")
    export.add_argument("--np", dest="nprocs", type=int, help="MPI processes for run.sh/job.slurm")
    export.add_argument("--nk", dest="npool", type=int, help="k-point pools (-nk)")
    export.add_argument("--threads", type=int, default=1, help="OpenMP threads per process (1)")
    export.add_argument(
        "--no-copy-pseudos", action="store_true", help="reference the pseudopotentials in place"
    )
    export.add_argument("--no-slurm", action="store_true", help="don't write job.slurm")
    export.add_argument("--overwrite", action="store_true", help="write into a non-empty directory")
    export.add_argument("--force", action="store_true", help="export even if there are errors")

    run = sub.add_parser(
        "run",
        parents=[one_structure, calc_options, properties],
        help="run pw.x locally for a structure and summarize; with --properties, a workflow",
    )
    run.add_argument(
        "workdir",
        type=Path,
        nargs="?",
        help="work directory (created if needed; not with --project)",
    )
    run.add_argument(
        "--project",
        type=Path,
        help="record the run in this project (created if needed); runs in its calcs/<id>/",
    )
    run.add_argument("--label", default="", help="calculation label in the project")
    run.add_argument("--np", dest="nprocs", type=int, help="MPI processes (default: config)")
    run.add_argument("--nk", dest="npool", type=int, help="k-point pools (-nk)")
    run.add_argument("--threads", type=int, default=1, help="OpenMP threads per process (1)")
    run.add_argument("--timeout", type=float, help="stop pw.x after this many seconds")
    run.add_argument("-q", "--quiet", action="store_true", help="don't echo pw.x output")
    run.add_argument(
        "--detach",
        action="store_true",
        help="start the run and return; it goes on after the shell exits (see `pwgui jobs`)",
    )

    batch = sub.add_parser("batch", help="run one setup over many structures, in a project")
    bsub_ = batch.add_subparsers(dest="action", metavar="ACTION", required=True)
    brun = bsub_.add_parser(
        "run",
        parents=[calc_options, properties],
        help="queue the structures and run them, at most run.max_parallel at once. All use the "
        "same pseudopotentials and cutoffs, so that their energies can be compared",
    )
    brun.add_argument("structures", nargs="+", type=Path, help="structure files")
    brun.add_argument(
        "--project", type=Path, required=True, help="record them here (created if needed)"
    )
    brun.add_argument("--name", default="", help="name of the batch (default: its first structure)")
    brun.add_argument(
        "--own-cutoffs",
        action="store_true",
        help="each structure gets the cutoffs of its own elements (energies not comparable)",
    )
    brun.add_argument("--np", dest="nprocs", type=int, help="MPI processes of each run")
    brun.add_argument("--nk", dest="npool", type=int, help="k-point pools (-nk)")
    brun.add_argument("--threads", type=int, default=1, help="OpenMP threads per process (1)")
    brun.add_argument("--timeout", type=float, help="stop each run after this many seconds")
    brun.add_argument("--dry-run", action="store_true", help="print the plan and stop")
    for action, text in (
        ("continue", "run what still waits, e.g. after Ctrl+C"),
        ("show", "list the batches, or the runs of one"),
    ):
        bcmd = bsub_.add_parser(action, help=text)
        bcmd.add_argument("batch", nargs="?", default="", help="id or name, or its beginning")
        bcmd.add_argument("--project", type=Path, required=True, help="the batch's project")

    jobs = sub.add_parser(
        "jobs", help="list or cancel detached runs (GUI runs, `run --detach`, project runs)"
    )
    jsub = jobs.add_subparsers(dest="action", metavar="ACTION")
    jlist = jsub.add_parser(
        "list",
        help="list jobs (default: those in the runs directory) and record finished project runs",
    )
    jlist.add_argument("workdirs", nargs="*", type=Path, help="job directories to show")
    jlist.add_argument("--project", type=Path, help="the project's runs (finished ones recorded)")
    for action, text in (
        ("cancel", "stop a running job"),
        ("sync", "refresh a remote job's mirror (job.json and live step output)"),
        ("fetch", "fetch a remote job's full results (wavefunctions stay on the cluster)"),
    ):
        jcmd = jsub.add_parser(action, help=text)
        jcmd.add_argument(
            "target", help="job directory, or with --project a calculation id (prefix)"
        )
        jcmd.add_argument("--project", type=Path, help="project of the calculation")

    wf = sub.add_parser(
        "workflow", help="show, cancel, resume or retry a workflow (`run --properties`)"
    )
    wsub = wf.add_subparsers(dest="action", metavar="ACTION", required=True)
    for action, text in (
        ("show", "each step's state"),
        ("cancel", "stop a running workflow"),
        ("resume", "run the steps that did not finish (ph.x continues where it stopped)"),
        (
            "retry",
            "run a stopped workflow with other settings, keeping the finished steps they leave "
            "alone; prints what would run unless --yes",
        ),
        (
            "exciton",
            "what an exciton of a finished BSE run is made of (ypp): bands, k-points and, with "
            "--hole-atom, its wavefunction as a cube file",
        ),
    ):
        w = wsub.add_parser(action, help=text)
        w.add_argument(
            "target", help="workflow directory, or with --project a workflow id (prefix)"
        )
        w.add_argument("--project", type=Path, help="project of the workflow")
        if action == "retry":
            w.add_argument(
                "--fix",
                action="store_true",
                help="apply what the diagnosis of the failure suggests",
            )
            w.add_argument(
                "--set",
                dest="settings",
                action="append",
                default=[],
                metavar="NS.VAR=VALUE",
                help="a pw.x variable of the SCF, e.g. electrons.mixing_beta=0.3",
            )
            w.add_argument(
                "--option",
                dest="step_settings",
                action="append",
                default=[],
                metavar="NAME=VALUE",
                help="a setting of the later steps, e.g. gw_nbnd=200, phonon_mixing=0.3, "
                "mobility_window_ev=0.4",
            )
            w.add_argument("--properties", metavar="LIST", help="compute these instead")
            w.add_argument("--np", dest="nprocs", type=int, help="MPI processes")
            w.add_argument("--nk", dest="npool", type=int, help="k-point pools")
            w.add_argument("--yes", action="store_true", help="run it")
        if action == "exciton":
            w.add_argument(
                "--state", type=int, default=1, metavar="N", help="which one, by energy (1)"
            )
            hole = w.add_mutually_exclusive_group()
            hole.add_argument(
                "--hole-atom",
                type=int,
                metavar="N",
                help="also the wavefunction, with the hole near this atom (1, 2, …)",
            )
            hole.add_argument(
                "--hole",
                nargs=3,
                type=float,
                metavar=("X", "Y", "Z"),
                help="also the wavefunction, with the hole at this position (Å)",
            )
            w.add_argument(
                "--hole-distance",
                type=float,
                metavar="ANG",
                help="from --hole-atom towards its nearest neighbour (0.5 Å)",
            )
        if action in ("resume", "retry"):
            w.add_argument("--timeout", type=float, help="new time limit in seconds")
            w.add_argument("--detach", action="store_true", help="start it and return at once")
            w.add_argument("-q", "--quiet", action="store_true", help="don't print step states")

    proj = sub.add_parser("project", help="create or inspect a project (.pwgui directory)")
    prsub = proj.add_subparsers(dest="action", metavar="ACTION", required=True)
    pcreate = prsub.add_parser("create", help="create an empty project")
    pcreate.add_argument("path", type=Path, help="project directory (.pwgui is appended)")
    pshow = prsub.add_parser(
        "show", help="list a project's structures and calculations, or show one calculation"
    )
    pshow.add_argument("path", type=Path, help="project directory")
    pshow.add_argument("calc", nargs="?", help="a calculation id (prefix): its results in detail")
    padd = prsub.add_parser("add", help="add structure files to a project")
    padd.add_argument("path", type=Path, help="project directory")
    padd.add_argument("structures", nargs="+", type=Path, help="structure files")
    pren = prsub.add_parser("rename", help="rename a structure or calculation")
    pren.add_argument("path", type=Path, help="project directory")
    pren.add_argument("id", help="structure or calculation id (prefix)")
    pren.add_argument("name", help="the new name")
    pdel = prsub.add_parser(
        "delete",
        help="delete calculations (with their work directories) or structures (with what "
        "derives from them); prints what would go unless --yes",
    )
    pdel.add_argument("path", type=Path, help="project directory")
    pdel.add_argument("ids", nargs="+", help="structure or calculation ids (prefixes)")
    pdel.add_argument("--yes", action="store_true", help="delete without asking")

    pseudo = sub.add_parser("pseudo", help="index and list pseudopotentials")
    psub = pseudo.add_subparsers(dest="action", metavar="ACTION", required=True)
    scan = psub.add_parser("scan", help="(re)index the configured directories (or DIR …)")
    scan.add_argument("dirs", nargs="*", type=Path, help="directories instead of the config")
    plist = psub.add_parser("list", help="list indexed pseudopotentials")
    plist.add_argument("element", nargs="?", help="only this element")
    plist.add_argument("--functional", help="only this functional, e.g. PBE or PBEsol")
    pfam = psub.add_parser(
        "families",
        help="list the pseudopotential families (SSSP, PseudoDojo) and the library's coverage",
    )
    pfam.add_argument(
        "--fetch",
        metavar="FAMILY",
        help="download a family's metadata (file names, md5s, cutoffs; no pseudopotentials), "
        "or 'all'",
    )
    pfam.add_argument("--elements", help="coverage of these elements only, e.g. Si,O")
    pfetch = psub.add_parser(
        "fetch",
        help="download a family's pseudopotential files (checked against a pinned sha256) and "
        "add their directory to pseudos.dirs",
    )
    pfetch.add_argument("family", help="family key (see `pwgui pseudo families`)")
    pfetch.add_argument(
        "--dir",
        type=Path,
        help="put the files here (default: <PWGui data dir>/pseudos/FAMILY)",
    )
    pfetch.add_argument(
        "--no-config",
        action="store_true",
        help="do not add the directory to pseudos.dirs in the configuration file",
    )

    search = sub.add_parser(
        "search",
        help="search structure databases (OPTIMADE); --get ID writes one",
        description="Search public structure databases through OPTIMADE. Queries go only to "
        "the databases named with --provider (default: mp, alexandria, cod).",
    )
    search.add_argument(
        "--provider",
        action="append",
        metavar="KEY",
        help="database to ask: mp, alexandria, cod, oqmd, custom:HOST or a base URL (repeatable)",
    )
    search.add_argument("--elements", help="comma-separated elements, e.g. Pt,O")
    search.add_argument(
        "--match",
        choices=["all", "exactly", "any"],
        default="all",
        help="entries with all these elements (and maybe more), exactly these, or any",
    )
    search.add_argument("--nelements", help="number of elements: N or MIN-MAX")
    search.add_argument("--formula", help="reduced formula, e.g. TiO2")
    search.add_argument("--max-sites", type=int, help="at most this many sites per cell")
    search.add_argument("--spacegroup", type=int, help="space group number (not every database)")
    search.add_argument("--filter", default="", help="an OPTIMADE filter, ANDed with the rest")
    search.add_argument("--limit", type=int, default=20, help="results per database (≤ 100)")
    search.add_argument("--get", metavar="ID", help="fetch this entry instead of searching")
    search.add_argument("-o", "--output", type=Path, help="with --get: the file to write")
    search.add_argument("--project", type=Path, help="with --get: also store it in this project")

    build = sub.add_parser("build", help="build a structure: crystal, supercell, standard cells")
    bsub = build.add_subparsers(dest="action", metavar="ACTION", required=True)
    built = argparse.ArgumentParser(add_help=False)
    built.add_argument("--project", type=Path, help="also store the result in this project")
    built.add_argument("--label", help="name of the result")
    from_file = argparse.ArgumentParser(add_help=False)
    from_file.add_argument("structure", type=Path, help="the structure to start from")
    from_file.add_argument("output", type=Path, help="file to write (.cif, .xyz, POSCAR, …)")
    from_file.add_argument("--format", help="input format (ASE name), if not guessed")
    bcrystal = bsub.add_parser(
        "crystal", parents=[built], help="a crystal from its space group and asymmetric unit"
    )
    bcrystal.add_argument("output", type=Path, help="file to write (.cif, .xyz, POSCAR, …)")
    bcrystal.add_argument(
        "--spacegroup", required=True, help="number or Hermann–Mauguin symbol (Fm-3m, P6_3mc)"
    )
    bcrystal.add_argument(
        "--lattice",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="a=…, b=…, c=… (Å), alpha=…, beta=…, gamma=… (°); only those the group leaves free",
    )
    bcrystal.add_argument(
        "--site",
        action="append",
        default=[],
        metavar="EL,X,Y,Z",
        help="a site of the asymmetric unit, fractional coordinates (repeat per site)",
    )
    bsuper = bsub.add_parser(
        "supercell", parents=[from_file, built], help="a supercell or integer cell transform"
    )
    bsuper.add_argument(
        "--matrix",
        required=True,
        help="three integers (2,2,1) or nine, row by row: the new lattice vectors",
    )
    bslab = bsub.add_parser(
        "slab", parents=[from_file, built], help="a surface slab (needs the builders extra)"
    )
    bslab.add_argument("--miller", required=True, help="Miller indices: 111, 1,1,0 or 0001")
    bslab.add_argument("--layers", type=int, default=4, help="atomic layers (default 4)")
    bslab.add_argument("--vacuum", type=float, default=15.0, help="vacuum in Å (default 15)")
    bslab.add_argument(
        "--termination", type=int, default=1, help="which termination, from 1 (see --list)"
    )
    bslab.add_argument("--fix-bottom", type=int, default=0, help="fix this many bottom layers")
    bslab.add_argument(
        "--list", action="store_true", help="list the terminations and write nothing"
    )
    site_help = "the site, numbered from 1 (see --list)"
    bvac = bsub.add_parser("vacancy", parents=[from_file, built], help="remove one atom")
    bvac.add_argument("--site", type=int, default=1, help=site_help)
    bvac.add_argument("--list", action="store_true", help="list the inequivalent sites")
    bsubst = bsub.add_parser(
        "substitute", parents=[from_file, built], help="replace one atom by another element"
    )
    bsubst.add_argument("--site", type=int, default=1, help=site_help)
    bsubst.add_argument("--element", help="the new element")
    bsubst.add_argument("--list", action="store_true", help="list the inequivalent sites")
    bads = bsub.add_parser(
        "adsorbate", parents=[from_file, built], help="put an atom or molecule on a slab"
    )
    bads.add_argument("--adsorbate", default="O", help="element or H2O, CO, OH, NH3, CH3, NO")
    bads.add_argument("--site", type=int, default=1, help=site_help)
    bads.add_argument("--side", choices=["top", "bottom"], default="top")
    bads.add_argument("--height", type=float, help="Å above the surface (default: bond length)")
    bads.add_argument("--rotation", type=float, default=0.0, help="degrees about the normal")
    bads.add_argument("--list", action="store_true", help="list the adsorption sites")
    bint = bsub.add_parser(
        "interface",
        parents=[from_file, built],
        help="stack a slab or layer (--film) on another one in a cell that fits both",
    )
    bint.add_argument("--film", type=Path, required=True, help="the slab that goes on top")
    bint.add_argument("--match", type=int, default=1, help="which cell, from 1 (see --list)")
    bint.add_argument("--list", action="store_true", help="list the common cells, write nothing")
    bint.add_argument("--max-area", type=float, default=150.0, help="of the cell, Å² (150)")
    bint.add_argument("--max-strain", type=float, default=3.0, help="of the film, %% (3)")
    bint.add_argument(
        "--strained", choices=["film", "substrate", "both"], default="film", help="what adapts"
    )
    bint.add_argument(
        "--distance", type=float, help="Å between the slabs (default: atoms in covalent contact)"
    )
    bint.add_argument(
        "--shift", default="0,0", help="move the film, in fractions of the substrate's vectors"
    )
    bint.add_argument("--flip", action="store_true", help="turn the film upside down")
    bint.add_argument("--vacuum", type=float, default=15.0, help="vacuum in Å (default 15)")
    bint.add_argument("--superlattice", action="store_true", help="no vacuum: the slabs alternate")
    bpack = bsub.add_parser(
        "pack", parents=[built], help="fill a box, or the space around a structure, with molecules"
    )
    bpack.add_argument("output", type=Path, help="file to write (.cif, .xyz, POSCAR, …)")
    bpack.add_argument(
        "--molecule",
        action="append",
        required=True,
        metavar="M:N",
        help="N copies of a molecule: a name (H2O:32) or a file (ethanol.xyz:4); repeatable",
    )
    where = bpack.add_mutually_exclusive_group(required=True)
    where.add_argument("--density", type=float, help="a cubic box of this density in g/cm³")
    where.add_argument("--box", help="edges of the box in Å, e.g. 12,12,20")
    where.add_argument("--around", type=Path, help="fill the space around this structure")
    bpack.add_argument("--heights", metavar="LOW,HIGH", help="with --around: only here, Å along z")
    bpack.add_argument("--distance", type=float, default=2.0, help="shortest, in Å (default 2)")
    bpack.add_argument("--seed", type=int, default=1, help="another number, another arrangement")
    bxtb = bsub.add_parser(
        "xtb",
        parents=[from_file, built],
        help="relax the atoms quickly with GFN-xTB (tblite), as a start for DFT",
    )
    bxtb.add_argument("--method", choices=["gfn1", "gfn2"], default="gfn1")
    bxtb.add_argument("--charge", type=int, default=0)
    bxtb.add_argument("--unpaired", type=int, help="unpaired electrons (default 0, or 1 if odd)")
    bxtb.add_argument("--fmax", type=float, default=0.1, help="largest force in eV/Å (0.1)")
    bxtb.add_argument("--steps", type=int, default=200, help="most steps (200)")
    for name, text in [
        ("primitive", "the standardized primitive cell"),
        ("conventional", "the standardized conventional cell"),
    ]:
        b = bsub.add_parser(name, parents=[from_file, built], help=text)
        b.add_argument(
            "--symprec", type=float, default=1e-5, help="symmetry tolerance in Å (default 1e-5)"
        )

    codes = sub.add_parser(
        "codes", help="list the codes PWGui runs: where their programs are and their versions"
    )
    codes.add_argument("--no-version", action="store_true", help="do not run them to read it")
    cluster = sub.add_parser(
        "cluster",
        help="configure remote clusters (SSH + Slurm): add, list, show, remove, connect, "
        "survey, install",
    )
    clsub = cluster.add_subparsers(dest="action", metavar="ACTION", required=True)
    cladd = clsub.add_parser("add", help="add or replace a cluster profile")
    cladd.add_argument("name", help="profile name (letters, digits, '.', '_' or '-')")
    cladd.add_argument("--host", required=True, help="ssh alias from ~/.ssh/config or user@host")
    cladd.add_argument("--port", type=int, help="ssh port (default: ssh's)")
    cladd.add_argument(
        "--workroot", help="remote work directory (default: ~/pwgui-runs; survey shows $SCRATCH)"
    )
    cladd.add_argument(
        "--runtime-root",
        help="where per-version PWGui runtimes live on the cluster "
        "(default: ~/.local/share/pwgui-remote)",
    )
    cladd.add_argument(
        "--setup",
        action="append",
        default=[],
        metavar="LINE",
        help="shell setup line run on compute nodes, e.g. 'module load qe' (repeatable)",
    )
    cladd.add_argument("--python", help="Python ≥ 3.11 command on the cluster (default python3)")
    cladd.add_argument("--launcher", help="MPI launcher inside a Slurm allocation (default srun)")
    cladd.add_argument("--launcher-flag", help="launcher process-count flag (default -n)")
    cladd.add_argument("--partition", help="Slurm partition")
    cladd.add_argument("--account", help="Slurm account")
    cladd.add_argument("--qos", help="Slurm QOS")
    cladd.add_argument("--time", dest="time_limit", help="default Slurm time limit (24:00:00)")
    cladd.add_argument(
        "--ranks-per-node", type=int, default=1, help="default MPI ranks per node (1)"
    )
    cladd.add_argument("--poll-interval", type=int, default=60, help="seconds between polls (60)")
    cladd.add_argument("--control-persist", default="8h", help="how long ssh keeps the login (8h)")
    cladd.add_argument("--force", action="store_true", help="replace an existing profile")
    clsub.add_parser("list", help="list cluster profiles")
    clshow = clsub.add_parser("show", help="show one cluster profile")
    clshow.add_argument("name")
    clremove = clsub.add_parser("remove", help="remove a cluster profile")
    clremove.add_argument("name")
    clconnect = clsub.add_parser(
        "connect", help="log in and open the shared ssh connection (may ask for a password/OTP)"
    )
    clconnect.add_argument("name")
    clsurvey = clsub.add_parser(
        "survey",
        help="log in and print facts about the cluster (Python, QE, scratch, Slurm, …)",
    )
    clsurvey.add_argument("name")
    clinstall = clsub.add_parser(
        "install", help="install PWGui's runtime on the cluster (venv, dependencies, package)"
    )
    clinstall.add_argument("name")
    clinstall.add_argument(
        "--offline",
        action="store_true",
        help="download wheels on this computer and upload them (no PyPI on the cluster)",
    )
    from pwgui.cli import compare as compare_cli
    from pwgui.cli import conductivity as conductivity_cli
    from pwgui.cli import fermi as fermi_cli
    from pwgui.cli import flow as flow_cli
    from pwgui.cli import md as md_cli
    from pwgui.cli import report as report_cli
    from pwgui.cli import thermo as thermo_cli

    thermo_cli.add_parser(sub)
    flow_cli.add_parser(sub)
    compare_cli.add_parser(sub)
    md_cli.add_parser(sub)
    fermi_cli.add_parser(sub)
    conductivity_cli.add_parser(sub)
    report_cli.add_parser(sub)
    qe = sub.add_parser("qe-version", help="find a QE executable and print its version")
    qe.add_argument("program", nargs="?", default="pw.x", help="executable name (default pw.x)")
    qe.add_argument("--exe", type=Path, help="explicit executable path instead of the config")
    return parser


def _cmd_config(args: argparse.Namespace) -> int:
    if args.action == "path":
        print(default_config_path())
        return 0
    if args.action == "keys":
        for name, key in KEYS.items():
            print(f"{name}\n    {key.help}")
        return 0
    if args.action == "set":
        cfg = Config.load_file().with_value(args.key, args.value)
        path = cfg.save()
        print(f"{args.key} = {cfg.get(args.key)!r}  (saved to {path})")
        return 0
    effective = Config.load()
    if args.action == "get":
        print(effective.get(args.key))
        return 0
    file_cfg = Config.load_file()
    print(f"# {effective.source or default_config_path()}")
    for name in KEYS:
        value = effective.get(name)
        note = ""
        if value != file_cfg.get(name):
            from_env = value == file_cfg.with_env().get(name)
            note = "   # from environment" if from_env else "   # installed with PWGui"
        print(f"{name} = {value!r}{note}")
    dirs = ", ".join(str(d) for d in effective.effective_pseudo_dirs())
    print(f"# pseudopotential directories in use: {dirs}")
    for name, profile in sorted(effective.clusters.items()):
        print(f"# cluster {name}: {profile.host} ({profile.workroot})")
    return 0


def _temperatures(text: str) -> tuple[float, ...]:
    from pwgui.core.qe.options import parse_temperatures

    try:
        return parse_temperatures(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def _numbers(text: str, what: str) -> list[float]:
    from fractions import Fraction

    try:  # fractions too: crystallographers write 1/3
        return [float(Fraction(v)) for v in text.replace(",", " ").split()]
    except (ValueError, ZeroDivisionError):
        raise PwguiError(f"{what}: {text!r} is not a list of numbers.") from None


def _cmd_build(args: argparse.Namespace) -> int:
    import dataclasses

    from pwgui.core.structure import build as b
    from pwgui.core.structure.io import read_structure, write_structure

    parent = None
    if args.action == "crystal":
        lattice = {}
        for item in args.lattice:
            name, sep, value = item.partition("=")
            if not sep or name.strip() not in b.PARAMETERS:
                raise PwguiError(
                    f"--lattice {item!r}: use NAME=VALUE with NAME one of a, b, c, "
                    "alpha, beta, gamma."
                )
            lattice[name.strip()] = _numbers(value, f"--lattice {name}")[0]
        sites = []
        for item in args.site:
            element, _, rest = item.partition(",")
            xyz = _numbers(rest, f"--site {item}")
            if len(xyz) != 3:
                raise PwguiError(
                    f"--site {item!r}: give an element and three fractional "
                    "coordinates, e.g. Na,0,0,0."
                )
            sites.append(b.CrystalSite(element.strip(), (xyz[0], xyz[1], xyz[2])))
        spec = b.CrystalSpec(args.spacegroup, tuple(sites), lattice)
        issues = b.crystal_issues(spec)
        result = None if any(i.level == "error" for i in issues) else b.build_crystal(spec)
    elif args.action == "pack":
        from pwgui.core.structure import packing

        parent = None if args.around is None else read_structure(args.around)
        box = None if args.box is None else _numbers(args.box, "--box")
        heights = None if args.heights is None else _numbers(args.heights, "--heights")
        if box is not None and len(box) != 3:
            raise PwguiError(f"--box {args.box!r}: give three lengths, e.g. 12,12,20.")
        if heights is not None and (len(heights) != 2 or parent is None):
            raise PwguiError("--heights: give two heights, e.g. 12,25, together with --around.")
        filling = packing.PackSpec(
            packing.parse_components(args.molecule),
            box=None if box is None else (box[0], box[1], box[2]),
            density=args.density,
            around=parent,
            z_range=None if heights is None else (heights[0], heights[1]),
            tolerance=args.distance,
            seed=args.seed,
        )
        issues = packing.pack_issues(filling)
        ok = not any(i.level == "error" for i in issues)
        result = packing.pack(filling, Config.load()) if ok else None
    else:
        parent = read_structure(args.structure, format=args.format)
        if args.action == "slab":
            from pwgui.core.structure import surface

            slab_spec = surface.SlabSpec(
                surface.miller_indices(args.miller),
                layers=args.layers,
                vacuum=args.vacuum,
                termination=args.termination - 1,
                fix_bottom=args.fix_bottom,
            )
            if args.list:
                for t in surface.terminations(parent, slab_spec):
                    print(f"{t.index + 1}  {t.description}, {t.structure.nat} atoms")
                return 0
            issues = surface.slab_issues(parent, slab_spec)
            ok = not any(i.level == "error" for i in issues)
            result = surface.build_slab(parent, slab_spec) if ok else None
        elif args.action in ("vacancy", "substitute", "adsorbate"):
            return _build_site(args, parent)
        elif args.action == "interface":
            from pwgui.core.structure import interface

            film = read_structure(args.film)
            shift = _numbers(args.shift, "--shift")
            if len(shift) != 2:
                raise PwguiError(f"--shift {args.shift!r}: give two numbers, e.g. 1/3,2/3.")
            join = interface.InterfaceSpec(
                args.match - 1,
                args.max_area,
                args.max_strain / 100,
                args.strained,
                args.distance,
                (shift[0], shift[1]),
                args.flip,
                args.vacuum,
                args.superlattice,
            )
            issues = interface.spec_issues(parent, film, join)
            ok = not any(i.level == "error" for i in issues)
            matches = (
                interface.find_matches(parent, film, join.max_area, join.max_strain, join.flip)
                if ok
                else []
            )
            if ok and args.list and matches:
                for m in matches:
                    print(f"{m.index + 1}  {m.description}")
                return 0
            if ok:
                issues = interface.interface_issues(parent, film, join, matches)
                ok = not any(i.level == "error" for i in issues)
            result = interface.build_interface(parent, film, join, matches) if ok else None
        elif args.action == "xtb":
            from pwgui.core.structure import tightbinding

            config = Config.load()
            electrons = int(sum(parent.numbers)) - args.charge
            xtb = tightbinding.options_for(
                config,
                method=args.method,
                charge=args.charge,
                unpaired=electrons % 2 if args.unpaired is None else args.unpaired,
                fmax_ev_ang=args.fmax,
                max_steps=args.steps,
            )
            issues = tightbinding.xtb_issues(parent, xtb)
            result = None
            if not any(i.level == "error" for i in issues):
                relaxed = tightbinding.relax(parent, xtb, config)
                issues = [*issues, *relaxed.issues()]
                result = relaxed.structure
        elif args.action == "supercell":
            matrix = _numbers(args.matrix, "--matrix")
            issues = b.supercell_issues(parent, matrix)
            ok = not any(i.level == "error" for i in issues)
            result = b.supercell(parent, matrix) if ok else None
        else:
            issues = b.standardize_issues(parent, args.symprec)
            make = b.primitive_cell if args.action == "primitive" else b.conventional_cell
            ok = not any(i.level == "error" for i in issues)
            result = make(parent, args.symprec) if ok else None
    for issue in issues:
        print(issue, file=sys.stderr)
    if result is None:
        return 1
    if args.label:
        result = dataclasses.replace(result, label=args.label)
    elif parent is not None and parent.label and args.action not in ("slab", "interface", "pack"):
        result = dataclasses.replace(result, label=parent.label)
    write_structure(result, args.output)
    print(
        f"{result.label or result.formula}: {result.formula}, {result.nat} atoms -> {args.output}"
    )
    if args.project is not None:
        from pwgui.core.project.store import Project

        with Project.open_or_create(args.project) as project:
            if parent is not None:
                project.add_structure(parent)
            print(f"stored as {project.add_structure(result)[:12]} in {args.project}")
    return 0


def _build_site(args: argparse.Namespace, parent: Any) -> int:
    """``pwgui build vacancy|substitute|adsorbate``."""
    import dataclasses

    from pwgui.core.structure import sites
    from pwgui.core.structure.io import write_structure

    if args.action == "adsorbate":
        if args.list:
            for n, site in enumerate(sites.adsorption_sites(parent, args.side), start=1):
                print(f"{n}  {site.label}  ×{site.multiplicity}")
            return 0
        spec = sites.AdsorbateSpec(
            args.adsorbate, args.site - 1, args.side, args.height, args.rotation
        )
        issues = sites.adsorbate_issues(parent, spec)
        ok = not any(i.level == "error" for i in issues)
        result = sites.add_adsorbate(parent, spec) if ok else None
    else:
        if args.list:
            for orbit in sites.inequivalent_sites(parent):
                print(orbit.description)
            return 0
        issues = sites.defect_issues(parent)
        if args.action == "vacancy":
            result = sites.vacancy(parent, args.site - 1)
        elif not args.element:
            raise PwguiError("Give the new element with --element (e.g. --element P).")
        else:
            result = sites.substitution(parent, args.site - 1, args.element)
    for issue in issues:
        print(issue, file=sys.stderr)
    if result is None:
        return 1
    if args.label:
        result = dataclasses.replace(result, label=args.label)
    write_structure(result, args.output)
    print(f"{result.label}: {result.formula}, {result.nat} atoms -> {args.output}")
    if args.project is not None:
        from pwgui.core.project.store import Project

        with Project.open_or_create(args.project) as project:
            project.add_structure(parent)
            print(f"stored as {project.add_structure(result)[:12]} in {args.project}")
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    from pwgui.config import Config
    from pwgui.core.structure import optimade as opt
    from pwgui.errors import OptimadeError

    config = Config.load()
    chosen = (
        [opt.provider(key, config) for key in args.provider]
        if args.provider
        else [p for p in opt.providers(config) if p.default]
    )
    if args.get:
        if len(chosen) != 1 or args.output is None:
            print("error: --get needs one --provider and --output FILE.", file=sys.stderr)
            return 2
        from pwgui.core.structure.io import write_structure

        entry = opt.get_entry(chosen[0], args.get)
        for issue in opt.entry_issues(entry):
            print(issue, file=sys.stderr)
        structure = opt.to_structure(entry)
        write_structure(structure, args.output)
        print(f"{structure.label}: {structure.formula}, {structure.nat} atoms -> {args.output}")
        if args.project is not None:
            from pwgui.core.project.store import Project

            with Project.open_or_create(args.project) as project:
                print(f"stored as {project.add_structure(structure)[:12]} in {args.project}")
        return 0
    lo = hi = None
    if args.nelements:
        low, _, high = args.nelements.partition("-")
        try:
            lo = int(low)
            hi = int(high) if high else lo
        except ValueError:
            print("error: --nelements takes N or MIN-MAX, e.g. 2-3.", file=sys.stderr)
            return 2
    query = opt.OptimadeQuery(
        elements=tuple(e.strip() for e in (args.elements or "").split(",") if e.strip()),
        match=args.match,
        nelements_min=lo,
        nelements_max=hi,
        formula=args.formula or "",
        nsites_max=args.max_sites,
        spacegroup=args.spacegroup,
        raw=args.filter,
    )
    issues = opt.query_issues(query)
    for issue in issues:
        print(issue, file=sys.stderr)
    if any(i.level == "error" for i in issues):
        return 1
    print(f"filter: {opt.filter_text(query)}")
    results = opt.search_many(chosen, query, args.limit)
    failed = 0
    for p in chosen:
        result = results[p.key]
        if isinstance(result, OptimadeError):
            failed += 1
            print(f"error: {result}", file=sys.stderr)
            continue
        total = f"{result.total}" if result.total is not None else "?"
        print(f"\n{p.name} ({p.key}): {total} matches, showing {len(result.entries)}")
        for e in result.entries:
            sites = "" if e.nsites is None else str(e.nsites)
            print(f"  {e.id:<24} {e.formula:<16} {sites:>5} sites")
    if chosen and failed == len(chosen):
        return 1
    print("\nFetch one with: pwgui search --provider KEY --get ID -o FILE")
    return 0


def _cmd_codes(args: argparse.Namespace) -> int:
    from pwgui.core.codes.detect import codes_status, probe_version

    cfg = Config.load()
    for status in codes_status(cfg):
        c = status.code
        exe = status.probe_executable
        if exe is None:
            version = "not found"
        elif args.no_version:
            version = "found"
        else:
            probed = probe_version(c.name, exe)
            if probed is None:
                version = "found (does not run)"
            elif probed.version is not None and c.name != "qe":
                version = probed.version
            else:
                version = probed.detail
        where = str(status.bin_dir) if status.bin_dir else "QE's directory or PATH"
        if c.name == "qe":
            where = str(status.bin_dir) if status.bin_dir else "PATH"
        print(f"{c.title}: {version}   [{c.config_key} = {where}]")
        width = max(len(e) for e in status.programs)
        for program, path in status.programs.items():
            print(f"  {program:<{width}}  {path or 'not found'}")
        if status.missing:
            print(f"  To run them: install {c.install}.")
        print(f"  {c.licence}; cite {c.citation}; {c.url}")
    return 0


def _cmd_qe_version(args: argparse.Namespace) -> int:
    exe = args.exe
    if exe is None:
        cfg = Config.load()
        exe = cfg.find_executable(args.program)
        if exe is None:
            where = f"in {cfg.qe_bin_dir}" if cfg.qe_bin_dir else "on PATH"
            print(
                f"error: {args.program} not found {where}. "
                "Set it with: pwgui config set qe.bin_dir /path/to/qe/bin",
                file=sys.stderr,
            )
            return 1
    info = detect_qe_version(exe)
    if info is None:
        print(f"error: {exe} did not print a Quantum ESPRESSO banner.", file=sys.stderr)
        return 1
    print(f"{exe}: {info.describe()}")
    if info.git_commit:
        print(f"git commit: {info.git_commit}")
    return 0


def _cmd_doc(args: argparse.Namespace) -> int:
    var = lookup(args.program, args.variable, qe_version=args.qe_version)
    where = f"&{var.namelist}" if var.namelist else f"card {var.card}"
    dims = ""
    if var.end:
        starts = var.start or ("1",) * len(var.end)
        dims = "(" + ", ".join(f"{s}:{e}" for s, e in zip(starts, var.end, strict=False)) + ")"
    print(f"{var.name}{dims}  ({where}, {var.type or '?'})")
    if var.status:
        print(f"Status:  {var.status}")
    if var.default_text:
        print(f"Default: {var.default_text}")
    if var.units:
        print(f"Units:   {var.units}")
    if var.condition:
        print(f"Used when: {var.condition}")
    if var.info:
        print()
        print(var.info)
    if var.options:
        print()
        if var.options_info:
            print(var.options_info)
        for opt in var.options:
            names = ", ".join(opt.values)
            text = " ".join(opt.info.split())
            print(f"  {names}" + (f": {text}" if text else ""))
    see = list(dict.fromkeys([*var.see, *var.refs]))
    if see:
        print()
        print("See also: " + ", ".join(see))
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    from pwgui.core.structure.io import read_structure
    from pwgui.core.structure.symmetry import symmetry_info

    s = read_structure(args.structure, format=args.format, vacuum=args.vacuum)
    a, b, c, alpha, beta, gamma = s.cellpar()
    table = s.kind_table()
    print(f"{s.label}: {s.formula}, {s.nat} atoms")
    print(f"  id        {s.id[:16]}")
    print(
        "  species   " + ", ".join(k if k == table[k] else f"{k} ({table[k]})" for k in s.species)
    )
    try:
        sym = symmetry_info(s)
        print(f"  symmetry  {sym}, {sym.crystal_system}, {sym.n_operations} operations")
    except PwguiError as exc:
        print(f"  symmetry  unknown ({exc})")
    print(f"  cell      a={a:.4f} b={b:.4f} c={c:.4f} Å  α={alpha:.2f} β={beta:.2f} γ={gamma:.2f}°")
    print(f"  volume    {s.volume:.3f} Å³, density {s.density:.3f} g/cm³")
    print("  periodic  " + " ".join("yes" if p else "no" for p in s.pbc))
    assert s.fixed is not None
    if s.fixed.any():
        print(f"  fixed     {int(s.fixed.any(axis=1).sum())} atoms with frozen components")
    if s.magmoms is not None:
        print("  moments   " + " ".join(f"{m:g}" for m in s.magmoms) + " μB")
    mesh = mesh_from_spacing(s.cell, args.kspacing, s.pbc)
    actual = effective_spacing(s.cell, mesh, s.pbc)
    print(
        f"  k-mesh    {mesh[0]}×{mesh[1]}×{mesh[2]} for spacing {args.kspacing:g} 1/Å "
        f"(actual {actual:.3f})"
    )
    return 0


def _options(args: argparse.Namespace) -> CalcOptions:
    """The calculation options of the command line (without those of later steps)."""
    from pwgui.core.qe.options import CalcOptions, MdOptions, RelaxOptions
    from pwgui.core.workflow.recipes import parse_properties

    props = getattr(args, "properties", None)  # `input` has no --properties
    return CalcOptions(
        calculation=args.calculation,
        precision=args.precision,
        kspacing=args.kspacing,
        functional=args.xc,
        spin=args.spin,
        occupations="fixed" if args.insulator else "smearing",
        dipole_correction=args.dipole_correction,
        properties=tuple(parse_properties(props)) if props else (),
        study=getattr(args, "study", None),
        scan=_scan_options(getattr(args, "scan", None)),
        relax=RelaxOptions(fmax_ev_ang=args.fmax, cell=args.cell, press_gpa=args.press),
        md=MdOptions(
            dt_fs=args.md_dt,
            steps=args.md_steps,
            thermostat=args.md_thermostat or MdOptions().thermostat,
            temperature_k=args.md_temperature,
            coupling_fs=args.md_coupling,
        ),
        hubbard=_hubbard(args.hubbard, args.hubbard_projector),
    )


def _explicit_pseudos(args: argparse.Namespace) -> dict[str, str]:
    explicit: dict[str, str] = {}
    for item in args.pseudo:
        element, sep, ref = item.partition("=")
        if not sep or not element or not ref:
            raise PwguiError(f"--pseudo {item!r}: expected ELEMENT=FILE, e.g. Si=Si.pbe.UPF.")
        explicit[element] = ref
    return explicit


def _build_calculation(args: argparse.Namespace) -> Any:
    """Structure + chosen pseudos + defaults + ``--set`` → PwCalculation (shared by input/run)."""
    from pwgui.core.qe.options import build_pw
    from pwgui.core.qe.pw_setup import apply_settings

    structure, pseudos, options = _inputs(args)
    return apply_settings(build_pw(structure, pseudos, options), args.settings)


def _flow_of(args: argparse.Namespace) -> Flow:
    from pwgui.core.workflow.flow import find_flow

    if args.properties or args.study:
        raise PwguiError("--flow says what to compute: leave out --properties and --study.")
    if args.calculation != "scf":
        raise PwguiError("--flow says which calculations to run: leave out --calc.")
    return find_flow(args.flow)


def _plan_flow(args: argparse.Namespace) -> Workflow:
    from pwgui.core.workflow.flow import plan_flow

    flow = _flow_of(args)
    structure, pseudos, options = _inputs(args, flow)
    return plan_flow(
        flow,
        structure,
        pseudos,
        options,
        name=getattr(args, "label", "") or "",
        settings=args.settings,
    )


def _inputs(
    args: argparse.Namespace, flow: Flow | None = None
) -> tuple[Structure, dict[str, PseudoInfo], CalcOptions]:
    """The structure, its pseudopotentials by element and the options (with ``flow``: what it does
    not set, and the pseudopotentials it needs)."""
    from pwgui.core.qe.options import (
        prefer_norm_conserving,
        pseudo_functional,
    )
    from pwgui.core.qe.pseudos import PseudoLibrary, default_cache_path
    from pwgui.core.qe.pw_setup import select_pseudos
    from pwgui.core.structure.io import read_structure

    s = read_structure(args.structure, format=args.format, vacuum=args.vacuum)
    library = PseudoLibrary(Config.load().effective_pseudo_dirs(), cache=default_cache_path())
    library.refresh()
    explicit = _explicit_pseudos(args)
    options = _options(args)
    outline = options
    if flow is not None:
        from pwgui.core.workflow.flow import outline_options

        options = dataclasses.replace(options, post=_post_options(args))
        outline = outline_options(flow, options)
    from pwgui.core.qe.families import (
        default_family,
        load_family,
        recommended_cutoffs,
        with_recommended_cutoffs,
    )

    functional = pseudo_functional(outline, default=args.functional)
    if args.family is None:  # default: a family that covers every element
        family = default_family(
            library, s.elements, functional, prefer_nc=prefer_norm_conserving(outline)
        )
    elif args.family.lower() == "none":
        family = None
    else:
        family = load_family(args.family)
    args.family_used = family.spec.key if family is not None else None
    if family is not None:
        options = dataclasses.replace(options, pseudo_family=family.spec.key)
        print(f"family: {family.spec.label}", file=sys.stderr)
    choices = select_pseudos(
        s,
        library,
        explicit,
        functional=functional,
        prefer_nc=prefer_norm_conserving(outline),
        family=family,
    )
    for c in choices:
        how = "given" if c.explicit else "chosen"
        tested = recommended_cutoffs(c.info, options.pseudo_family)
        details = with_recommended_cutoffs(c.info, options.pseudo_family).describe()
        if tested is not None:
            details += f", tested by {tested[0].name}"
        print(f"{c.element}: {c.info.filename} ({how}; {details})", file=sys.stderr)
        if not c.explicit and (c.info.functional or "").lower() != functional.lower():
            print(
                f"note: no {functional} pseudopotential for {c.element}; using "
                f"{c.info.functional or c.info.functional_raw}",
                file=sys.stderr,
            )
    return s, {c.element: c.info for c in choices}, options


def _report_issues(calc: Any, args: argparse.Namespace) -> int:
    """Print the issues (with ``--family``, also the family checks); return the number of
    errors."""
    issues = calc.validate()
    if getattr(args, "family_used", None):
        from pwgui.core.qe.families import family_issues, load_family

        issues += family_issues(calc, load_family(args.family_used))
    for issue in issues:
        print(f"{issue}  ({issue.code})", file=sys.stderr)
    return sum(1 for i in issues if i.level == "error")


def _cmd_input(args: argparse.Namespace) -> int:
    calc = _build_calculation(args)
    errors = _report_issues(calc, args)
    if errors and not args.force:
        print(
            f"error: {errors} error(s); nothing written (use --force to write anyway).",
            file=sys.stderr,
        )
        return 1
    text = calc.to_text(force=True)
    if args.output:
        args.output.write_text(text)
        print(f"wrote {args.output}", file=sys.stderr)
    else:
        sys.stdout.write(text)
    return 1 if errors else 0


def _cmd_export(args: argparse.Namespace) -> int:
    from pwgui.core.run.export import export_deck
    from pwgui.core.run.local import RunSpec

    workflow = _plan_flow(args) if args.flow else None
    calc = workflow.root if workflow is not None else _build_calculation(args)
    if workflow is None and (args.properties or args.study):
        workflow = _plan_workflow(args, calc)
    errors = _report_issues(calc, args)
    if workflow is not None:
        errors += _report_step_issues(workflow)
    if errors and not args.force:
        print(f"error: {errors} error(s); no deck written (use --force).", file=sys.stderr)
        return 1
    cfg = Config.load()
    spec = RunSpec(
        nprocs=args.nprocs or cfg.default_nprocs, npool=args.npool, omp_threads=args.threads
    )
    options: dict[str, Any] = {
        "copy_pseudos": not args.no_copy_pseudos,
        "scripts": ("local",) if args.no_slurm else ("local", "slurm"),
        "run_spec": spec,
        "config": cfg,
        "overwrite": args.overwrite,
        "force": args.force,
    }
    if workflow is not None:
        from pwgui.core.run.export import export_workflow_deck

        deck = export_workflow_deck(workflow, args.dest, **options)
        steps = ", ".join(s.name for s in workflow.steps)
        print(f"workflow deck written to {deck} (steps: {steps})")
    else:
        deck = export_deck(calc, args.dest, **options)
        print(f"deck written to {deck}")
    print(f"  run here:   bash {deck / 'run.sh'}")
    if not args.no_slurm:
        print(f"  on Slurm:   edit {deck / 'job.slurm'} (lines marked EDIT), then sbatch job.slurm")
    return 1 if errors else 0


def _cmd_run(args: argparse.Namespace) -> int:
    from pwgui.core.project.store import Project
    from pwgui.core.run.local import RunSpec

    if (args.workdir is None) == (args.project is None):
        print("error: give a WORKDIR or --project (not both).", file=sys.stderr)
        return 2
    workflow = _plan_flow(args) if args.flow else None
    calc = workflow.root if workflow is not None else _build_calculation(args)
    if _report_issues(calc, args):
        print("error: the input has errors; not running.", file=sys.stderr)
        return 1
    cfg = Config.load()
    spec = RunSpec(
        nprocs=args.nprocs or cfg.default_nprocs,
        npool=args.npool,
        omp_threads=args.threads,
        timeout_s=args.timeout,
    )
    echo = None if args.quiet else (lambda line: print(line, file=sys.stderr))
    project = Project.open_or_create(args.project) if args.project is not None else None
    try:
        if workflow is None and (args.properties or args.study):
            workflow = _plan_workflow(args, calc)
        if workflow is not None:
            return _run_workflow(args, workflow, cfg, spec, project)
        return _run_and_report(args, calc, cfg, spec, echo, project)
    finally:
        if project is not None:
            project.close()


def _cmd_batch(args: argparse.Namespace) -> int:
    from pwgui.core.batch import add_batch, item_summary, plan_batch
    from pwgui.core.project.store import Project
    from pwgui.core.qe.pseudos import PseudoLibrary, default_cache_path
    from pwgui.core.run.local import RunSpec
    from pwgui.core.structure.io import read_structure

    cfg = Config.load()
    library = PseudoLibrary(cfg.effective_pseudo_dirs(), cache=default_cache_path())
    if args.action != "run":
        with Project.open(args.project) as project:
            if args.action == "continue":
                library.refresh()
                return _run_batch(project, project.find_batch(args.batch).id, cfg, library)
            project.sync_jobs()
            if args.batch:
                return _show_batch(project, project.find_batch(args.batch).id)
            for b in project.list_batches():
                states = [m.status for m in project.batch_members(b.id)]
                counts = ", ".join(f"{states.count(s)} {s}" for s in dict.fromkeys(states))
                print(f"{b.id[:8]}  {b.name:<24} {counts}")
            return 0
    library.refresh()
    options = _options(args)
    if args.study:
        if args.properties:
            raise PwguiError("--study runs a scan of its own: leave out --properties.")
        options = dataclasses.replace(options, scan=_calc_options_for_study(args).scan)
    else:
        options = dataclasses.replace(options, post=_post_options(args))
    if args.family and args.family.lower() != "none":
        options = dataclasses.replace(options, pseudo_family=args.family)
    structures = [
        read_structure(p, format=args.format, vacuum=args.vacuum) for p in args.structures
    ]
    plan = plan_batch(
        structures,
        options,
        library,
        pseudos=_explicit_pseudos(args),
        functional=args.functional,
        use_family=(args.family or "").lower() != "none",
        settings=args.settings,
        own_cutoffs=args.own_cutoffs,
        flow=_flow_of(args) if args.flow else None,
    )
    for item in plan.items:
        about = item_summary(item)
        state = "ready" if item.ok else "left out"
        print(
            f"{item.label:<24} {about['atoms']:>4} atoms  {about['cutoffs']:<14} "
            f"{about['kpoints']:<10} {about['steps']}  {state}"
        )
        for step, issue in item.issues:
            print(f"  {step + ': ' if step else ''}{issue}  ({issue.code})", file=sys.stderr)
    if not plan.runnable:
        print("error: no structure of the batch can run.", file=sys.stderr)
        return 1
    if args.dry_run:
        return 0
    spec = RunSpec(
        nprocs=args.nprocs or cfg.default_nprocs,
        npool=args.npool,
        omp_threads=args.threads,
        timeout_s=args.timeout,
    )
    with Project.open_or_create(args.project) as project:
        name = args.name or f"{plan.runnable[0].label} and others"
        batch_id = add_batch(project, name, plan, spec, md5=library.md5)
        print(f"project {project.name}: batch {batch_id[:8]} ({len(plan.runnable)} runs)")
        code = _run_batch(project, batch_id, cfg, library)
    return code or (0 if len(plan.runnable) == len(plan.items) else 1)


def _run_batch(project: Project, batch_id: str, cfg: Config, library: PseudoLibrary) -> int:
    from pwgui.core.batch import run_batch

    def changed(record: CalculationRecord | WorkflowRecord, error: str) -> None:
        print(f"{record.label}: {record.status}{': ' + error if error else ''}", file=sys.stderr)

    try:
        run_batch(project, batch_id, cfg, library, on_change=changed)
    except KeyboardInterrupt:
        print(
            "interrupted: the runs already started go on; start the others with\n"
            f"  pwgui batch continue {batch_id[:8]} --project {project.root}",
            file=sys.stderr,
        )
        return 130
    return _show_batch(project, batch_id)


def _show_batch(project: Project, batch_id: str) -> int:
    """Print the batch's runs; 1 if one failed or was cancelled."""
    from pwgui.core.project.store import WorkflowRecord

    failed = False
    for record in project.batch_members(batch_id):
        first = (
            project.workflow_steps(record.id)[0] if isinstance(record, WorkflowRecord) else record
        )
        energy = f"E = {first.energy_ev:.6f} eV" if first.energy_ev is not None else ""
        print(f"{record.id[:8]}  {record.label:<24} {record.status:<10} {energy}".rstrip())
        failed = failed or record.status in ("failed", "cancelled")
    return 1 if failed else 0


def _run_and_report(
    args: argparse.Namespace,
    calc: PwCalculation,
    cfg: Config,
    spec: RunSpec,
    echo: Callable[[str], None] | None,
    project: Project | None,
) -> int:
    from pwgui.core.qe.pw_out import diagnose_run
    from pwgui.core.qe.results import read_pw_xml
    from pwgui.core.run.local import run_pw, submit

    calc_id = None
    workdir = args.workdir
    if project is not None:
        calc_id = project.add_calculation(calc, args.label)
        workdir = project.calc_dir(calc_id)
        project.mark_submitted(calc_id, spec, "running")
        print(f"project {project.name}: calculation {calc_id}", file=sys.stderr)
    if args.detach:
        try:
            job = submit(calc, workdir, cfg, spec, name=args.label or calc.structure.label)
        except BaseException:
            if project is not None and calc_id is not None:
                project.set_status(calc_id, "failed")
            raise
        print(f"started in {job.workdir}")
        how = f"--project {args.project}" if project is not None else str(job.workdir)
        print(f"  follow: tail -f {job.stdout_path}", file=sys.stderr)
        print(f"  status: pwgui jobs list {how}", file=sys.stderr)
        return 0
    print(f"running in {workdir}", file=sys.stderr)
    try:
        result = run_pw(calc, workdir, cfg, spec, on_line=echo)
    except KeyboardInterrupt:  # Ctrl+C: run_pw's process group is ours, it gets the signal too
        print("interrupted", file=sys.stderr)
        if project is not None and calc_id is not None:
            project.set_status(calc_id, "cancelled")
        return 130
    results = None
    if result.ok and result.xml_path is not None:
        results = read_pw_xml(result.xml_path, pbc=calc.structure.pbc, pw_out=result.stdout_path)
    diagnoses = diagnose_run(result)
    if project is not None and calc_id is not None:
        project.record_result(calc_id, result, results, diagnoses)
    print(f"command: {shlex.join(result.command)}", file=sys.stderr)
    for note in result.notes:
        print(f"warning: {note}", file=sys.stderr)
    for d in diagnoses:
        print(f"diagnosis: {d.message} [{d.code}]\n  fix: {d.suggestion}", file=sys.stderr)
    if not result.ok:
        print(f"error: pw.x {result.summary()} (see {result.stdout_path})", file=sys.stderr)
        return 1
    if results is None:
        print(f"error: pw.x finished but wrote no XML in {workdir}.", file=sys.stderr)
        return 1
    print(f"{calc.structure.label or calc.structure.formula}: {result.summary()}")
    for line in results.summary_lines():
        print(f"  {line}")
    return 0 if results.converged else 2


def _plan_workflow(args: argparse.Namespace, calc: PwCalculation) -> Workflow:
    from pwgui.core.workflow.recipes import parse_properties, plan_workflow

    name = getattr(args, "label", "") or ""  # `export` has no --label
    if args.study:
        from pwgui.core.workflow.studies import plan_study

        if args.properties:
            raise PwguiError("--study runs a scan of its own: leave out --properties.")
        return plan_study(calc, _calc_options_for_study(args), name)
    return plan_workflow(calc, parse_properties(args.properties), _post_options(args), name=name)


def _post_options(args: argparse.Namespace) -> PostOptions:
    """The settings of the steps after the SCF."""
    from pwgui.core.qe.options import PostOptions

    projections = tuple(s.strip() for s in (args.wannier_projections or "").split(";") if s.strip())
    defaults = PostOptions()
    return PostOptions(
        hp_q_spacing=args.q_spacing,
        hp_conv_thr_chi=args.conv_thr_chi,
        optics_kspacing=args.optics_kspacing,
        phonon_qspacing=args.phonon_qspacing,
        phonon_tr2=args.phonon_tr2,
        phonon_mixing=args.phonon_mixing,
        phonon_asr=args.phonon_asr,
        transport_kspacing=args.transport_kspacing,
        fermi_kspacing=args.fermi_kspacing,
        gw_kspacing=args.gw_kspacing,
        gw_nbnd=args.gw_bands,
        gw_block_ry=args.gw_block,
        gw_valence=args.gw_range[0],
        gw_conduction=args.gw_range[1],
        gw_check=args.gw_check,
        mobility_carriers=args.mobility_carriers,
        mobility_temperatures=args.mobility_temperatures,
        mobility_fine_kspacing=args.mobility_fine_kspacing,
        mobility_window_ev=args.mobility_window,
        mobility_concentration_cm3=args.mobility_concentration
        or defaults.mobility_concentration_cm3,
        mobility_sheet_cm2=args.mobility_concentration or defaults.mobility_sheet_cm2,
        mobility_hall=args.mobility_hall,
        mobility_impurities_cm3=args.mobility_impurities,
        mobility_impurity_charge=args.mobility_impurity_charge,
        supercond_muc=args.supercond_muc,
        supercond_gap=args.supercond_gap,
        supercond_temperatures=args.supercond_temperatures,
        supercond_fine_kspacing=args.supercond_fine_kspacing,
        supercond_fine_qspacing=args.supercond_fine_qspacing,
        supercond_smearing_ev=args.supercond_smearing,
        supercond_window_ev=args.supercond_window,
        bse_valence=args.bse_range[0],
        bse_conduction=args.bse_range[1],
        bse_solver=args.bse_solver,
        bse_wmax_ev=args.bse_wmax,
        bse_broadening_ev=args.bse_broadening,
        transport_temperatures=args.transport_temperatures,
        eels_q=(args.eels_q[0], args.eels_q[1], args.eels_q[2]),
        tddfpt_itermax=args.tddfpt_iterations,
        tddfpt_wmax_ev=args.tddfpt_wmax,
        solvent_model=args.solvent_model,
        solvent_permittivity=args.solvent_permittivity,
        solvent_surface_tension=args.solvent_surface_tension,
        solvent_pressure=args.solvent_pressure,
        solvent_relax=args.solvent_relax,
        optics_wmax_ev=args.optics_wmax,
        optics_smear_ev=args.optics_smear,
        wannier_mode="projections"
        if projections and args.wannier_mode == "auto"
        else args.wannier_mode,
        wannier_num_wann=args.wannier_num_wann,
        wannier_kspacing=args.wannier_kspacing,
        wannier_fit=not args.wannier_no_fit,
        wannier_projections=projections,
    )


def _hubbard(text: str | None, projector: str) -> HubbardSpec | None:
    """``--hubbard Fe1-3d=4.3,O-2p=0``: U (eV) by kind and manifold."""
    from pwgui.core.qe.pw_input import HubbardSpec

    if not text:
        return None
    u: dict[tuple[str, str], float] = {}
    for item in text.split(","):
        key, sep, value = item.strip().partition("=")
        kind, dash, manifold = key.strip().partition("-")
        try:
            number = float(value)
        except ValueError:
            number = None
        if not (sep and dash and kind and manifold) or number is None:
            raise PwguiError(
                f"--hubbard {item.strip()!r}: expected KIND-MANIFOLD=U in eV, e.g. Fe1-3d=4.3."
            )
        u[(kind, manifold)] = number
    return HubbardSpec(projector, u)


def _scan_options(text: str | None) -> ScanOptions:
    from pwgui.core.qe.options import SCAN_PARAMETERS, ScanOptions

    if not text:
        return ScanOptions()
    wanted = [t.strip() for t in text.split(",") if t.strip()]
    unknown = [t for t in wanted if t not in SCAN_PARAMETERS]
    if unknown:
        raise PwguiError(f"--scan: unknown {', '.join(unknown)}; use {', '.join(SCAN_PARAMETERS)}.")
    return ScanOptions(convergence=tuple(wanted))  # type: ignore[arg-type]


def _calc_options_for_study(args: argparse.Namespace) -> CalcOptions:
    """The options a study needs from the command line (precision, k-spacing, scan)."""
    from pwgui.core.qe.options import CalcOptions, NebOptions
    from pwgui.core.structure.io import read_structure

    return CalcOptions(
        precision=args.precision,
        kspacing=args.kspacing,
        study=args.study,
        scan=dataclasses.replace(
            _scan_options(args.scan),
            volume_range=args.volume_range,
            volume_points=args.volume_points,
            strain_magnitudes=tuple(_numbers(args.strains, "--strains")),
            phonon_supercell=tuple(args.supercell) if args.supercell else None,
            phonon_width=args.supercell_width,
            phonon_displacement=0.01 if args.displacement is None else args.displacement,
            conductivity_displacement=0.03 if args.displacement is None else args.displacement,
            conductivity_runs=args.displaced_runs,
            neb=NebOptions(
                images=args.images,
                climbing=not args.no_climbing,
                interpolation=args.interpolation,
                fmax_ev_ang=args.path_threshold,
                max_steps=args.path_steps,
            ),
            neb_final=read_structure(args.final, vacuum=args.vacuum)
            if args.final is not None
            else None,
            neb_keep_order=args.keep_order,
        ),
    )


def _report_step_issues(workflow: Workflow) -> int:
    """Print the issues of every step but the root (:func:`_report_issues` covers it); return
    the number of errors."""
    from pwgui.core.workflow.render import workflow_issues

    root = workflow.root_step.name
    issues = [(step, i) for step, i in workflow_issues(workflow) if step != root]
    for step, issue in issues:
        print(f"{step}: {issue}  ({issue.code})", file=sys.stderr)
    return sum(1 for _, i in issues if i.level == "error")


def _run_workflow(
    args: argparse.Namespace,
    workflow: Workflow,
    cfg: Config,
    spec: RunSpec,
    project: Project | None,
) -> int:
    from pwgui.core.run.workflow import submit_workflow

    if _report_step_issues(workflow):
        print("error: the workflow has errors; not running.", file=sys.stderr)
        return 1
    workflow_id = None
    workdir = args.workdir
    if project is not None:
        workflow_id = project.add_workflow(workflow, args.label)
        workdir = project.workflow_dir(workflow_id)
        project.mark_workflow_submitted(workflow_id, spec, "running")
        print(f"project {project.name}: workflow {workflow_id}", file=sys.stderr)
    try:
        job = submit_workflow(workflow, workdir, cfg, spec, name=args.label or workflow.name)
    except BaseException:
        if project is not None and workflow_id is not None:
            project.set_workflow_status(workflow_id, "failed")
        raise
    steps = ", ".join(s.name for s in workflow.steps)
    if args.detach:
        print(f"started in {job.workdir} (steps: {steps})")
        how = (
            f"--project {args.project} {workflow_id[:8]}"
            if project is not None and workflow_id is not None
            else str(job.workdir)
        )
        print(f"  status: pwgui workflow show {how}", file=sys.stderr)
        return 0
    print(f"running in {job.workdir} (steps: {steps})", file=sys.stderr)
    try:
        _follow_workflow(job, quiet=args.quiet)
    except KeyboardInterrupt:
        job.cancel()
        job.wait()
        print("interrupted", file=sys.stderr)
    if project is not None and workflow_id is not None:
        _record_workflow(project, workflow_id)
    _print_steps(job)
    if workflow.study is not None and workflow.study.kind == "convergence":
        _print_convergence(job.workdir)
    elif workflow.study is not None and workflow.study.kind == "eos":
        _print_eos(job.workdir)
    elif workflow.study is not None and workflow.study.kind == "elastic":
        _print_elastic(job.workdir)
    elif workflow.study is not None and workflow.study.kind == "neb":
        _print_neb(job.workdir)
    elif workflow.study is not None and workflow.study.kind == "phonopy":
        _print_phonons(job.workdir)
    elif workflow.study is not None and workflow.study.kind == "qha":
        _print_expansion(job.workdir)
    elif workflow.study is not None and workflow.study.kind == "phono3py":
        from pwgui.cli import conductivity as conductivity_cli

        conductivity_cli.show(job.workdir)
    if any(s.kind == "hp" for s in workflow.steps):
        _print_hubbard(job.workdir)
    if any(s.kind == "matdyn" for s in workflow.steps):
        _print_phonons(job.workdir)
    if any(s.options.get("vibrations") for s in workflow.steps):
        _print_vibrations(job.workdir)
    if any(s.kind == "environ" for s in workflow.steps):
        _print_solvation(job.workdir)
    if any(s.kind == "gw" for s in workflow.steps):
        _print_gw(job.workdir)
    if any(s.kind == "mob" for s in workflow.steps):
        _print_mobility(job.workdir)
    if any(s.kind == "a2f" for s in workflow.steps):
        _print_supercond(job.workdir)
    if any(s.kind == "bse" for s in workflow.steps):
        _print_bse(job.workdir)
    state = job.status()
    return 0 if state == "done" else 130 if state == "cancelled" else 1


def _print_hubbard(workdir: Path) -> None:
    from pwgui.core.workflow.hubbard import load_hubbard

    data = load_hubbard(workdir)
    if data.result is None:
        print(f"Hubbard U: {data.error}", file=sys.stderr)
        return
    mesh = "x".join(map(str, data.q_mesh)) if data.q_mesh else "?"
    print(f"Hubbard U (hp.x, {mesh} q-points):")
    for kind, u in data.result.u_by_kind().items():
        sites = ", ".join(str(s.site) for s in data.result.sites if s.kind == kind)
        print(f"  {kind:<4} {u:8.3f} eV   (sites {sites})")
    for note in data.notes:
        print(f"note: {note}", file=sys.stderr)
    hubbard = data.hubbard
    if hubbard is not None:
        print(
            "For a DFT+U calculation (--hubbard "
            + ",".join(f"{k}-{m}={u:g}" for (k, m), u in sorted(hubbard.u.items()))
            + "):"
        )
        print(f"  HUBBARD {{{hubbard.projector}}}")
        for (kind, manifold), u in sorted(hubbard.u.items()):
            print(f"  U {kind}-{manifold} {u:g}")


def _print_phonons(workdir: Path) -> None:
    from pwgui.core.workflow.phonon_data import load_phonons

    data = load_phonons(workdir)
    if data.error:
        print(f"Phonons: {data.error}", file=sys.stderr)
    if data.dispersion is not None:
        mesh = "x".join(map(str, data.q_mesh)) if data.q_mesh else "?"
        low, high = data.dispersion.range_cm1
        how = f"phonopy, {mesh} supercell" if data.supercell else f"ph.x, {mesh} q-points"
        print(f"Phonons ({how}): {low:.1f} to {high:.1f} cm-1")
        if data.dispersion.imaginary:
            print("  imaginary modes (negative): the structure is not at a minimum")
        if data.dispersion.epsilon is not None:
            trace = float(data.dispersion.epsilon.trace()) / 3
            print(f"  dielectric constant (electronic, average): {trace:.3f}")
    if data.thermo is not None:
        t = data.thermo
        print(f"  zero-point energy {1000 * t.zero_point:.2f} meV/cell")
        print("      T (K)   F_vib (meV)   S (meV/K)   Cv (meV/K)")
        for i in (j for j, x in enumerate(t.temperatures) if x in (100, 300, 600, 1000)):
            print(
                f"  {t.temperatures[i]:9g}   {1000 * t.free_energy[i]:11.2f}"
                f"   {1000 * t.entropy[i]:9.4f}   {1000 * t.heat_capacity[i]:10.4f}"
            )
    elif data.thermo_note:
        print(f"note: {data.thermo_note}", file=sys.stderr)
    for note in data.notes:
        print(f"note: {note}", file=sys.stderr)


def _print_expansion(workdir: Path) -> None:
    from pwgui.core.workflow.quasiharmonic import load

    data = load(workdir)
    result = data.result
    if result is None:
        print(f"Thermal expansion: {data.error}", file=sys.stderr)
    else:
        cells = "x".join(map(str, data.supercell))
        print(f"Thermal expansion ({len(data.points)} volumes, {cells} supercells):")
        print(f"  without vibrations: V {result.static_volume:.4f} A^3/cell")
        print("      T (K)   V (A^3)   alpha_V (1e-6/K)   B (GPa)   Cp (meV/K)")
        for i, t in enumerate(result.temperatures):
            if t in (0, 100, 300, 600, 1000):
                print(
                    f"  {t:9g}   {result.volume[i]:7.4f}   {1e6 * result.expansion[i]:16.3f}"
                    f"   {result.bulk_modulus[i]:7.2f}   {1000 * result.heat_capacity_p[i]:10.4f}"
                )
    for note in data.notes:
        print(f"note: {note}", file=sys.stderr)


def _print_mobility(workdir: Path) -> None:
    from pwgui.core.workflow.mobility_data import load_mobility

    data = load_mobility(workdir)
    if not data.carriers:
        print(f"Mobility: {data.error}", file=sys.stderr)
        return
    mesh = "x".join(str(n) for n in data.fine_mesh) if data.fine_mesh else "?"
    limits = "Phonon-limited mobility"
    if data.impurities_cm3:
        limits = f"Mobility with phonons and {data.impurities_cm3:.3g} ionized impurities per cm³"
    print(f"{limits} (EPW, {mesh} fine mesh), cm²/Vs averaged over directions")
    hall = any(m.hall_factor is not None for m in data.carriers)
    print("  carrier       T (K)    mobility       SERTA" + ("  Hall fact.  Hall mob." * hall))
    for m in data.carriers:
        for i, t in enumerate(m.temperatures):
            line = f"  {m.carrier:<10} {t:8.1f} {m.average[i]:11.4g} {m.average_serta[i]:11.4g}"
            if m.hall_factor is not None and m.hall_mobility is not None:
                line += f" {m.hall_factor[i]:11.3g} {m.hall_mobility[i]:10.4g}"
            print(line)
    for note in data.notes:
        print(f"note: {note}", file=sys.stderr)


def _print_supercond(workdir: Path) -> None:
    from pwgui.core.workflow.supercond_data import load_supercond

    data = load_supercond(workdir)
    estimate = data.estimate()
    if data.spectrum is None or estimate is None:
        print(f"Superconductivity: {data.error}", file=sys.stderr)
        return
    print(f"Superconductivity (EPW), μ* = {data.muc:g}")
    print(f"  λ                    {data.spectrum.coupling:8.3f}")
    print(f"  ω_log                {estimate.omega_log_mev:8.3f} meV")
    print(f"  Tc, McMillan         {estimate.mcmillan:8.3f} K")
    print(f"  Tc, Allen–Dynes      {estimate.allen_dynes:8.3f} K")
    if data.tc:
        print(f"  Tc, isotropic        {data.tc:8.3f} K (Eliashberg equation)")
    if data.gap_ratio is not None:
        print(f"  2Δ/k_BTc             {data.gap_ratio:8.3f}")
    if data.gaps:
        print(f"  {data.mode} gap (meV)")
        print("     T (K)       gap    lowest   highest")
        for g in data.gaps:
            mark = "" if g.converged else "  not converged"
            print(f"  {g.temperature:8.3f} {g.gap:9.4f} {g.lowest:9.4f} {g.highest:9.4f}{mark}")
    for note in data.notes:
        print(f"note: {note}", file=sys.stderr)


def _print_bse(workdir: Path) -> None:
    from pwgui.core.workflow.bse_data import load_bse

    data = load_bse(workdir)
    if data.spectrum is None:
        print(f"BSE: {data.error}", file=sys.stderr)
        return
    print("Absorption with excitons (Yambo, Bethe-Salpeter equation)")
    print(f"  strongest absorption     {data.peak_ev:8.3f} eV (without excitons "
          f"{data.peak_ip_ev:.3f})")  # fmt: skip
    if data.direct_gap_ev is not None:
        print(f"  direct GW gap (mesh)     {data.direct_gap_ev:8.3f} eV")
    if data.excitons is not None:
        print(f"  lowest exciton           {data.excitons.lowest:8.3f} eV")
        if data.excitons.lowest_bright is not None:
            print(f"  lowest bright exciton    {data.excitons.lowest_bright:8.3f} eV")
        if data.binding_ev is not None:
            print(f"  binding energy           {data.binding_ev:8.3f} eV")
    for note in data.notes:
        print(f"note: {note}", file=sys.stderr)


def _print_exciton(args: argparse.Namespace, workdir: Path) -> int:
    from pwgui.core.qe.exciton import HOLE_DISTANCE_ANG, hole_position
    from pwgui.core.workflow.exciton import (
        exciton_wavefunction,
        exciton_weights,
        load_exciton_run,
        wavefunction_notes,
    )
    from pwgui.core.workflow.gw_data import SPINS

    cfg = Config.load()
    run = load_exciton_run(workdir)
    weights = exciton_weights(run, args.state, cfg)
    print(f"Exciton {args.state} at {weights.energy_ev:.3f} eV")
    if len(weights.states) > 1:
        print(f"  averaged with its degenerate states {weights.states[0]} to {weights.states[-1]}")
    print("  hole band  electron band  k-point (crystal)            share")
    p = weights.pairs
    rows = list(zip(p.kpoint, p.valence, p.conduction, p.share, strict=True))[:10]
    for i, (k, v, c, share) in enumerate(rows):
        point = " ".join(f"{round(x, 4) + 0.0:8.4f}" for x in run.qp.kpoints[k])
        spin = "" if p.spin is None else f"  spin {SPINS[p.spin[i]]}"
        print(f"  {v:9d}  {c:13d}  {point}  {100 * share:7.1f} %{spin}")
    if args.hole is not None:
        x, y, z = args.hole
    elif args.hole_atom is not None:
        distance = HOLE_DISTANCE_ANG if args.hole_distance is None else args.hole_distance
        x, y, z = hole_position(run.structure, args.hole_atom - 1, distance)
    else:
        return 0
    wave = exciton_wavefunction(run, args.state, (x, y, z), cfg)
    print(f"  mean electron-hole distance {wave.distance_ang:.2f} Å")
    print(f"  wavefunction: {wave.path}")
    for note in wavefunction_notes(run, wave):
        print(f"note: {note}", file=sys.stderr)
    return 0


def _print_gw(workdir: Path) -> None:
    from pwgui.core.workflow.gw_data import CONVERGED_EV, SPINS, k_text, load_gw

    data = load_gw(workdir)
    qp = data.energies
    if qp is None or data.dft_gap is None or data.qp_gap is None:
        print(f"GW: {data.error}", file=sys.stderr)
        return
    mesh = "x".join(map(str, qp.mesh))
    print(f"G0W0 (Yambo, {mesh} k-points, {data.nbnd} bands, {data.block_ry:g} Ry matrix)")
    print("                     DFT (eV)   G0W0 (eV)")
    rows = [("mesh", data.dft_gap, data.qp_gap)]
    if data.bands is not None:
        rows.append(("path", data.bands.dft_gap, data.bands.qp_gap))
    for where, dft, corrected in rows:
        print(f"  gap, {where:<13} {dft.gap_ev:9.3f}   {corrected.gap_ev:9.3f}")
        print(f"  direct gap, {where:<6} {dft.direct_ev:9.3f}   {corrected.direct_ev:9.3f}")
    gap = data.qp_gap
    spins = [f" (spin {SPINS[s]})" if qp.down else "" for s in (gap.vbm_spin, gap.cbm_spin)]
    print(
        f"  on the mesh from {k_text(qp.kpoints[gap.vbm_k])}{spins[0]} to "
        f"{k_text(qp.kpoints[gap.cbm_k])}{spins[1]}; along the path: DFT plus interpolated "
        "corrections"
    )
    for check in data.checks:
        print(
            f"  check of {check.parameter:<5} {check.bands:5d} bands {check.block_ry:7g} Ry"
            f" ({check.block_size} G)"
            f"   gap {check.gap_ev:7.3f} eV"
        )
    for parameter, change in data.convergence().items():
        if abs(change) > CONVERGED_EV:
            what = "more bands" if parameter == "bands" else "a larger dielectric matrix"
            print(
                f"warning: the last increase of the {parameter} changed the gap by "
                f"{1000 * change:+.0f} meV: use {what}.",
                file=sys.stderr,
            )
    for note in data.notes:
        print(f"note: {note}", file=sys.stderr)


def _print_vibrations(workdir: Path) -> None:
    from pwgui.core.workflow.vibration_data import load_vibrations

    data = load_vibrations(workdir)
    if data.modes is None:
        print(f"Vibrations: {data.error}", file=sys.stderr)
        return
    print("Vibrations (ph.x at the zone centre, rigid motions removed)")
    print("  mode   cm-1        IR (km/mol)")
    for i, f in enumerate(data.modes.frequencies_cm1):
        ir = "-" if data.modes.infrared is None else f"{data.modes.infrared[i]:.2f}"
        print(f"  {i + 1:4d}   {f:9.2f}   {ir:>10}")
    print(f"  zero-point energy {1000 * data.modes.zero_point_ev:.2f} meV")
    if data.modes.imaginary:
        print("  imaginary modes (negative): the structure is not at a minimum")


def _print_solvation(workdir: Path) -> None:
    from pwgui.core.workflow.solvation_data import (
        load_solvation,
        solvation_rows,
        solvation_summary,
    )

    data = load_solvation(workdir)
    if data.error:
        print(f"Solvation: {data.error}", file=sys.stderr)
        return
    print(f"Solvation (Environ): {solvation_summary(data)}")
    for what, value in solvation_rows(data):
        print(f"  {what:<30} {value}")
    for note in data.notes:
        print(f"note: {note}", file=sys.stderr)


def _print_convergence(workdir: Path) -> None:
    from pwgui.core.workflow.studies import load_convergence

    data = load_convergence(workdir)
    for parameter, scan in data.scans.items():
        print(f"{parameter}:")
        for d in scan.deltas:
            extra = f"  ΔP {d.pressure_gpa:.3f} GPa" if d.pressure_gpa is not None else ""
            mark = "  ok" if d.within else ""
            print(f"  {d.point.label:>14}  ΔE {d.energy_mev_per_atom:8.3f} meV/atom{extra}{mark}")
        print(f"  {scan.message}")
    for note in data.notes:
        print(f"note: {note}", file=sys.stderr)


def _print_elastic(workdir: Path) -> None:
    from pwgui.core.workflow.studies import load_elastic

    data = load_elastic(workdir)
    print(f"{data.space_group}, Laue class {data.laue_class} (standardized conventional frame)")
    fit = data.fit
    if fit is None:
        print(f"no fit: {data.fit_error}")
    else:
        print(f"C (GPa), {fit.independent} independent constants:")
        for row in fit.c:
            print("  " + " ".join(f"{x:9.2f}" for x in row))
        m = fit.moduli
        print(
            f"bulk modulus  K_V {m.bulk_voigt:.2f}  K_R {m.bulk_reuss:.2f}  "
            f"K_H {m.bulk_hill:.2f} GPa"
        )
        print(
            f"shear modulus G_V {m.shear_voigt:.2f}  G_R {m.shear_reuss:.2f}  "
            f"G_H {m.shear_hill:.2f} GPa"
        )
        print(
            f"Young's modulus {m.young_hill:.2f} GPa, Poisson's ratio {m.poisson_hill:.3f}, "
            f"{'stable' if m.stable else 'UNSTABLE'} (smallest eigenvalue "
            f"{min(m.eigenvalues):.2f} GPa)"
        )
        for issue in fit.issues:
            print(f"warning: {issue.message}", file=sys.stderr)
    for note in data.notes:
        print(f"note: {note}", file=sys.stderr)


def _print_neb(workdir: Path) -> None:
    from pwgui.core.workflow.neb_data import load_neb

    data = load_neb(workdir)
    band = data.band
    if band is not None:
        print(f"{'image':>5} {'path':>7} {'E - E1 (eV)':>12} {'error (eV/Å)':>13}")
        rows = zip(band.coordinate, band.relative_ev, band.errors_ev_ang, strict=True)
        for i, (x, energy, error) in enumerate(rows):
            mark = "  saddle" if i == band.saddle else ""
            print(f"{i + 1:5d} {x:7.4f} {energy:12.4f} {error:13.4f}{mark}")
        if band.saddle is None:
            print("no barrier: an end of the path is its highest point")
        else:
            print(f"barrier: {band.forward_ev:.3f} eV forward, {band.backward_ev:.3f} eV backward")
        print(f"reaction energy: {band.reaction_ev:+.3f} eV")
    for note in data.notes:
        print(note)


def _print_eos(workdir: Path) -> None:
    import numpy as np

    from pwgui.core.workflow.studies import eos_structure, load_eos

    data = load_eos(workdir)
    nat = data.nat
    print(f"{'V (Å³/atom)':>12} {'E (eV/atom)':>15} {'P (GPa)':>9}")
    for p in data.points:
        pressure = f"{p.pressure_gpa:9.3f}" if p.pressure_gpa is not None else f"{'—':>9}"
        print(f"{p.volume / nat:12.4f} {p.energy_ev / nat:15.6f} {pressure}")
    fit = data.fit
    if fit is None:
        print(f"no fit: {data.fit_error}")
    else:
        lengths = ", ".join(f"{x:.4f}" for x in np.linalg.norm(eos_structure(data).cell, axis=1))
        print(
            f"Birch-Murnaghan: V0 = {fit.v0:.4f} Å³ ({fit.v0 / nat:.4f} Å³/atom), "
            f"B0 = {fit.b0_gpa:.2f} GPa, B' = {fit.b_prime:.2f}, "
            f"rms {fit.rms_mev_per_atom:.3f} meV/atom"
        )
        print(f"  cell lengths at V0: {lengths} Å")
        for issue in fit.issues:
            print(f"warning: {issue.message}", file=sys.stderr)
    for note in data.notes:
        print(f"note: {note}", file=sys.stderr)


def _follow_workflow(job: WorkflowJob, quiet: bool = False, poll_s: float = 0.2) -> None:
    """Wait for the workflow, printing each step's state when it changes."""
    import time

    from pwgui.core.remote.jobs import RemoteJob

    if isinstance(job, RemoteJob):  # each look is a Slurm query: at the profile's interval
        poll_s = float(job.profile.poll_interval_s)

    seen: dict[str, str] = {}
    while True:
        if isinstance(job, RemoteJob):
            job.refresh()
        finished = job.finished
        for name, state in job.step_states().items():
            if seen.get(name, "pending") != state and not quiet:
                print(f"step {name}: {state}", file=sys.stderr)
            seen[name] = state
        if finished:
            return
        time.sleep(poll_s)


def _print_steps(job: WorkflowJob) -> None:
    from pwgui.core.codes.registry import PW_PROGRAMS
    from pwgui.core.qe.post_diagnose import diagnose_post
    from pwgui.core.run.retry import retry_lines

    info = job.info()
    print(f"{info.get('name') or job.workdir.name}: workflow {job.status()}  ({job.workdir})")
    for line in retry_lines(info):
        print(f"  {line}")
    progress = job.progress_text()
    entries = info.get("steps", {})
    for name, state in job.step_states().items():
        entry = entries.get(name, {})
        result = job.step_result(name)
        detail = result.summary() if result is not None else entry.get("error", "")
        if state == "running" and progress:
            detail = progress
        print(f"  {name:<10} {entry.get('program', ''):<10} {state:<11} {detail}".rstrip())
        if result is not None and entry.get("program") not in PW_PROGRAMS:
            for d in diagnose_post(result):
                print(f"    {d.message} {d.suggestion}")


def _record_workflow(project: Project, workflow_id: str) -> None:
    from pwgui.core.run.workflow import check_workflow

    record = project.get_workflow(workflow_id)
    pbc = project.get_structure(record.structure_id).pbc
    job, check = check_workflow(record.workdir, pbc, project.recorded_steps(workflow_id))
    if job is None or check is None:
        project.record_workflow_lost(workflow_id)
    else:
        project.record_workflow(workflow_id, check)


def _cmd_workflow(args: argparse.Namespace) -> int:
    from pwgui.core.project.store import Project
    from pwgui.core.remote.jobs import RemoteJob
    from pwgui.core.run.local import spec_from_dict
    from pwgui.core.run.workflow import attach_workflow, resume_workflow

    project = Project.open(args.project) if args.project is not None else None
    try:
        workflow_id = None
        if project is not None:
            record = project.find_workflow(args.target)
            workflow_id, workdir = record.id, record.workdir
        else:
            workdir = Path(args.target)
        job = attach_workflow(workdir)
        if job is None:
            print(f"error: no workflow in {workdir}.", file=sys.stderr)
            return 1
        if args.action == "exciton":
            return _print_exciton(args, workdir)
        if args.action == "retry":
            retried = _retry_workflow(args, job, project, workflow_id)
            if retried is None:
                return 0
            job = retried
            if args.detach:
                return 0
            _follow_workflow(job, quiet=args.quiet)
        else:
            _connect_remote(job)
        if args.action == "resume":
            kept = [n for n, s in job.step_states().items() if s == "done"]
            job = resume_workflow(workdir, Config.load(), args.timeout)
            if project is not None and workflow_id is not None:
                spec = spec_from_dict(job.info())
                project.mark_workflow_submitted(workflow_id, spec, "running", keep=kept)
            print(f"{workdir}: resumed after {len(kept)} finished steps")
            if args.detach:
                return 0
            _follow_workflow(job, quiet=args.quiet)
        elif args.action == "cancel":
            if job.finished:
                print(f"{workdir}: already {job.status()}")
            else:
                job.cancel()
                print(f"{workdir}: {job.wait(timeout_s=30)}")
        elif isinstance(job, RemoteJob) and not job.submission.complete:
            status = job.poll()
            job.apply_poll(status)
            if status.final:
                job.fetch()
            else:
                job.sync()
        if project is not None and workflow_id is not None:
            _record_workflow(project, workflow_id)
        if args.action != "cancel":
            _print_steps(job)
        return int(args.action in ("resume", "retry") and job.status() != "done")
    finally:
        if project is not None:
            project.close()


def _retry_workflow(
    args: argparse.Namespace, job: WorkflowJob, project: Project | None, workflow_id: str | None
) -> WorkflowJob | None:
    """Print what the changed workflow would keep and run, and with ``--yes`` run it."""
    from pwgui.core.qe.pw_setup import apply_settings
    from pwgui.core.run.local import spec_from_dict
    from pwgui.core.run.retry import failures, retry_plan, retry_workflow
    from pwgui.core.workflow.recipes import parse_properties, plan_from_options
    from pwgui.core.workflow.revise import (
        plan_lines,
        rebuild,
        suggested_fix,
        with_setting,
        workflow_options,
    )

    old = job.workflow()
    options, notes = workflow_options(old)
    spec = spec_from_dict(job.info())
    found = failures(job)
    for step, diagnosis in found:
        print(f"{step}: {diagnosis.message} {diagnosis.suggestion}", file=sys.stderr)
    if args.fix:
        fix = suggested_fix([d for _, d in found], options, spec)
        options, spec = fix.options, fix.spec
        notes += fix.notes or ["No setting is known to help: choose one with --set or --option."]
    for note in notes:
        print(f"note: {note}", file=sys.stderr)
    for text in args.step_settings:
        options = with_setting(options, text)
    if args.properties:
        options = dataclasses.replace(options, properties=tuple(parse_properties(args.properties)))
    given = {"nprocs": args.nprocs, "npool": args.npool, "timeout_s": args.timeout}
    spec = dataclasses.replace(spec, **{k: v for k, v in given.items() if v is not None})
    calc = apply_settings(rebuild(old.root, options), args.settings)
    workflow = plan_from_options(calc, options, old.name)
    plan = retry_plan(job, workflow, spec)
    print("\n".join(plan_lines(plan)))
    if not args.yes:
        print("Nothing was started: add --yes to run it.", file=sys.stderr)
        return None
    _connect_remote(job)
    retried = retry_workflow(job.workdir, workflow, Config.load(), spec)
    if project is not None and workflow_id is not None:
        project.record_retry(workflow_id, workflow, plan.record())
        kept = [n for n in plan.kept if n not in plan.reread]
        project.mark_workflow_submitted(workflow_id, spec, "running", keep=kept)
    print(f"{job.workdir}: started")
    return retried


def _job_line(job: LocalJob, name: str = "") -> str:
    import time

    from pwgui.core.remote.jobs import RemoteJob

    info = job.info()
    state = job.status()
    start = info.get("started") or info.get("submitted")
    end = info.get("finished") or (time.time() if start is not None else None)
    took = f"{float(end) - float(start):8.1f} s" if start is not None and end else " " * 10
    name = name or info.get("name") or "-"
    if info.get("kind") == "workflow" and info.get("current"):
        name = f"{name} · {info['current']}"  # the step running now
    where = str(job.workdir)
    if isinstance(job, RemoteJob):
        job_id = job.submission.job_id
        cluster = job.submission.cluster
        where += f"  [{job.submission.profile}:{job_id}" + (f"@{cluster}]" if cluster else "]")
    return f"  {state:<11} {took}  {name:<24} {where}"


def _connect_remote(job: LocalJob) -> None:
    """Open the shared connection for an explicit CLI action (the terminal may prompt)."""
    from pwgui.core.remote.jobs import RemoteJob

    if isinstance(job, RemoteJob):
        job.connection.connect()


def _job_workdir(project_path: Path | None, target: str) -> Path | None:
    if project_path is None:
        return Path(target)
    from pwgui.core.project.store import Project

    with Project.open(project_path) as p:
        kind, ident = p.resolve(target)
        if kind == "workflow":
            return p.get_workflow(ident).workdir
        if kind == "calculation":
            c = p.get_calculation(ident)  # a step stops with its workflow
            return c.workdir if c.workflow_id is None else p.workflow_dir(c.workflow_id)
        print(f"error: {target} is a structure, not a run.", file=sys.stderr)
        return None


def _cmd_jobs(args: argparse.Namespace) -> int:
    from pwgui.core.project.store import Project
    from pwgui.core.remote.jobs import RemoteJob, is_remote
    from pwgui.core.run.local import attach

    action = args.action or "list"
    project_path = getattr(args, "project", None)
    if action in ("cancel", "sync", "fetch"):
        workdir = _job_workdir(project_path, args.target)
        if workdir is None:
            return 1
        job = attach(workdir)
        if job is None:
            print(f"error: no job in {workdir}.", file=sys.stderr)
            return 1
        if action in ("sync", "fetch") and not isinstance(job, RemoteJob):
            print(f"error: {workdir} is a local job, not a remote mirror.", file=sys.stderr)
            return 1
        _connect_remote(job)
        if action == "sync":
            assert isinstance(job, RemoteJob)
            job.sync()
            status = job.poll()
            job.apply_poll(status)
            if status.disconnected:
                print(f"{workdir}: {status.message}", file=sys.stderr)
                return 1
            print(_job_line(job))
            return 0
        if action == "fetch":
            assert isinstance(job, RemoteJob)
            job.fetch()
            print(f"{workdir}: fetched from {job.profile.host} (wavefunctions stay on the cluster)")
            return 0
        if job.finished:
            print(f"{workdir}: already {job.status()}")
            return 0
        job.cancel()
        print(f"{workdir}: {job.wait(timeout_s=30)}")
        return 0
    if project_path is not None:
        with Project.open(project_path) as p:
            # Explicit CLI action: log in for remote mirrors instead of showing them offline.
            for record in p.active_calculations() + p.active_workflows():
                job = attach(record.workdir) if is_remote(record.workdir) else None
                if job is not None:
                    _connect_remote(job)
            sync = p.sync_jobs()
            for calc_id in sync.recorded:
                c = p.get_calculation(calc_id)
                energy = f"  E = {c.energy_ev:.6f} eV" if c.energy_ev is not None else ""
                print(f"recorded {c.id[:8]} {c.label}: {c.status}{energy}")
            for calc_id in sync.lost:
                print(f"lost     {calc_id[:8]}: no job in its directory (marked failed)")
            for record, job in sync.running:
                print(f"{record.id[:8]}{_job_line(job, record.label)}")
            for record in sync.queued:
                print(f"{record.id[:8]}  queued (starts when the project is opened in the GUI)")
            for wf_id in sync.workflows_recorded:
                w = p.get_workflow(wf_id)
                print(f"recorded {w.id[:8]} {w.label}: workflow {w.status}")
            for wf_id in sync.workflows_lost:
                print(f"lost     {wf_id[:8]}: no workflow job in its directory (marked failed)")
            for wf_record, wf_job in sync.workflows_running:
                print(f"{wf_record.id[:8]}{_job_line(wf_job, wf_record.label)}")
            if not (sync.running or sync.queued or sync.workflows_running):
                print(f"{p.name}: no queued or running calculations")
        return 0
    dirs = getattr(args, "workdirs", None) or sorted(
        (d.parent for d in default_runs_dir().glob("*/job.json")), key=lambda d: d.name
    )
    found = [(d, attach(d)) for d in dirs]
    for d, job in found:
        if job is not None and isinstance(job, RemoteJob):
            _connect_remote(job)
        print(_job_line(job) if job is not None else f"  {'no job':<11} {'':10}  {'-':<24} {d}")
    if not found:
        print(f"no jobs in {default_runs_dir()}")
    return 0


def _show_calculation(project: Project, calc_id: str) -> None:
    from pwgui.core.qe.pw_input import input_rows
    from pwgui.core.qe.results import results_table
    from pwgui.core.structure.compare import geometry_change

    c = project.get_calculation(calc_id)
    data = c.results or {}
    print(f"{c.label}  ({c.id})")
    print(f"  status     {c.status}" + (f": {data['summary']}" if data.get("summary") else ""))
    print(f"  directory  {c.workdir}")
    rows = results_table(data)
    if rows:
        print("results:")
        width = max(len(r.label) for r in rows)
        for r in rows:
            print(f"  {r.label:<{width}}  {r.text} {r.unit}".rstrip())
    for d in data.get("diagnoses", []):
        print(f"diagnosis: {d['message']} [{d['code']}]\n  fix: {d['suggestion']}")
    steps = data.get("steps") or []
    if len(steps) > 1:
        print("ionic steps:")
        print(
            f"  {'step':>4}  {'E (eV)':>16}  {'ΔE (eV)':>10}  {'max F (eV/Å)':>12}  {'P (GPa)':>8}"
        )
        previous = None
        for i, s in enumerate(steps, 1):
            delta = "" if previous is None else f"{s['energy_ev'] - previous:+.2e}"
            previous = s["energy_ev"]
            force = s.get("max_force_ev_ang")
            pressure = s.get("pressure_gpa")
            print(
                f"  {i:>4}  {s['energy_ev']:16.6f}  {delta:>10}  "
                f"{'' if force is None else f'{force:12.6f}':>12}  "
                f"{'' if pressure is None else f'{pressure:8.3f}':>8}"
            )
    final_id = data.get("final_structure_id")
    if final_id and final_id != c.structure_id:
        change = geometry_change(
            project.get_structure(c.structure_id), project.get_structure(final_id)
        )
        b, a = change.before, change.after
        print(f"final structure {final_id[:12]}:")
        print(
            f"  a b c        {b[0]:.4f} {b[1]:.4f} {b[2]:.4f} → {a[0]:.4f} {a[1]:.4f} {a[2]:.4f} Å"
        )
        print(
            f"  α β γ        {b[3]:.2f} {b[4]:.2f} {b[5]:.2f} → {a[3]:.2f} {a[4]:.2f} {a[5]:.2f}°"
        )
        print(
            f"  volume       {change.volume_before:.3f} → {change.volume_after:.3f} Å³ "
            f"({change.volume_change:+.2%})"
        )
        print(
            f"  max move     {change.max_displacement:.4f} Å "
            f"(atom {change.max_displacement_atom + 1})"
        )
    print("input:")
    for name, value in input_rows(project.calculation_input(calc_id)):
        print(f"  {name} = {value}")


def _cmd_cluster(args: argparse.Namespace) -> int:
    from pwgui.core.remote.profiles import (
        DEFAULT_RUNTIME_ROOT,
        DEFAULT_WORKROOT,
        ClusterProfile,
    )
    from pwgui.core.remote.ssh import Connection
    from pwgui.core.remote.survey import run_survey

    action = args.action
    if action == "add":
        stored = Config.load_file()
        if args.name in stored.clusters and not args.force:
            raise PwguiError(
                f"cluster {args.name!r} already exists; remove it first or add --force to "
                "replace it."
            )
        profile = ClusterProfile(
            name=args.name,
            host=args.host,
            port=args.port,
            workroot=DEFAULT_WORKROOT if args.workroot is None else args.workroot,
            runtime_root=(DEFAULT_RUNTIME_ROOT if args.runtime_root is None else args.runtime_root),
            setup=tuple(args.setup),
            python="python3" if args.python is None else args.python,
            launcher="srun" if args.launcher is None else args.launcher,
            launcher_flag="-n" if args.launcher_flag is None else args.launcher_flag,
            partition=_opt_str(args.partition),
            account=_opt_str(args.account),
            qos=_opt_str(args.qos),
            time_limit="24:00:00" if args.time_limit is None else args.time_limit,
            ranks_per_node=args.ranks_per_node,
            poll_interval_s=args.poll_interval,
            control_persist=args.control_persist,
        )
        path = stored.with_cluster(profile).save()
        print(f"cluster {profile.name}: {profile.host} (saved to {path})")
        return 0
    if action == "list":
        clusters = Config.load().clusters
        if not clusters:
            print("no clusters configured. Add one with: pwgui cluster add NAME --host HOST")
            return 0
        for profile in sorted(clusters.values(), key=lambda p: p.name):
            print(profile.describe())
        return 0
    if action == "show":
        profile = Config.load().cluster(args.name)
        print(f"cluster {profile.name}:")
        for key, value in profile.to_table().items():
            shown = " ; ".join(value) if key == "setup" else repr(value)
            print(f"  {key:<18} {shown}")
        return 0
    if action == "remove":
        stored = Config.load_file()
        path = stored.without_cluster(args.name).save()
        print(f"removed cluster {args.name} (saved to {path})")
        return 0
    profile = Config.load().cluster(args.name)
    connection = Connection(profile)
    connection.connect()
    if action == "connect":
        print(f"connected to {profile.name} ({profile.host})")
        from pwgui.core.remote.probe import probe_remote_pw

        try:
            pw = probe_remote_pw(connection, profile)
            print(f"pw.x on the login node: {pw.describe()} ({pw.executable})")
        except PwguiError as exc:
            print(f"warning: {exc}", file=sys.stderr)
        return 0
    if action == "install":
        from pwgui.core.remote.runtime import install_runtime

        install_runtime(
            profile,
            connection,
            offline=args.offline,
            on_log=lambda line: print(line, flush=True),
        )
        return 0
    if action == "survey":
        result = run_survey(connection)
        print(result.text, end="" if result.text.endswith("\n") else "\n")
        if result.returncode != 0:
            print(
                f"warning: the survey command exited {result.returncode}; output may be "
                "incomplete.",
                file=sys.stderr,
            )
            return 1
        return 0
    raise PwguiError(f"Unknown cluster action {action!r}.")


def _opt_str(text: str | None) -> str | None:
    return None if text is None else text.strip() or None


def _cmd_project(args: argparse.Namespace) -> int:
    from pwgui.core.project.store import Project
    from pwgui.core.structure.io import read_structure

    if args.action == "create":
        with Project.create(args.path) as p:
            print(f"created project {p.name} in {p.root}")
        return 0
    with Project.open(args.path) as p:
        if args.action == "add":
            for path in args.structures:
                s = read_structure(path)
                print(f"{p.add_structure(s)[:12]}  {s.label or s.formula}  ({path})")
            return 0
        if args.action == "rename":
            kind, ident = p.resolve(args.id)
            if kind == "calculation":
                p.rename_calculation(ident, args.name)
            elif kind == "workflow":
                p.rename_workflow(ident, args.name)
            else:
                p.rename_structure(ident, args.name)
            print(f"renamed {kind} {ident[:12]}")
            return 0
        if args.action == "delete":
            return _project_delete(p, args)
        if args.calc:
            _show_calculation(p, p.find_calculation(args.calc).id)
            return 0
        structures = p.list_structures()
        calcs = [c for c in p.list_calculations() if c.workflow_id is None]
        workflows = p.list_workflows()
        print(f"{p.name}  ({p.root})")
        print(f"structures: {len(structures)}")
        for st in structures:
            parent = f"  from {st.parent_id[:12]}" if st.parent_id else ""
            name = st.label or st.formula
            print(f"  {st.id[:12]}  {name:<24} {st.formula:<12} {st.nat:>4} atoms{parent}")
        print(f"calculations: {len(calcs)}")
        for c in calcs:
            energy = f"E = {c.energy_ev:.6f} eV" if c.energy_ev is not None else ""
            print(f"  {c.id[:8]}  {c.label:<24} {c.status:<10} {energy}")
        if workflows:
            print(f"workflows: {len(workflows)}")
        for w in workflows:
            print(f"  {w.id[:8]}  {w.label:<24} {w.status:<10}")
            for c in p.workflow_steps(w.id):
                energy = f"E = {c.energy_ev:.6f} eV" if c.energy_ev is not None else ""
                print(f"    {c.id[:8]}  {c.step or '':<22} {c.status:<10} {energy}".rstrip())
    return 0


def _project_delete(project: Any, args: argparse.Namespace) -> int:
    ids: dict[str, list[str]] = {"calculation": [], "structure": [], "workflow": []}
    for prefix in args.ids:
        kind, ident = project.resolve(prefix)
        ids[kind].append(ident)
    calc_ids, structure_ids, workflow_ids = ids["calculation"], ids["structure"], ids["workflow"]
    plan = project.plan_deletion(calc_ids, structure_ids, workflow_ids)
    for w in plan.workflows:
        print(f"  workflow    {w.id[:8]}  {w.label}  ({w.workdir})")
    for c in plan.calculations:
        print(f"  calculation {c.id[:8]}  {c.label}  ({c.workdir})")
    for r in plan.structures:
        print(f"  structure   {r.id[:12]}  {r.label or r.formula}")
    for r, why in plan.kept:
        print(f"  kept        {r.id[:12]}  {r.label or r.formula}: {why}")
    if not args.yes:
        print(f"Would delete {plan.summary()}. Add --yes to delete.", file=sys.stderr)
        return 1
    project.delete(calc_ids, structure_ids, workflow_ids)
    print(f"deleted {plan.summary()}")
    return 0


def _pseudo_families(args: argparse.Namespace, library: Any) -> int:
    from pwgui.core.qe.families import (
        FAMILIES,
        coverage,
        family_available,
        family_spec,
        fetch_family_metadata,
        load_family,
    )

    if args.fetch:
        keys = [s.key for s in FAMILIES if s.downloaded] if args.fetch == "all" else [args.fetch]
        for key in keys:
            family = fetch_family_metadata(family_spec(key).key)
            print(f"downloaded {family.spec.label}: {len(family.entries)} elements")
    elements = (
        [e.strip().capitalize() for e in args.elements.split(",") if e.strip()]
        if args.elements
        else None
    )
    width = max(len(s.label) for s in FAMILIES)
    for spec in FAMILIES:
        if not family_available(spec.key):
            print(
                f"{spec.label:<{width}}  {spec.key:<26}  not downloaded "
                f"(pwgui pseudo families --fetch {spec.key})"
            )
            continue
        cov = coverage(library, load_family(spec.key), elements)
        have = cov.summary(elements or list(cov.family.entries)).rsplit(": ", 1)[1]
        modified = f", {len(cov.modified)} modified" if cov.modified else ""
        print(f"{spec.label:<{width}}  {spec.key:<26}  {have}{modified}")
        if elements:
            for element, info in sorted(cov.modified.items()):
                print(
                    f"  warning: {info.path} has the name of the family's {element} file but "
                    "another md5 (modified or regenerated)",
                    file=sys.stderr,
                )
    return 0


def _pseudo_fetch(args: argparse.Namespace) -> int:
    from pwgui.core.qe.family_files import fetch_family_files

    shown = [-1]

    def progress(done: int, total: int) -> None:
        percent = min(100, done * 100 // total) if total else 0
        if percent // 10 != shown[0] // 10:
            shown[0] = percent
            print(f"  {percent:3d}% of {total / 1e6:.0f} MB", file=sys.stderr)

    report = fetch_family_files(args.family, args.dir, progress=progress)
    print(report.summary())
    spec = report.family.spec
    print(f"Cite: {spec.citation}.")
    if args.no_config:
        print(f"Add {report.directory} to pseudos.dirs to use the files.")
        return 0
    stored = Config.load_file()
    updated = stored.with_pseudo_dir(report.directory)
    if updated != stored:
        path = updated.save()
        print(f"Added {report.directory} to pseudos.dirs in {path}.")
    if report.directory.resolve() not in {
        d.expanduser().resolve() for d in Config.load().effective_pseudo_dirs()
    }:
        print(
            f"warning: ${ENV_PSEUDO_DIRS} overrides pseudos.dirs: add {report.directory} there "
            "to use the files.",
            file=sys.stderr,
        )
        return 0
    from pwgui.core.qe.families import coverage
    from pwgui.core.qe.pseudos import PseudoLibrary, default_cache_path

    library = PseudoLibrary(Config.load().effective_pseudo_dirs(), cache=default_cache_path())
    library.refresh()  # index the new files now
    print(coverage(library, report.family).summary())
    return 0


def _cmd_pseudo(args: argparse.Namespace) -> int:
    from pwgui.core.qe.pseudos import PseudoLibrary, default_cache_path

    if args.action == "fetch":
        return _pseudo_fetch(args)

    dirs = tuple(getattr(args, "dirs", None) or Config.load().effective_pseudo_dirs())
    library = PseudoLibrary(dirs, cache=default_cache_path())
    report = library.refresh()
    if args.action == "families":
        return _pseudo_families(args, library)
    if args.action == "scan":
        print(f"{', '.join(str(d) for d in dirs) or '(no directories)'}: {report.summary()}")
        print(
            f"{len(library)} files for {len(library.elements())} elements: "
            + " ".join(library.elements())
        )
        for _path, message in report.errors:
            print(f"warning: {message}", file=sys.stderr)
        return 0
    infos = (
        library.for_element(args.element, functional=args.functional)
        if args.element
        else [
            p
            for p in library.all()
            if not args.functional or (p.functional or "").lower() == args.functional.lower()
        ]
    )
    if not infos:
        what = args.element or "any element"
        print(
            f"No pseudopotentials for {what} in {', '.join(str(d) for d in dirs)}.", file=sys.stderr
        )
        return 1
    width = max(len(p.filename) for p in infos)
    for p in infos:
        print(f"{p.element:<3} {p.filename:<{width}}  {p.describe()}")
    if args.element:
        best = library.choose(args.element, functional=args.functional or "PBE")
        if best is not None:
            print(f"default: {best.filename}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "config":
            return _cmd_config(args)
        if args.command == "codes":
            return _cmd_codes(args)
        if args.command == "cluster":
            return _cmd_cluster(args)
        if args.command == "thermo":
            from pwgui.cli import thermo as thermo_cli

            return thermo_cli.run(args)
        if args.command == "conductivity":
            from pwgui.cli import conductivity as conductivity_cli

            return conductivity_cli.run(args)
        if args.command == "fermi":
            from pwgui.cli import fermi as fermi_cli

            return fermi_cli.run(args)
        if args.command == "md":
            from pwgui.cli import md as md_cli

            return md_cli.run(args)
        if args.command == "compare":
            from pwgui.cli import compare as compare_cli

            return compare_cli.run(args)
        if args.command == "report":
            from pwgui.cli import report as report_cli

            return report_cli.run(args)
        if args.command == "qe-version":
            return _cmd_qe_version(args)
        if args.command == "input":
            return _cmd_input(args)
        if args.command == "export":
            return _cmd_export(args)
        if args.command == "run":
            return _cmd_run(args)
        if args.command == "flow":
            from pwgui.cli import flow as flow_cli

            return flow_cli.run(args)
        if args.command == "batch":
            return _cmd_batch(args)
        if args.command == "project":
            return _cmd_project(args)
        if args.command == "jobs":
            return _cmd_jobs(args)
        if args.command == "workflow":
            return _cmd_workflow(args)
        if args.command == "pseudo":
            return _cmd_pseudo(args)
        if args.command == "doc":
            return _cmd_doc(args)
        if args.command == "info":
            return _cmd_info(args)
        if args.command == "build":
            return _cmd_build(args)
        if args.command == "search":
            return _cmd_search(args)
    except PwguiError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
