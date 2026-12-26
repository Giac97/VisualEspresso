# SPDX-License-Identifier: GPL-3.0-or-later
"""Regenerate the post-processing fixtures in ``tests/data/qe/post/`` with the real programs.

    python tools/make_post_fixtures.py PSEUDO_DIR [--mpirun /usr/lib64/openmpi/bin/mpirun]
                                       [--np 2] [--out tests/data/qe/post] [--only NAME ...]

Each case is a workflow exported as a deck (pseudopotentials copied, ``pseudo_dir =
'../../pseudo'``) and run with its own ``run.sh`` in a temporary directory, so the outputs hold
no local paths; the user's home and the host name are checked anyway. The files the parsers
read go into ``<case>.tar.gz``, laid out as ``steps/<name>/…`` like a workflow directory:

- every step's input, output and ``kpath.json``;
- the ``data-file-schema.xml`` of the SCF and bands steps;
- dos.x's file, projwfc.x's files and pp.x's cube files.

The settings are coarse on purpose (small files); the numbers are pinned in
``tests/unit/qe/test_post_out.py``, ``tests/unit/qe/test_electronic.py``,
``tests/unit/workflow/test_analysis.py`` and ``tests/unit/workflow/test_volumetric.py``: update
them after regenerating. ``pt-o-slab`` needs the Pt and O pslibrary files.
"""

from __future__ import annotations

import argparse
import dataclasses
import io
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from ase import Atoms
from ase.build import bulk, diamond111, fcc111

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_pw_out_fixtures import FE, SI, check_private

from pwgui.config import Config
from pwgui.core.qe import gw
from pwgui.core.qe.kpoints import KGamma
from pwgui.core.qe.options import CalcOptions, NebOptions, PostOptions, ScanOptions, build_pw
from pwgui.core.qe.pseudos import PseudoLibrary
from pwgui.core.run.export import export_workflow_deck
from pwgui.core.run.local import RunSpec, run_environment
from pwgui.core.run.workflow import submit_workflow
from pwgui.core.structure.model import Structure
from pwgui.core.workflow.model import Workflow
from pwgui.core.workflow.recipes import plan_from_options, plan_workflow
from pwgui.core.workflow.render import GW_KINDS

ROOT = Path(__file__).resolve().parents[1]
#: pslibrary 1.0.0 PAW files (tools/fetch_test_pseudos.py)
PT = "Pt.pbe-n-kjpaw_psl.1.0.0.UPF"
OXYGEN = "O.pbe-n-kjpaw_psl.1.0.0.UPF"
#: norm-conserving ONCV (SG15-style, from the pseudo-dojo/ONCV set) for epsilon.x
SI_NC = "Si_ONCV_PBE-1.2.upf"
SI_LDA = "Si.pz-vbc.UPF"
ALUMINIUM = "Al.pbe-n-kjpaw_psl.1.0.0.UPF"
OXYGEN_NC = "O.pbe-dojo04-standard.upf"
HYDROGEN = "H.pbe-dojo04-standard.upf"
HYDROGEN_PAW = "H.pbe-kjpaw_psl.1.0.0.UPF"
CARBON = "C_ONCV_PBE-1.2.upf"
SODIUM = "Na.pbe-spn-kjpaw_psl.1.0.0.UPF"
#: files kept from each step directory (glob patterns)
KEEP = (
    "*.in",
    "*.out",
    "kpath.json",
    "*.dos",
    "*.pdos_*",
    "*.cube",
    # Wannier90 (si-wannier): the inputs, .nnkp and the log and bands of the last step
    "*.win",
    "*.nnkp",
    "*.wout",
    "*_band.dat",
    "*_band.kpt",
    # epsilon.x (si-optics)
    "epsr_*.dat",
    "epsi_*.dat",
    "eels_*.dat",
    "ieps_*.dat",
    # turbo_spectrum.x (ch4-tddfpt, si-eels)
    "*.plot_chi.dat",
    "*.plot_eps.dat",
    "*.plot_S.dat",
    # BoltzTraP2 (si-transport): the interpolation and the coefficients
    "*.bt2",
    "interpolation.condtens",
    # bader (na2o-bader)
    "ACF.dat",
    "*_band.labelinfo.dat",
    # phonons (si-phonons)
    "*.fc",
    "*.modes",
    "*.phdos",
    # vibrations (h2o-vibrations): ph.x's matrix at Γ
    "pwgui.dyn",
    # the reaction path (h3-neb): images, energies, interpolated profile
    "pwgui.path",
    "pwgui.dat",
    "pwgui.int",
    # Yambo (si-gw): the quasiparticle tables and the reports that mark success
    "l_p2y",
    "r_setup",
    "r-qp_*",
    "o-qp.qp",
    "r-eh_*",  # its warnings matter: DFT energies used instead of the GW run's
    "o-eh.eps_q1_*",
    "o-sorted.exc_qpt1_E_sorted",
    # EPW (si-mobility): the Wannier Hamiltonian gives the band edges
    "pwgui.dyn0",
    "pwgui_hr.dat",
    # Eliashberg equations (al-supercond): alpha2F, the gap's distribution
    "pwgui.a2f",
    "pwgui.imag_aniso_gap0_*",
)
#: steps whose XML is kept
KEEP_XML = (
    *("scf", "bands", "wbands", "tnscf", "initial", "final", "gwnscf", "gwbands"),
    *("solvvac", "solvent", "disp_001", "fsnscf"),
)


def with_parameters(workflow: Workflow, step: str, namelist: str, values: Mapping[str, Any]):
    """The workflow with extra namelist values for one post-processing step."""
    steps = []
    for s in workflow.steps:
        if s.name == step:
            options = dict(s.options)
            options["parameters"] = {namelist: dict(values)}
            s = dataclasses.replace(s, options=options)
        steps.append(s)
    return dataclasses.replace(workflow, steps=tuple(steps))


def coarse(workflow: Workflow, window: tuple[float, float] | None = None) -> Workflow:
    """A 0.05 eV energy step for dos.x and projwfc.x, and an energy window (eV) if given:
    smaller files."""
    values: dict[str, Any] = {"DeltaE": 0.05}
    if window is not None:
        values.update(Emin=window[0], Emax=window[1])
    names = {s.name for s in workflow.steps}
    if "dos" in names:
        workflow = with_parameters(workflow, "dos", "dos", values)
    if "pdos" in names:
        workflow = with_parameters(workflow, "pdos", "projwfc", values)
    return workflow


def cases(lib: PseudoLibrary) -> dict[str, Callable[[], Workflow]]:
    def si() -> Workflow:
        s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
        options = CalcOptions(
            precision="low",
            occupations="fixed",
            kspacing=0.5,
            overrides={"system": {"ecutwfc": 20.0, "ecutrho": 80.0}},
            post=PostOptions(path_density=8.0, nscf_kspacing=0.3),
        )
        calc = build_pw(s, {"Si": lib.get(SI)}, options)
        props = ["bands", "dos", "pdos", "charge_density"]
        return coarse(plan_workflow(calc, props, options.post, name="Si"))

    def fe() -> Workflow:
        atoms = bulk("Fe", "bcc", a=2.83)
        atoms.set_initial_magnetic_moments([2.5])
        options = CalcOptions(
            precision="low",
            kspacing=0.4,
            overrides={"system": {"ecutwfc": 25.0, "ecutrho": 200.0}},
            post=PostOptions(path_density=6.0, nscf_kspacing=0.35),
        )
        calc = build_pw(Structure.from_ase(atoms, label="Fe"), {"Fe": lib.get(FE)}, options)
        props = ["bands", "dos", "pdos", "spin_density"]
        # without the 3s/3p semicore states (E_F is near 17.7 eV)
        return coarse(plan_workflow(calc, props, options.post, name="Fe"), (5.0, 25.0))

    def si_slab() -> Workflow:
        atoms = diamond111("Si", size=(1, 1, 4), a=5.431, vacuum=7.0)
        options = CalcOptions(
            precision="low",
            kspacing=0.4,
            overrides={"system": {"ecutwfc": 15.0, "ecutrho": 60.0}},
        )
        s = Structure.from_ase(atoms, label="Si(111)")
        calc = build_pw(s, {"Si": lib.get(SI)}, options)
        return plan_workflow(calc, ["work_function"], name="Si(111)")

    def pt_o_slab() -> Workflow:
        # Pt(111) with O on one side: the dipole correction (Auto) splits the vacuum, and the
        # two sides' work functions differ (M3 WP5)
        from pwgui.core.structure.sites import AdsorbateSpec, add_adsorbate
        from pwgui.core.structure.surface import SlabSpec, build_slab

        pt = Structure.from_ase(bulk("Pt", "fcc", a=3.97), label="Pt")
        slab = build_slab(pt, SlabSpec("111", layers=3, vacuum=14.0))
        s = add_adsorbate(slab, AdsorbateSpec("O", site=2))  # the fcc hollow
        # ecutwfc as the pseudopotentials suggest (Low): at 25 Ry, O's charge transfer and so
        # the sign of the surface dipole come out wrong. A lower ecutrho keeps the cube small.
        options = CalcOptions(
            precision="low",
            kspacing=0.4,
            ecutrho_ry=200.0,
            properties=("work_function",),
        )
        calc = build_pw(s, {"Pt": lib.get(PT), "O": lib.get(OXYGEN)}, options)
        return plan_workflow(calc, ["work_function"], name="Pt(111)/O")

    def si_wannier() -> Workflow:
        # the four bond-centred Wannier functions of Si's valence bands (SCDM, isolated); few
        # iterations and a coarse mesh keep the files small (M5 WP7)
        s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
        post = PostOptions(path_density=6.0, wannier_kspacing=0.6, wannier_win={"num_iter": 60})
        options = CalcOptions(
            precision="low",
            occupations="fixed",
            kspacing=0.5,
            overrides={"system": {"ecutwfc": 20.0, "ecutrho": 80.0}},
            post=post,
        )
        calc = build_pw(s, {"Si": lib.get(SI)}, options)
        return plan_workflow(calc, ["wannier"], post, name="Si")

    def si_optics() -> Workflow:
        # independent-particle spectra of Si with norm-conserving ONCV (epsilon.x takes no
        # PAW or US files); a coarse mesh and a short grid keep the files small (M5 WP8)
        s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
        post = PostOptions(optics_kspacing=0.45, optics_wmax_ev=15.0, optics_nw=151)
        options = CalcOptions(
            precision="low",
            occupations="fixed",
            kspacing=0.5,
            overrides={"system": {"ecutwfc": 25.0, "ecutrho": 100.0}},
            post=post,
        )
        calc = build_pw(s, {"Si": lib.get(SI_NC)}, options)
        return plan_workflow(calc, ["optics"], post, name="Si")

    def ch4_tddfpt() -> Workflow:
        # absorption of methane (Γ only, a box of 10 Å; ONCV C and PseudoDojo H, no PAW)
        from ase.build import molecule

        atoms = molecule("CH4")
        atoms.set_cell([10.0, 10.0, 10.0])
        atoms.center()
        atoms.pbc = True
        s = Structure.from_ase(atoms, label="CH4")
        post = PostOptions(tddfpt_itermax=60, tddfpt_wmax_ev=25.0, tddfpt_step_ev=0.1)
        options = CalcOptions(
            precision="low",
            kpoints=KGamma(),
            occupations="fixed",
            overrides={"system": {"ecutwfc": 25.0, "ecutrho": 100.0}},
        )
        pseudos = {"C": lib.get(CARBON), "H": lib.get(HYDROGEN)}
        return plan_workflow(build_pw(s, pseudos, options), ["tddfpt"], post, name="CH4")

    def si_eels() -> Workflow:
        # plasmon of Si at q = 0.5 (2π/a) along x: norm-conserving, a coarse mesh (turbo_eels.x)
        s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
        post = PostOptions(
            tddfpt_itermax=60, tddfpt_wmax_ev=30.0, tddfpt_step_ev=0.2, eels_q=(0.5, 0.0, 0.0)
        )
        options = CalcOptions(
            precision="low",
            occupations="fixed",
            kspacing=0.6,
            overrides={"system": {"ecutwfc": 20.0, "ecutrho": 80.0}},
        )
        calc = build_pw(s, {"Si": lib.get(SI_NC)}, options)
        return plan_workflow(calc, ["eels"], post, name="Si")

    def na2o_bader() -> Workflow:
        # PAW: all-electron valence (plot 17) and total (plot 21) densities on a grid dense
        # enough for the integration (ecutrho = 16 ecutwfc); Na2O is ionic, so the charges show
        from ase.spacegroup import crystal

        atoms = crystal(
            ["Na", "O"],
            [(0.25, 0.25, 0.25), (0, 0, 0)],
            spacegroup=225,
            cellpar=[5.55, 5.55, 5.55, 90, 90, 90],
            primitive_cell=True,
        )
        s = Structure.from_ase(atoms, label="Na2O")
        options = CalcOptions(
            precision="low",
            occupations="fixed",
            kspacing=0.6,
            overrides={"system": {"ecutwfc": 20.0, "ecutrho": 320.0}},
        )
        calc = build_pw(s, {"Na": lib.get(SODIUM), "O": lib.get(OXYGEN)}, options)
        return plan_workflow(calc, ["bader"], name="Na2O")

    def si_transport() -> Workflow:
        # BoltzTraP2 on Si: a coarse irreducible mesh and a narrow window keep the files small
        s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
        post = PostOptions(
            transport_kspacing=0.45,
            transport_window_ev=2.0,
            transport_temperatures=(300.0, 600.0),
        )
        options = CalcOptions(
            precision="low",
            occupations="fixed",
            kspacing=0.5,
            overrides={"system": {"ecutwfc": 20.0, "ecutrho": 80.0}},
        )
        calc = build_pw(s, {"Si": lib.get(SI_NC)}, options)
        return plan_workflow(calc, ["transport"], post, name="Si")

    def si_gw() -> Workflow:
        # Yambo G0W0 and BSE on a 3x3x3 mesh with the convergence check: far too coarse, but
        # every file of a real run (needs --yambo)
        s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
        post = PostOptions(
            path_density=8.0,
            gw_kspacing=0.7,
            gw_nbnd=14,
            gw_block_ry=3.0,
            gw_rim_points=20000,
            gw_check=True,
        )
        options = CalcOptions(
            precision="low",
            occupations="fixed",
            kspacing=0.5,
            overrides={"system": {"ecutwfc": 20.0, "ecutrho": 80.0}},
        )
        calc = build_pw(s, {"Si": lib.get(SI_NC)}, options)
        return plan_workflow(calc, ["gw", "bse"], post, name="Si")

    # Yambo on a ferromagnetic insulator (two filled bands up, one down) and with spin-orbit
    # coupling. Needs the SSSP library's H and He files, and a fully relativistic Si_r.upf (ONCV)
    def spin_post(**changes: Any) -> PostOptions:
        return PostOptions(
            path_density=5.0,
            gw_kspacing=0.8,
            gw_block_ry=2.0,
            gw_rim_points=20000,
            gw_valence=2,
            gw_conduction=2,
            bse_valence=1,
            bse_conduction=2,
            **changes,
        )

    def hhe_spin() -> Workflow:
        atoms = Atoms("HHe", scaled_positions=[[0, 0, 0], [0.5] * 3], cell=[3.5] * 3, pbc=True)
        options = CalcOptions(
            kspacing=0.8,
            spin="collinear",
            occupations="smearing",
            smearing="gaussian",
            degauss_ev=0.05,
            per_kind={"starting_magnetization": {"H": 0.5}},
            overrides={"system": {"ecutwfc": 20.0, "ecutrho": 80.0}},
        )
        pseudos = {x: lib.get(f"{x}_ONCV_PBE-1.0.oncvpsp.upf") for x in ("H", "He")}
        calc = build_pw(Structure.from_ase(atoms, label="HHe"), pseudos, options)
        return plan_workflow(calc, ["bse"], spin_post(gw_nbnd=16, gw_check=True), name="HHe")

    def si_soc() -> Workflow:
        s = Structure.from_ase(bulk("Si", "diamond", a=5.43), label="Si")
        options = CalcOptions(
            kspacing=0.8,
            spin="soc",
            occupations="fixed",
            overrides={"system": {"ecutwfc": 20.0, "ecutrho": 80.0}},
        )
        calc = build_pw(s, {"Si": lib.get("Si_r.upf")}, options)
        return plan_workflow(calc, ["bse"], spin_post(gw_nbnd=24), name="Si")

    def si_phonons() -> Workflow:
        # DFPT on a 2x2x2 q-mesh: norm-conserving, small cutoff; frequencies within a few cm-1
        s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
        post = PostOptions(
            phonon_qspacing=1.0, phonon_dos_qspacing=0.2, phonon_dos_step_cm1=4.0, path_density=10
        )
        options = CalcOptions(
            precision="low",
            occupations="fixed",
            kspacing=0.5,
            overrides={"system": {"ecutwfc": 20.0, "ecutrho": 80.0}},
        )
        calc = build_pw(s, {"Si": lib.get(SI_NC)}, options)
        return plan_workflow(calc, ["phonons"], post, name="Si")

    def si_phonopy() -> Workflow:
        # finite displacements in 2x2x2 cells: the frequencies of ph.x on a 2x2x2 q-mesh
        s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
        options = CalcOptions(
            precision="low",
            occupations="fixed",
            kspacing=0.55,
            study="phonopy",
            scan=ScanOptions(phonon_supercell=(2, 2, 2)),
            overrides={"system": {"ecutwfc": 20.0, "ecutrho": 80.0}},
        )
        calc = build_pw(s, {"Si": lib.get(SI_NC)}, options)
        return plan_from_options(calc, options, "Si")

    def si_phono3py() -> Workflow:
        # thermal conductivity: 2x2x2 cells with every atom displaced (too small to converge)
        s = Structure.from_ase(bulk("Si", "diamond", a=5.40), label="Si")
        options = CalcOptions(
            precision="low",
            occupations="fixed",
            kspacing=0.55,
            study="phono3py",
            scan=ScanOptions(phonon_supercell=(2, 2, 2)),
            overrides={"system": {"ecutwfc": 20.0, "ecutrho": 80.0}},
        )
        calc = build_pw(s, {"Si": lib.get(SI_LDA)}, options)
        return plan_from_options(calc, options, "Si")

    def si_qha() -> Workflow:
        # thermal expansion: phonons of 2x2x2 cells at five volumes around PBE's
        s = Structure.from_ase(bulk("Si", "diamond", a=5.48), label="Si")
        options = CalcOptions(
            precision="low",
            occupations="fixed",
            kspacing=0.55,
            study="qha",
            scan=ScanOptions(phonon_supercell=(2, 2, 2), volume_points=5, volume_range=0.04),
            overrides={"system": {"ecutwfc": 20.0, "ecutrho": 80.0}},
        )
        calc = build_pw(s, {"Si": lib.get(SI_NC)}, options)
        return plan_from_options(calc, options, "Si")

    def si_mobility() -> Workflow:
        # EPW on 2x2x2 q, 4x4x4 k and 13x13x13 fine points: far too coarse, but every table is
        # there. The LDA file, because the ONCV one has no atomic wavefunctions to project on
        s = Structure.from_ase(bulk("Si", "diamond", a=5.431), label="Si")
        post = PostOptions(
            phonon_qspacing=1.1,
            wannier_kspacing=0.6,
            phonon_dos_qspacing=0.4,
            phonon_dos_step_cm1=8.0,
            path_density=5,
            mobility_temperatures=(300.0, 400.0),
            mobility_fine_kspacing=0.16,
        )
        options = CalcOptions(
            precision="low",
            occupations="fixed",
            kspacing=0.6,
            overrides={"system": {"ecutwfc": 16.0, "ecutrho": 64.0}},
        )
        calc = build_pw(s, {"Si": lib.get(SI_LDA)}, options)
        return plan_workflow(calc, ["mobility"], post, name="Si")

    def al_fermi() -> Workflow:
        # a 9x9x9 mesh: coarse, but it holds 3.0 electrons
        s = Structure.from_ase(bulk("Al", "fcc", a=4.05), label="Al")
        options = CalcOptions(
            precision="low",
            occupations="smearing",
            kspacing=0.3,
            overrides={"system": {"ecutwfc": 30.0, "ecutrho": 120.0}},
        )
        calc = build_pw(s, {"Al": lib.get(ALUMINIUM)}, options)
        return plan_workflow(calc, ["fermi_surface"], PostOptions(fermi_kspacing=0.3), name="Al")

    def al_supercond() -> Workflow:
        # EPW on 3x3x3 q, 6x6x6 k, 18x18x18 and 9x9x9 fine points: far too coarse. EPW needs
        # ecutrho = 4 ecutwfc with PAW files
        s = Structure.from_ase(bulk("Al", "fcc", a=4.05), label="Al")
        post = PostOptions(
            phonon_qspacing=1.1,
            wannier_kspacing=0.55,
            phonon_dos_qspacing=0.3,
            phonon_dos_step_cm1=4.0,
            path_density=5,
            supercond_gap="anisotropic",
            supercond_temperatures=(1.5, 2.5),
        )
        options = CalcOptions(
            precision="low",
            occupations="smearing",
            kspacing=0.25,
            overrides={"system": {"ecutwfc": 30.0, "ecutrho": 120.0}},
        )
        calc = build_pw(s, {"Al": lib.get(ALUMINIUM)}, options)
        return plan_workflow(calc, ["superconductivity"], post, name="Al")

    def h2o_vibrations() -> Workflow:
        # ph.x at Γ on water relaxed at these settings; 40 Ry leaves rigid motions of 100 cm-1
        d, z = 0.7618589582, 0.6068657984  # Å: half H-H distance, height of H over O
        atoms = Atoms("OHH", [[0, 0, 0], [0, d, z], [0, -d, z]], cell=[7.0, 7.0, 7.0], pbc=True)
        atoms.center()
        s = Structure.from_ase(atoms, label="H2O")
        options = CalcOptions(
            precision="low",
            occupations="fixed",
            kpoints=KGamma(),
            overrides={"system": {"ecutwfc": 40.0, "ecutrho": 160.0}},
        )
        pseudos = {"O": lib.get(OXYGEN_NC), "H": lib.get(HYDROGEN)}
        return plan_workflow(build_pw(s, pseudos, options), ["vibrations"], name="H2O")

    def h2o_solvation() -> Workflow:
        # water in a dielectric, soft spheres (needs --environ); far from converged
        d, z = 0.7618589582, 0.6068657984
        atoms = Atoms("OHH", [[0, 0, 0], [0, d, z], [0, -d, z]], cell=[8.0, 8.0, 8.0])
        atoms.center()
        s = Structure.from_ase(atoms, label="H2O")
        options = CalcOptions(
            precision="low",
            occupations="fixed",
            kpoints=KGamma(),
            overrides={"system": {"ecutwfc": 30.0, "ecutrho": 240.0}},
        )
        pseudos = {"O": lib.get(OXYGEN), "H": lib.get(HYDROGEN_PAW)}
        return plan_workflow(build_pw(s, pseudos, options), ["solvation"], name="H2O in water")

    def al_solvation() -> Workflow:
        # Al(111) in water, cavity from the density: the work function and the zero-charge potential
        atoms = fcc111("Al", (1, 1, 3), a=4.05, vacuum=7.5)
        atoms.pbc = (True, True, False)
        options = CalcOptions(
            precision="low",
            kspacing=0.45,
            overrides={"system": {"ecutwfc": 20.0, "ecutrho": 160.0}},
        )
        s = Structure.from_ase(atoms, label="Al(111)")
        calc = build_pw(s, {"Al": lib.get(ALUMINIUM)}, options)
        return plan_workflow(calc, ["solvation"], name="Al(111) in water")

    def h3_neb() -> Workflow:
        # H + H2 -> H2 + H on a line; the ends are relaxed (at these settings), so the deck can
        # hold neb.x's input. The far atom sits between the molecule and its periodic image.
        cell = [7.5, 4.5, 4.5]
        ends = [
            Structure.from_ase(
                Atoms("H3", [(x, 2.25, 2.25) for x in xs], cell=cell, pbc=True), label=label
            )
            for xs, label in (((0.35, 3.75, 4.519), "H + H2"), ((2.981, 3.75, 7.148), "H2 + H"))
        ]
        options = CalcOptions(
            precision="low",
            spin="collinear",
            kspacing=2.0,
            study="neb",
            # by distance, the far atom would pair with its neighbour across the cell boundary
            scan=ScanOptions(
                neb=NebOptions(images=5, fmax_ev_ang=0.1),
                neb_final=ends[1],
                neb_keep_order=True,
            ),
            overrides={"system": {"ecutwfc": 25.0, "ecutrho": 100.0}},
        )
        first = ends[0].with_magmoms([0.5, 0.5, 0.5])
        calc = build_pw(first, {"H": lib.get(HYDROGEN)}, options)
        return plan_from_options(calc, options, "H + H2")

    return {
        "h3-neb": h3_neb,
        "h2o-vibrations": h2o_vibrations,
        "h2o-solvation": h2o_solvation,
        "al-solvation": al_solvation,
        "si-phonons": si_phonons,
        "si-phonopy": si_phonopy,
        "si-phono3py": si_phono3py,
        "si-qha": si_qha,
        "si-mobility": si_mobility,
        "al-supercond": al_supercond,
        "si-gw": si_gw,
        "si-exciton": si_gw,  # single excitons of that run
        "hhe-gw": hhe_spin,
        "hhe-exciton": hhe_spin,
        "si-soc-gw": si_soc,
        "si-transport": si_transport,
        "al-fermi": al_fermi,
        "na2o-bader": na2o_bader,
        "ch4-tddfpt": ch4_tddfpt,
        "si-eels": si_eels,
        "si-optics": si_optics,
        "si": si,
        "fe": fe,
        "si-slab": si_slab,
        "pt-o-slab": pt_o_slab,
        "si-wannier": si_wannier,
    }


def run_case(workflow: Workflow, cfg: Config, spec: RunSpec) -> dict[str, bytes]:
    """Run the workflow's deck; return the kept files (relative path → bytes). A workflow with a
    step that only PWGui can add (Wannier90's comparison with the DFT bands, EPW) runs under PWGui's
    supervisor in a directory of the same layout instead."""
    with tempfile.TemporaryDirectory(prefix="pwgui-post-fixture-") as tmp:
        supervised = any(
            s.options.get("wannier_compare") or s.kind == "epw" for s in workflow.steps
        ) or gw.is_polarized(workflow.root)
        if supervised:
            deck = Path(tmp) / "deck"
            (deck / "pseudo").mkdir(parents=True)
            for info in workflow.root.pseudos.values():
                shutil.copy2(info.path, deck / "pseudo" / info.filename)
            root = dataclasses.replace(workflow.root, pseudo_dir=Path("..") / ".." / "pseudo")
            job = submit_workflow(dataclasses.replace(workflow, root=root), deck, cfg, spec)
            state = job.wait(timeout_s=1800)
            if state != "done":
                raise SystemExit(f"{workflow.name}: the workflow ended {state}")
        else:
            deck = export_workflow_deck(workflow, Path(tmp) / "deck", run_spec=spec, config=cfg)
            proc = subprocess.run(
                ["bash", str(deck / "run.sh")],
                env=run_environment(cfg, spec),
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise SystemExit(f"{workflow.name}: run.sh failed:\n{proc.stdout}\n{proc.stderr}")
        kept: dict[str, bytes] = {}
        for step in workflow.steps:
            stepdir = deck / "steps" / step.name
            paths = {p for pattern in KEEP for p in stepdir.glob(pattern)}
            if step.kind == "btp2t":  # its interpolation is the previous step's file
                paths = {p for p in paths if p.suffix != ".bt2"}
            if step.kind == "bader":  # the cubes it copied in are the pp.x steps' own files
                paths = {p for p in paths if p.suffix != ".cube"}
            if step.name in KEEP_XML or step.name.startswith(("V_", "rand_")):
                paths.add(stepdir / "out" / "pwgui.save" / "data-file-schema.xml")
            for path in sorted(paths):
                data = path.read_bytes()
                if step.kind in GW_KINDS:  # Yambo signs its files with the host
                    data = data.replace(platform.node().split(".")[0].encode(), b"host")
                kept[str(path.relative_to(deck))] = data
        return kept


def run_excitons(workflow: Workflow, cfg: Config, spec: RunSpec) -> dict[str, bytes]:
    """ypp's files for the lowest exciton of a BSE run: its weights and, with the hole near the
    first atom, its wavefunction."""
    from pwgui.core.qe.exciton import HOLE_DISTANCE_ANG, hole_position
    from pwgui.core.workflow.exciton import (
        exciton_wavefunction,
        exciton_weights,
        load_exciton_run,
    )

    with tempfile.TemporaryDirectory(prefix="pwgui-post-fixture-") as tmp:
        job = submit_workflow(workflow, Path(tmp) / "wf", cfg, spec)
        if job.wait(timeout_s=1800) != "done":
            raise SystemExit(f"{workflow.name}: the workflow failed")
        run = load_exciton_run(job.workdir)
        exciton_weights(run, 1, cfg)
        if run.qp.down is None:  # one cube is enough
            hole = hole_position(run.structure, 0, HOLE_DISTANCE_ANG)
            exciton_wavefunction(run, 1, hole, cfg)
        kept = {}
        for part, pattern in (("weights", "o-*_weights_at_*"), ("wave", "o-*_1.cube")):
            for path in job.workdir.glob(f"excitons/{part}-*/{pattern}"):
                data = path.read_bytes().replace(platform.node().split(".")[0].encode(), b"host")
                kept[f"steps/{part}/{path.name}"] = data
        return kept


def write_tar(path: Path, files: Mapping[str, bytes]) -> None:
    """A reproducible tar.gz (sorted members, no times or owners)."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name in sorted(files):
            info = tarfile.TarInfo(name)
            info.size = len(files[name])
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(files[name]))
    import gzip

    path.write_bytes(gzip.compress(buffer.getvalue(), mtime=0))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pseudo_dir", type=Path)
    parser.add_argument("--mpirun", help="MPI launcher; default: serial")
    parser.add_argument(
        "--environ", type=Path, help="directory of a pw.x built with Environ (*-solvation)"
    )
    parser.add_argument("--yambo", type=Path, help="Yambo's bin directory (si-gw)")
    parser.add_argument("--np", type=int, default=2)
    parser.add_argument("--out", type=Path, default=ROOT / "tests" / "data" / "qe" / "post")
    parser.add_argument("--only", nargs="*", help="case names (default: all)")
    args = parser.parse_args(argv)
    pw = shutil.which("pw.x")
    if pw is None:
        print("pw.x is not on PATH.", file=sys.stderr)
        return 1
    lib = PseudoLibrary([args.pseudo_dir])
    lib.refresh()
    cfg = Config(
        qe_bin_dir=Path(pw).parent,
        mpirun=args.mpirun,
        yambo_bin_dir=args.yambo,
        environ_bin_dir=args.environ,
    )
    spec = RunSpec(nprocs=args.np if args.mpirun else 1)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, make in cases(lib).items():
        if args.only and name not in args.only:
            continue
        run = run_excitons if name.endswith("-exciton") else run_case
        files = run(make(), cfg, spec)
        for member, data in files.items():
            check_private(f"{name}: {member}", data.decode(errors="replace"))
        target = args.out / f"{name}.tar.gz"
        write_tar(target, files)
        size = sum(len(d) for d in files.values())
        print(
            f"{name}: {len(files)} files, {size // 1024} KiB → {target.stat().st_size // 1024} KiB"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
