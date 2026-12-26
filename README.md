# PWGui

A graphical environment for [Quantum ESPRESSO](https://www.quantum-espresso.org): build and import
structures, set up `pw.x` calculations with sensible defaults, run them, analyze the results, and export
ready-to-run input decks for use on other machines.

> **Status: pre-alpha (milestone M5, properties and codes on QE; M4's cluster runs are not yet
> accepted on a real cluster).** The core works end to end for `pw.x` and its post-processing
> programs:
> - a schema-driven input writer and validator, built from QE's own `.def` files;
> - a pseudopotential library;
> - local runs with results parsing;
> - workflows: band structures, DOS and PDOS, densities and work functions from one calculation;
> - structure builders (crystals, supercells, slabs, defects, adsorbates) and OPTIMADE database search;
> - portable input decks;
> - a project store;
> - convergence tests, equations of state, elastic constants, transition states (NEB) and phase
>   diagrams;
> - Hubbard U, Wannier90, optical spectra, TDDFT, Bader charges, BoltzTraP2 transport and
>   Yambo G₀W₀ gaps and absorption with excitons (BSE), phonon-limited mobilities and
>   superconductivity (EPW), molecules and slabs in an implicit solvent (Environ);
> - batches (one setup over many structures) and a table that compares runs;
> - analysis of molecular dynamics: temperature, g(r), diffusion, a player;
> - custom workflows, drawn in an editor or written as a file;
> - Slurm clusters over SSH (code written and tested against fakes).
>
> The GUI covers import, database search, builders, measuring and editing in 3D, calculation setup,
> live monitoring, results, band structure and DOS plots, volumetric data, projects and deck export. The
> [documentation](src/pwgui/gui/resources/help/index.md) is also in the program (**Help → PWGui Help**, F1).
> New users start with the [silicon band structure](src/pwgui/gui/resources/help/silicon-band-structure.md).
>
> See [`PLAN.md`](PLAN.md) for the roadmap, and the per-milestone notes in
> [`docs/implementation/`](docs/implementation/) for what is built.

## Install (development)

```bash
conda env create -f environment.yml      # conda-forge: Python, ASE, spglib, PySide6, VTK, test tools
conda activate pwgui
pip install -e ".[dev,gui,builders,phonons,fermi]"
```

Quantum ESPRESSO is not bundled. Install it separately: your own build, a module on your cluster, or
`conda install -c conda-forge qe`.

## Configure

```bash
pwgui config set qe.bin_dir /path/to/qe/bin          # or leave empty to find pw.x on PATH
pwgui config set qe.mpirun /usr/lib64/openmpi/bin/mpirun   # the launcher matching pw.x's MPI
pwgui config set qe.default_nprocs 4
pwgui config set pseudos.dirs ~/espresso/pseudo   # ':'-separated for several
pwgui qe-version                                      # checks pw.x and prints its version
pwgui pseudo scan                                     # indexes the pseudopotential directories
```

The same settings are in the GUI under **Edit → Preferences**. Use `pwgui config keys` to list all of
them. Always give the MPI launcher explicitly: one that doesn't match pw.x's MPI library is the most
common cause of failed runs.

## Quick start

```bash
pwgui info si.cif                    # formula, QE species, symmetry, k-mesh
pwgui doc ecutrho                    # type, default and help for any pw.x variable (QE 7.6; --qe-version 7.5)
pwgui input si.cif -o pw.in          # pw.in with smart defaults; issues are printed, errors stop it
pwgui input si.cif --set ecutwfc=50 --set system.occupations=\'smearing\' -o pw.in
pwgui input si.cif --calc vc-relax --precision high --fmax 0.01 --press 0 -o pw.in   # eV/Å, GPa
pwgui input si.cif --xc pbe0 --insulator -o pw.in    # hybrid: PBE pseudopotentials, NC preferred
pwgui pseudo families                # SSSP / PseudoDojo: which of their files the library holds
pwgui pseudo fetch sssp-1.3-pbe-efficiency   # download a family's files (checksummed) into the library
pwgui input si.cif --family sssp-1.3-pbe-precision -o pw.in   # the family's files and cutoffs
pwgui run si.cif work/ --np 2        # run pw.x locally and summarize the results
pwgui run si.cif --project Study     # …or keep it in a project (Study.pwgui/)
pwgui run si.cif --project Study --detach   # start it and return; it outlives the shell
pwgui jobs list --project Study.pwgui        # see it (finished runs are recorded); `jobs cancel ID`
pwgui project show Study.pwgui 5eefca37      # one calculation: results, steps, geometry change, input
pwgui project show Study.pwgui       # structures and calculations, with status and energy
pwgui export si.cif deck/            # portable deck: pw.in, pseudo/, run.sh, job.slurm, README.txt
pwgui build crystal zno.cif --spacegroup P6_3mc --lattice a=3.25 --lattice c=5.21 \
    --site Zn,1/3,2/3,0 --site O,1/3,2/3,0.382   # a crystal from its asymmetric unit
pwgui build supercell zno.cif big.cif --matrix 2,2,1 --project Study   # also primitive, conventional
pwgui build slab pt.cif slab.cif --miller 111 --layers 4 --vacuum 15 --list   # terminations; builders extra
pwgui build adsorbate slab.cif slab-O.cif --adsorbate O --site 3   # --list: top, bridge, hollows
pwgui build vacancy big.cif v.cif --site 1   # --list: inequivalent sites; also substitute --element
pwgui build pack water.xyz --molecule H2O:32 --density 1   # a liquid (Packmol); --box, or --around slab.cif
pwgui build xtb water.xyz start.xyz  # quick GFN-xTB relaxation (tblite), a better start for DFT
pwgui search --elements Pt --nelements 1     # Materials Project, Alexandria, COD (OPTIMADE)
pwgui search --provider mp --get mp-126 -o pt.cif   # fetch one entry
pwgui run si.cif --project Study --properties bands,dos,pdos   # SCF, then bands, DOS and PDOS
pwgui workflow show --project Study.pwgui 3f2a   # a workflow's steps by id prefix; `workflow cancel`, `workflow resume`
pwgui export si.cif deck/ --properties bands,dos   # every step's input; run.sh runs them in order
pwgui run al.cif --study convergence|eos|elastic   # scans: cutoffs and k, E(V), elastic constants
pwgui run si.cif --study phonopy|qha --supercell 2 2 2   # phonons from displaced supercells; thermal expansion
pwgui run si.cif --study phono3py --supercell 3 3 3   # lattice thermal conductivity; then `pwgui conductivity DIR`
pwgui run a.cif --study neb --final b.cif          # transition state between two structures
pwgui run si.cif --properties wannier,optics,transport   # codes beyond pw.x (see below)
pwgui run al.cif --properties fermi_surface        # then `pwgui fermi DIR`: the Fermi surface, band by band
pwgui codes                          # which of them are installed, with versions
pwgui cluster add lab --host login.example.org   # a Slurm cluster over SSH; `cluster connect lab`
                                     # then Run on it from the GUI; `jobs sync|fetch|cancel` from the CLI
pwgui thermo Study.pwgui --phase A:2 --phase B:2 --reservoir O=O2@REF --temperature 300:900   # phase diagram
```

`pwgui batch run *.cif --project Study.pwgui` runs one setup over many structures (the options of
`pwgui run`), all with the same pseudopotentials and cutoffs. In the GUI: Calculation → Run for Several
Structures. `pwgui compare Study.pwgui` (Analysis → Compare Calculations) puts the runs in one table, with
relative and formation energies.

**Custom workflows** chain calculations, each on the final structure of the one before, with properties
below them. In the GUI: Calculation → Custom Workflows, where you draw one and run it for any number of
structures. On the command line: `pwgui flow list` names the saved ones and the examples, and
`pwgui flow show relax-twice --json > mine.json` gives a file to change. `pwgui flow settings scf` lists what a
step can set. Run one with `pwgui run S W --flow mine.json`, or over many structures with
`pwgui batch run … --flow mine.json`.

Properties are `bands`, `dos`, `pdos`, `charge_density`, `spin_density`, `elf` and
`work_function`. They run after the calculation as one workflow (after a relaxation, on its final
structure), each step in its own directory. More properties use other programs:

| Property | Computes | Program | Needs |
|---|---|---|---|
| `hubbard` | U by linear response | `hp.x` | QE ≥ 7.3 |
| `wannier` | Wannier functions, interpolated bands | Wannier90 + `pw2wannier90.x` | `conda install -c conda-forge wannier90` |
| `optics` | ε(ω), loss function (independent particles) | `epsilon.x` | norm-conserving files |
| `tddfpt` | absorption of a molecule (TDDFT) | `turbo_lanczos.x` | Γ only, no PAW |
| `eels` | loss function at a momentum q | `turbo_eels.x` | norm-conserving, insulators |
| `bader` | Bader charges | `bader` | `conda install -c conda-forge bader`; PAW for the all-electron partition |
| `transport` | Seebeck, σ/τ, κe/τ (per relaxation time) | BoltzTraP2 `btp2` | its own environment |
| `fermi_surface` | Fermi surface in 3D with velocities, areas, shapes; `pwgui fermi DIR` | [IFermi](https://fermisurfaces.github.io/IFermi/) (the `fermi` extra) | metals; compare `--fermi-kspacing` |
| `gw` | G₀W₀ gap and quasiparticle bands | Yambo `p2y`, `yambo` | norm-conserving files, insulators (also collinear magnets, spin–orbit coupling), no Hubbard U; `conda create -n yambo -c conda-forge yambo` |
| `bse` | absorption with excitons, binding energy | Yambo `yambo`, `ypp` | as `gw`, whose steps it adds |
| `mobility` | electron and hole mobilities limited by phonons (and ionized impurities), Hall mobility | `ph.x`, `epw.x` | nonmagnetic semiconductors and slabs, with or without spin–orbit; adds the phonon steps; compare meshes |
| `superconductivity` | coupling λ, α²F, T<sub>c</sub>, isotropic or anisotropic gap | `ph.x`, `epw.x` | nonmagnetic metals; μ* is a setting; PAW and ultrasoft files need `ecutrho` = 4 × `ecutwfc`; compare meshes |
| `solvation` | solvation energy, work function in the solvent, potential of zero charge | a second `pw.x` built with [Environ](https://environ.readthedocs.io) (`codes.environ.bin_dir`) | molecules in a cubic box, neutral slabs |

Two builders use programs too: Packmol (boxes of molecules) and tblite (quick relaxation), both from
`conda install -c conda-forge packmol tblite`.

Other codes are found, never installed: set `codes.<name>.bin_dir` (`pwgui config keys`) or use
Preferences → Codes. Yambo has its own MPI library, so it is started with the `mpirun` next to it, or
`codes.yambo.mpirun`. A missing program disables only the properties that need it.

Studies (`--study`) run scans as variant steps of one workflow: `convergence` (cutoff and
k-spacing), `eos` (E(V), Birch–Murnaghan fit) and `elastic` (C₍ᵢⱼ₎, moduli, stability). `neb` relaxes
the structure and `--final`, then finds the path and barrier between them with `neb.x`.
`phonopy` gets phonons from the forces in supercells with one atom moved, also for hybrids and meta-GGAs, and
`qha` the thermal expansion from such phonons at several volumes. `phono3py` gets the lattice thermal
conductivity from supercells with every atom displaced at random (all three need the `phonons` extra). `pwgui
conductivity DIR --zt TRANSPORT_DIR --tau FS` combines it with a `transport` run into the figure of merit ZT.

A deck runs unchanged with `bash deck/run.sh` on the machine that wrote it. Elsewhere, override the
defaults (`PW=pw.x MPIRUN=mpirun NP=8 bash run.sh`), or edit the lines marked `EDIT` in `job.slurm` and
submit it with `sbatch`. For the pseudopotentials it relies on, the deck's `README.txt` lists their md5
sums.

## Desktop application

```bash
pwgui-gui            # or: python -m pwgui.gui
```

- **File → New Project** keeps structures, calculations and results together in a `.pwgui` directory.
- **Calculation → New pw.x Calculation** opens the setup dialog, with a live `pw.in` preview and inline
  issues.
- From the setup dialog, **Run** (F5) or **Export Deck…** (Ctrl+E).
- The setup dialog's **Pseudopotentials** page follows a family (SSSP 1.3, PseudoDojo 0.4) when the
  library holds its files for every element: the family's files, chosen by md5, with their tested
  cutoffs. The CLI does the same (`--family none` turns it off). **Tools → Pseudopotential Library →
  Families** shows what the library covers. **Download Files…** gets a family's pseudopotentials
  from its publisher (Materials Cloud, pseudo-dojo.org) and adds them to the library. PWGui itself
  ships family metadata only.
- **Build** makes structures: a crystal from its space group and asymmetric unit, supercells
  and standard cells, surface slabs with every termination, adsorbates on top, bridge and hollow
  sites, vacancies or substitutions, and interfaces of two slabs or layers in a common cell with little
  strain. Each dialog previews the result in 3D, and the result
  opens as a new structure (in a project, as a child of the one it came from).
- **Build → Search Structure Databases** asks Materials Project, Alexandria, COD and OQMD
  (OPTIMADE) by elements, formula, number of sites or space group, with a periodic-table picker.
  Results arrive per database; a row previews the structure with its space group and density,
  and **Import** opens it (in a project, it joins it).
- The setup dialog's **Properties** page adds a band structure, DOS, PDOS, densities, ELF or a
  slab's work function to the calculation. They run with it as one workflow, and the preview shows
  one tab per step. The monitor lists the steps with their state, time and result.
- **Analysis → Band Structure / Density of States** plots the bands next to the DOS (or the DOS
  alone, by element, site or orbital), with the gap marked, spin up and down, and every value in a
  table or CSV. **Analysis → Volumetric Data** shows densities and ELF as isosurfaces with a slice
  plane, and a slab's averaged potential with its work function.
- **Dipole correction** for slabs (Hamiltonian page, `--dipole-correction`): Auto turns it on when
  the two surfaces differ or a work function is computed, with pw.x's sawtooth in the middle of
  the vacuum. Each surface then gets its own work function (O on Pt(111): 6.07 eV on the O side,
  5.77 eV on the bare side).
- The Jobs panel streams pw.x output and shows the energy when the run is done. **Monitor** (or a
  double-click) opens a live view: SCF convergence, energy, forces and pressure per ionic step against
  their thresholds, the current geometry, and the same data as tables.
- Double-click a finished calculation in the project tree (or **Results** in the monitor) for its
  results: summary, geometry change, the trajectory plots, parameters and `pw.in`, the structure with
  a step slider (the camera stays put while you step), and actions (open the final structure, a new
  calculation from it, continue the relaxation, export a deck).
- Each structure tab has an **atom table** under the 3D view, where you can edit elements, kinds,
  initial moments and fixed coordinates. Its helpers set up ferro- and antiferromagnetic orderings
  (by layer or by sublattice) and fix a slab's bottom layers. Click atoms in the view to select them.
  Edit → Undo/Redo works per tab, and **File → Save Structure to Project** (Ctrl+S) keeps the edited
  structure as a child of the original.
- The view's tool bar has **Measure** (click 2 atoms for a distance, 3 for an angle, 4 for a
  dihedral, across periodic boundaries), **Add Atom** (at a position in Å or fractional
  coordinates, or at an offset from an atom) and **Move** (translate the selection, or set one
  atom's position). Atoms closer than 0.5 Å get a warning; every edit can be undone.
- **File → Import pw.x Input…** and **Import Input Deck…** open an existing input with its settings
  in the setup dialog (any `ibrav`). **Clone Settings…** in a calculation's context menu
  does the same for a project calculation. Settings without a field of their own are kept as Expert
  overrides, so the input stays the same unless you change it.
- The project tree shows each structure with its calculations, and each relaxation with its final
  structure. Right-click items to open, clone, rename or delete them, or to open a work directory.
  The Properties panel shows the selected calculation's results. **File → Open Recent** lists
  recent projects, and the last one reopens at start (Preferences).
- **Calculation → Transition State (NEB)** relaxes two structures and finds the path between them;
  **Analysis → Transition State** shows its energy profile and images.
- **Calculation → Convergence Test / Equation of State / Elastic Constants** run the scans, and the
  Analysis menu shows each result (a convergence plot suggests cutoffs and k-spacing, with *Use
  These Values*; an E(V) fit; the C₍ᵢⱼ₎ matrix with moduli and stability). **Analysis → Wannier
  Functions, Optical Spectra, TDDFPT Spectra, Bader Charges, Transport Coefficients,
  Quasiparticle Bands (GW), Absorption with Excitons (BSE), Carrier Mobility (EPW), Superconductivity (EPW)** and
  **Hubbard U** read the matching property's results. **Analysis → Phase Diagram** builds an ab
  initio thermodynamics diagram from finished runs (Reuter–Scheffler), with the phonons' free
  energy if you ask for it. **Analysis → Phonons** and **Molecular Vibrations** show dispersion,
  DOS, thermodynamics and the infrared spectrum, and play each mode in the 3D view.
- **Look at Exciton** in the absorption document shows which bands and k-points an exciton is made
  of and, for a hole you place near an atom, where its electron is in the 3D view.
- **Run on** in the setup dialog lists the clusters of **Preferences → Clusters**: the job is
  staged and submitted to Slurm over SSH, monitored with the same plots, and mirrored into the
  project. Closing the GUI is safe; reopening finds the job again. Background polling never opens
  a login; only Connect does.
- Runs are detached: quitting can leave them running. Reopening the project picks them up again (or
  records them, if they finished meanwhile). **Preferences → Parallel jobs** sets how many run at once.

Set `PWGUI_NO_3D=1` to run without the OpenGL 3D view, for example over remote X or in CI.

## License

PWGui is free software, licensed under the **GNU General Public License v3.0 or later** (see `LICENSE`).
Quantum ESPRESSO is distributed separately under its own (GPL) license.
