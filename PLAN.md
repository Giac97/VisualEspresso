# PWGui — Implementation Plan

A desktop GUI for Quantum ESPRESSO (QE) that follows the MedeA-VASP workflow:
**build/import a structure → set up a calculation with sensible defaults → run it
locally or on a cluster → analyze the results**, with every step recorded and reproducible.

---

## 0. Starting point (this machine, 2026-12-14)

| Item | Status |
|---|---|
| QE | v7.5 full suite in `/usr/local/bin` (`pw`, `ph`, `q2r`, `matdyn`, `dos`, `projwfc`, `bands`, `pp`, `average`, `neb`, `hp`, `epsilon`, `turbo_*`, `fs`, `epw`, `wannier90`, …) |
| MPI | `mpirun` (miniconda), 14 cores, no local scheduler |
| Python | 3.13 (miniconda): ASE 3.27, pymatgen, spglib 2.7, PySide6 6.12, numpy 2.3, matplotlib 3.10, h5py |
| Missing | VTK / pyvista / pyvistaqt, pyqtgraph, seekpath, asyncssh/paramiko |
| Pseudopotentials | `~/espresso/pseudo`: 26 files from mixed libraries (pslibrary PAW/US, PseudoDojo, ONCV) for 17 elements |

---

## 1. Scope: MedeA-VASP features mapped to QE

| MedeA / VASP capability | QE engine | PWGui implementation |
|---|---|---|
| Structure import, InfoMaticA databases | — | ASE/pymatgen I/O (CIF, POSCAR, XYZ, QE in/out); online search through **OPTIMADE** (MP, COD, OQMD, Alexandria, …) |
| Crystal/surface/interface/supercell builders | — | ASE + pymatgen builders behind dialogs (§3.1) |
| Single point | `pw.x` `scf` | Core recipe |
| Geometry optimization (ions / cell) | `pw.x` `relax` / `vc-relax` (BFGS, FIRE) | Core recipe |
| Molecular dynamics | `pw.x` `md` / `vc-md` | Recipe, trajectory viewer, g(r), diffusion |
| Band structure | `scf` → `bands` → `bands.x` | k-path from seekpath |
| DOS / PDOS | `scf` → `nscf` → `dos.x`, `projwfc.x` | Recipe and plots |
| Charge/spin density, potentials, ELF, STM | `pp.x` (`plot_num`) → cube | 3D isosurfaces and slices |
| Work function | `pp.x` (`plot_num=11`) + `average.x` | Planar average plot, vacuum level detection |
| Optical properties | `epsilon.x` (IPA), `turbo_lanczos/davidson` | Recipe and ε(ω) plots |
| Magnetism, SOC, non-collinear | `nspin=2`, `noncolin`, `lspinorb` | Hamiltonian panel |
| DFT+U (+V) | `HUBBARD` card (QE ≥ 7.1 syntax); `hp.x` for linear-response U | Panel and "compute U" recipe |
| Hybrid functionals | `input_dft` (HSE, PBE0), ACE | Hamiltonian panel |
| van der Waals | `vdw_corr` (DFT-D3, TS, MBD, XDM), vdW-DF functionals | Hamiltonian panel |
| Phonons (MedeA Phonon) | `ph.x` → `q2r.x` → `matdyn.x` (DFPT) | Recipe: dispersion, phonon DOS, thermodynamics; phonopy as an option |
| Elastic constants (MedeA MT) | Strained cells → `pw.x` stress | Symmetry-reduced strain set and fit to C<sub>ij</sub>, with derived moduli |
| Equation of state | Volume series → `ev.x` / own fit | Birch–Murnaghan fit, V₀, B₀, B′ |
| Transition states | `neb.x` (CI-NEB) | Endpoint mapping, interpolation (IDPP), energy profile |
| Quasi-harmonic thermodynamics | Phonons at several volumes | QHA recipe (later) |
| Surface and bulk phase diagrams (ab initio atomistic thermodynamics) | Energies of finished `pw.x` runs; molecule references in a box | Choose phases, reservoirs (gas T, p / bulk / free μ) and ranges; Ω lines, crossings and region maps (M5 WP6a; vibrational terms M6; batch M7) |
| Fermi surface, Bader | `fs.x` (bxsf), `pp.x` → cube and the external `bader` tool or critic2 | Bader/critic2 in M5 (§10); Fermi surface with IFermi (M9 WP4) |
| Wannier functions | `wannier90.x` + `pw2wannier90.x` | Recipe with SCDM projections; interpolated bands (M5, §10) |
| GW, BSE (beyond DFT) | Yambo (`p2y`, `yambo`) | Recipes for QP gaps, corrected bands and optical spectra (M6, §10) |
| Electron–phonon | `ph.x` → `epw.x` | Mobility and T<sub>c</sub> recipes (M6, §10) |
| JobServer / TaskServer | — | Local, SSH, Slurm/PBS backends (§3.7) |
| Flowcharts | — | Workflow engine, then a visual editor (§3.6) |

---

## 2. Architecture

### 2.1 Technology choices (recommended)

| Concern | Choice | Why |
|---|---|---|
| Language | Python ≥ 3.11 | Ecosystem (ASE, pymatgen, spglib, seekpath, phonopy) does most of the science plumbing |
| GUI toolkit | **PySide6** (Qt 6) | Already installed, LGPL, native desktop, mature docking and model/view |
| 3D viewer | **VTK via pyvistaqt** | Isosurfaces (marching cubes), slices, picking and large systems out of the box. Writing an OpenGL renderer from scratch would cost months. |
| 2D plots | **pyqtgraph** for interactive/live, **matplotlib** for publication export | pyqtgraph stays fast during live SCF monitoring; matplotlib gives print-quality output |
| Structures | ASE `Atoms` as in-memory model; pymatgen for builders and analysis | Avoid writing a third structure class |
| Symmetry / k-paths | spglib, **seekpath** | Standardized cells and paths consistent with each other |
| Persistence | SQLite (SQLAlchemy or plain `sqlite3`) and a job directory tree | Zero-admin, one file per project |
| Remote | System **OpenSSH with ControlMaster** (or asyncssh) | Respects `~/.ssh/config`, jump hosts and **2FA clusters**: the user authenticates once per session |
| Packaging | `pyproject.toml`, conda env; later one installer per system (decision 55) | Conda gets VTK/Qt/MPI consistent |

**Not recommended for v1:** AiiDA as the backend. Its provenance model is excellent but heavy for a single-user desktop app, and it would put a daemon in front of every interaction. Keep the data model AiiDA-compatible enough that an exporter can be added later. Also skip a web (Jupyter/AiiDAlab) front end: the AiiDAlab QE app already covers that space.

### 2.2 Layering

The **core never imports Qt**. Everything the GUI does is a call into a Python API, so it is
scriptable, testable headless, and reproducible (the equivalent of a MedeA flowchart is a Python
or JSON description).

```
pwgui/
├── core/                      # pure Python, no Qt
│   ├── structure/             # model wrapper, I/O, symmetry, builders, OPTIMADE client
│   ├── qe/
│   │   ├── schema/            # parsed INPUT_PW/PH/PP/... definitions (namelists, cards, types, defaults, docs)
│   │   ├── inputs.py          # typed namelist model, writer
│   │   ├── parsers/           # stdout (live), data-file-schema.xml (final), post-processing outputs
│   │   ├── pseudos.py         # UPF library indexing, families, cutoffs
│   │   ├── presets.py         # precision levels, smart defaults
│   │   └── validate.py        # pre-flight checks
│   ├── workflows/             # task graph engine and recipes (scf, relax, bands, dos, phonon, eos, elastic, neb, convergence)
│   ├── jobs/                  # backends: local, ssh, slurm, pbs; job state machine; script templates
│   └── project/               # SQLite schema, file layout, provenance
├── gui/                       # PySide6
│   ├── main_window.py         # docks: project tree, 3D view, properties, job monitor, log
│   ├── viewer3d/              # pyvistaqt structure and volumetric rendering
│   ├── builders/              # dialogs: crystal, supercell, surface, interface, defect, molecule
│   ├── calc_setup/            # MedeA-style calculation panel (tabs), expert editor, input preview
│   ├── jobs/                  # monitor, queue view, remote file browser
│   └── analysis/              # bands, DOS, phonons, EOS, elastic, NEB, MD, convergence plots
├── cli/                       # `pwgui run workflow.json`, `pwgui status`, …
└── tests/
```

---

## 3. Core subsystems

### 3.1 Structure model and builders
- **Model:** ASE `Atoms` plus metadata (provenance, tags, per-site magnetic moment, Hubbard species, constraints).
  Each edit creates a new immutable structure version, so a calculation always points to the exact structure it used.
- **I/O:** CIF, POSCAR/CONTCAR, XYZ/extXYZ, QE input/output (read *and* write), cube, XSF.
- **Database search:** OPTIMADE client with a filter builder (elements, nelements, space group) and a results table
  with preview. Add an optional Materials Project API key for MP-specific data such as energies above hull.
- **Builders, in priority order:**
  1. Crystal from space group plus Wyckoff positions (`ase.spacegroup.crystal`)
  2. Supercell / transformation matrix; conventional ↔ primitive (spglib)
  3. Surface slab: Miller indices, layers, vacuum, termination choice, fixed bottom layers (pymatgen `SlabGenerator`)
  4. Substitution / vacancy / interstitial defects; symmetry-inequivalent site enumeration
  5. Adsorbates on slabs (pymatgen `AdsorbateSiteFinder`)
  6. Interfaces / heterostructures with strain matching (PWGui's own lattice matching, M7 WP6)
  7. Molecules (ASE `g2`, SMILES through RDKit as an optional dependency)
  8. Amorphous / random packing (later)
- **Editing in the 3D view:** select, move, delete, replace element, measure distances and angles, set constraints.

### 3.2 QE input model, driven by the official schema
QE describes every input in helpdoc `.def` files (`PW/Doc/INPUT_PW.def`, `PHonon/Doc/INPUT_PH.def`,
`PP/Doc/INPUT_PP.def`, …), which helpdoc also renders to XML. Ship the XML for the supported QE versions, parse it
once into a JSON schema of namelists, variables, types, defaults, allowed values and doc text, and use it to:
- **Auto-generate the "Expert" editor**: every variable, grouped by namelist, with help tooltips copied from the official docs.
- **Validate** types and allowed values before writing.
- **Track QE versions**: a diff between schemas shows new or removed keywords, so PWGui can support 7.x without hand edits.

Write cells with `ibrav = 0` and explicit `CELL_PARAMETERS`, and positions in crystal coordinates. pw.x still detects
the symmetry, and this avoids the ibrav/celldm convention traps. Keep the **"raw input" escape hatch**: users can edit
the final text, and the edit is stored as an explicit override.

### 3.3 Pseudopotential library
- Index any directory of UPF files. From the UPF header, read the element, functional, type (NC/US/PAW), valence,
  relativistic/SOC support and the suggested cutoffs when present.
- **Families:** built-in definitions for SSSP Efficiency/Precision (with their per-element recommended
  `ecutwfc`/`ecutrho`), PseudoDojo (standard/stringent, with their hints), and pslibrary. Add a download manager for these.
- **User family:** pick per element from the local library. `~/espresso/pseudo` already mixes pslibrary, Dojo and ONCV
  files, so the UI must flag inconsistent functionals across species and SOC requirements.
- Cutoff rule: take the maximum of the per-element recommendations. `ecutrho` = 4× `ecutwfc` for an all-NC set and
  8×–12× when any US/PAW species is present, unless the family says otherwise.

### 3.4 Smart defaults ("MedeA precision levels")
One **Precision** selector (Low / Normal / High / Accurate) drives several parameters together:

| Parameter | How it's chosen |
|---|---|
| `ecutwfc`, `ecutrho` | Family recommendation × level factor (e.g. 0.8 / 1.0 / 1.2 / 1.4) |
| k-mesh | From a k-spacing (e.g. 0.30 / 0.20 / 0.15 / 0.10 Å⁻¹ including 2π). Treat vacuum directions automatically (k = 1). Show the resulting mesh live. |
| `conv_thr` | Scaled per atom |
| Force/energy thresholds | Tightened with the level |
| Smearing | Default `mv`/`cold` at 0.01 Ry. Offer a "Fixed occupations (insulator)" switch. |

As built (M1 WP1, `core/qe/options.py` `PRECISION_LEVELS`). Thresholds are per atom and are scaled by the
number of atoms. `conv_thr` stays in Ry, because the M0 golden files pin it:

| Level | Cutoff factor | k-spacing (Å⁻¹) | `conv_thr` (Ry/atom) | Max force (eV/Å) | Energy change (eV/atom) |
|---|---|---|---|---|---|
| Low | 0.8 | 0.30 | 1e-7 | 0.05 | 1e-3 |
| Normal | 1.0 | 0.20 | 1e-9 | 0.02 | 1e-4 |
| High | 1.2 | 0.15 | 1e-10 | 0.01 | 1e-5 |
| Accurate | 1.4 | 0.10 | 1e-11 | 0.005 | 1e-6 |

Normal's 0.02 eV/Å is 7.8e-4 Ry/bohr, slightly tighter than pw.x's default of 1e-3. Converted thresholds are
written with 3 significant figures. Only values that differ from pw.x's defaults are written, such as
`mixing_beta` ≠ 0.7. MD runs set `nosym`.

Other defaults:
- **Magnetism helper:** suggests `nspin=2` with reasonable `starting_magnetization` for Fe/Co/Ni/Mn/Cr/…, and
  AFM patterns via per-site moments, which generate the extra species pw.x needs automatically.
- **Hubbard helper:** U values from a built-in table (e.g. MP-like defaults), or computed with the `hp.x` recipe.
- **Parallelization helper:** suggests `-nk` from the k-point count and cores, and `-nd` for large systems.

### 3.5 Output parsing
- **Live:** tail `pw.x` stdout and parse the SCF accuracy per iteration, total energy, forces, stress, cell and ionic
  steps, then stream them to the job monitor plots.
- **Final:** parse `prefix.save/data-file-schema.xml` (stable since QE 6.x): energies, eigenvalues, occupations,
  Fermi level, forces, stress, magnetization, symmetries. The XML is more robust than scraping stdout.
- **Post-processing:** `bands.x`/`projwfc.x` outputs (including `pdos_atm*` files), `dos.x`, `matdyn` `.freq`/`.dos`,
  cube/XSF volumes, `neb.x` `.dat`/`.path`, MD trajectories.
- **Error classification:** SCF not converged, BFGS failure, `S matrix not positive definite`, `too few bands`
  (QE 7.5's wording), walltime, out of memory, missing pseudo, MPI launcher. Each class maps to an automatic
  restart handler (§3.6). As built in M1 WP2: `core/qe/pw_out.py` `diagnose()`.

### 3.6 Workflow engine and recipes
- **Model:** a *Workflow* is a DAG of *Tasks*. A task has a typed input (structure, parameters, parent outputs) and a
  typed output (parsed results and files). Everything is serialized to JSON in the project DB, which gives provenance:
  any result traces back to the inputs and code version that produced it.
- **Execution:** tasks become *Jobs* (§3.7). Consecutive tasks with the same resources can be **fused into one batch
  script** (e.g. scf → nscf → projwfc in one allocation), which avoids queue waits on clusters.
- **Error handlers** (custodian/AiiDA style), as bounded retries:
  - SCF not converged → lower `mixing_beta`, switch `mixing_mode`, restart from the charge density
  - Walltime hit → restart from the last geometry or charge density
  - BFGS failure → restart from the last geometry, optionally switching to FIRE
- **v1 recipes:** SCF · Relax · VC-relax · Bands · DOS/PDOS · Charge density/ELF · Work function ·
  **Convergence test (ecut and k-points)** · EOS · Elastic constants · Phonons (DFPT) · NEB · MD.
- **Visual flowchart editor:** a later milestone. Build it as a view over the same DAG model, so recipes and
  user-built flows are the same object.

### 3.7 Job execution backends
A single interface: `submit(job) → id`, `status(id)`, `cancel(id)`, `fetch(job)`, `logs(job)`.
- **Local:** a detached supervisor process per job (`python -m pwgui.core.run.supervisor WORKDIR`) runs
  `mpirun -np N pw.x -nk K -in …` in its own process group and is the only writer of the job's `job.json`.
  Jobs survive closing the GUI, and opening the project reattaches to them (decision 14).
- **SSH plus scheduler:** Slurm first, PBS/LSF later. Job script templates are Jinja files per cluster profile
  (modules, partitions, account, MPI launcher). Stage files with rsync over the multiplexed SSH connection.
  Poll `squeue`/`sacct`, and fetch outputs selectively (skip wavefunctions unless they're needed).
- **Cluster profiles:** host, scratch path, QE module/path, default resources, pseudo directory on the remote side.
- **Driver:** while the GUI is open, it advances workflows. An optional headless `pwgui daemon` (or a cron entry)
  advances them when it's closed. Because all state is in SQLite, both can run safely with file locking.

### 3.8 Project storage
```
MyProject.pwgui/
├── project.sqlite          # structures, calculations, workflows, jobs, results (JSON), tags
├── structures/             # immutable structure versions (<id>.json, exact; decision 11)
└── calcs/<uuid>/           # inputs, outputs, job script; large files can be pruned (M0: calcs/, decision 11)
```
Store parsed results as JSON in the DB, so tables and plots don't re-parse output. The raw files remain the source of truth.

---

## 4. GUI design

**Main window** (dockable panes, as in MedeA):
- **Left:** project tree, with Structures → Calculations → Results, and a Jobs queue.
- **Center:** tabbed documents: 3D structure views, analysis plots, input previews.
- **Right:** a context property panel (selected atom or structure info, symmetry, cell, density).
- **Bottom:** log, live job output, and a Python console for power users (`qtconsole`, optional).

**Calculation setup panel**, the heart of the app. It mirrors MedeA's VASP dialog, with a live input preview:

| Tab | Contents |
|---|---|
| Calculation | Type (single point / relax / vc-relax / MD / bands / DOS / phonons / elastic / EOS / NEB / convergence), title |
| Hamiltonian | Functional, spin (none / collinear / non-collinear / SOC), DFT+U, vdW, hybrid settings, charge, external field |
| Precision | Precision level, cutoffs (auto/override), k-spacing ↔ mesh, smearing |
| SCF | Mixing, `conv_thr`, `electron_maxstep`, diagonalization, number of bands |
| Relaxation / MD | Thresholds, algorithm, cell DOFs, target pressure, constraints, temperature and thermostat, time step |
| Properties | Checkboxes that append post-processing tasks: bands, DOS, PDOS, density, ELF, work function, Löwdin charges |
| Pseudopotentials | Family selector, per-element override, warnings |
| Resources | Target (local / cluster profile), MPI ranks, pools, walltime, memory estimate |
| Expert | Schema-generated namelist editor, plus raw text override |

Validation runs on every change and shows inline warnings, with blocking errors kept separate from advisory warnings.

**Analysis viewers:**
- **Bands:** fat bands from PDOS projections, spin up/down, Fermi alignment, gap (direct/indirect), effective
  masses at band edges.
- **DOS/PDOS:** sum by element, site or orbital, with spin polarization.
- **Volumetric:** isosurfaces (density, spin density, ELF, difference density), slice planes, line profiles,
  planar average.
- **Phonons:** dispersion with mode animation in 3D, phonon DOS, thermodynamic functions (F, S, C<sub>v</sub>).
- **EOS and elastic:** fit plots, a C<sub>ij</sub> matrix table with stability check, Voigt/Reuss/Hill moduli.
- **NEB:** energy profile and image animation.
- **MD:** energy and temperature traces, trajectory player, RDF and MSD.
- **Phase diagrams:** Ω(Δμ) lines with exact crossings and T, p region maps of the chosen phases, with the stability window shaded and the comparability checks listed.
- **Comparison table:** any parsed quantity across many calculations, for convergence studies and screening.
- **Export:** PNG/SVG/PDF figures, CSV data, structures, and full input decks for publication SI.

---

## 5. Roadmap

Effort is in person-weeks of focused work for one developer. These are rough, ±50%.

| # | Milestone | Deliverables | Done when | Effort |
|---|---|---|---|---|
| M0 | **Foundations** | Repo, packaging, CI; schema parser for INPUT_PW/PH/PP; pseudo indexer; ASE-based structure model; `pw.x` input writer and validator; minimal local runner and XML results; **input-deck export**; SQLite project; CLI | Can generate a valid `pw.x` input for Si from Python or the CLI, run it, read the results, and export a portable deck. See [`docs/implementation/M0.md`](docs/implementation/M0.md). | 2–3 |
| M1 | **MVP: SCF/relax locally** *(GUI skeleton already built: main window, 3D viewer, setup dialog)* | Main window; 3D structure viewer (pyvistaqt); CIF/POSCAR import; calc panel (Calculation, Hamiltonian basics, Precision, Pseudos, Resources); local backend; live SCF plot; results summary | A user goes from CIF to relaxed structure and energy without touching a text file. See [`docs/implementation/M1.md`](docs/implementation/M1.md). | 5–7 |
| M2 | **Electronic structure** | Workflow engine v1; bands (ASE `bandpath`), DOS/PDOS, density/ELF via `pp.x`, work function; isosurface viewer; band and DOS plots | Si bands/DOS and Fe spin-polarized PDOS match reference within tolerance. See [`docs/implementation/M2.md`](docs/implementation/M2.md). | 4–6 |
| M3 | **Builders and databases** | Supercell, surface slab, defects, adsorbates; OPTIMADE search; 3D editing tools | Build a vacuum-padded Pt(111) slab with adsorbate and run a work function. See [`docs/implementation/M3.md`](docs/implementation/M3.md). | 3–5 |
| M4 | **Remote execution** *(in progress from 2026-12-17, between M5 WP6 and WP7; WP1–WP5 done)* | SSH/Slurm backend, cluster profiles, staging, reattach, job queue UI; error handlers and auto-restart later | A bands workflow runs on a real cluster with the GUI closed midway. See [`docs/implementation/M4.md`](docs/implementation/M4.md). | 4–6 |
| M5 | **Mechanical and thermodynamic properties; first codes on QE** | Convergence-test, EOS, elastic constants, DFT+U with `hp.x`; code registry (§10), **ab initio atomistic thermodynamics (phase diagrams)**, **Wannier90**, **turboTDDFT** optics, Bader/critic2 charges, BoltzTraP2 transport, Environ solvation | C<sub>ij</sub> for Si/Al match the literature; convergence plots auto-suggest cutoffs; Wannier-interpolated bands match DFT bands; an O/Pt(111) phase diagram from finished runs reproduces the hand-computed crossings. See [`docs/implementation/M5.md`](docs/implementation/M5.md). | 10–15 |
| M6 | **Phonons, NEB and beyond DFT** | DFPT recipe (with q-point parallel split), dispersion and DOS, mode animation, thermodynamics (F<sub>vib</sub> feeds the phase diagrams of M5 WP6a); NEB recipe and viewer; **Yambo GW and BSE**; **EPW** (mobility, T<sub>c</sub>); live progress of every program, retry with changes | Si phonon dispersion; NEB of vacancy migration; GW gap and BSE spectrum of a small semiconductor converged against references; EPW mobility of Si. See [`docs/implementation/M6.md`](docs/implementation/M6.md). | 12–17 |
| M7 | **Workflow editor and high-throughput** | Visual flowchart editor; batch over structure sets (also "run all phases with identical settings" for phase diagrams); comparison tables; MD analysis | A user builds a custom flow graphically and runs it over 20 structures. See [`docs/implementation/M7.md`](docs/implementation/M7.md). | 5–8 |
| M8 | **Polish and distribution** | Docs, tutorials, installers for Linux and macOS (decision 55), crash reporting, settings migration | A new user installs and completes a tutorial unaided | 3–4 |
| M9 | **More codes** | phonopy, phono3py, Packmol, xTB, IFermi, KCW, spin in Wannier90, WannierBerri, WannierTools and Z2Pack, icet, PyXtal, critic2, DFT-D4, xspectra.x, GIPAW | Each has a result checked against a reference. See [`docs/implementation/M9.md`](docs/implementation/M9.md). | open |

**MVP (M0–M2):** about 3–4 months part-time, or 11–16 weeks full-time.
**Feature parity with the MedeA-VASP core:** roughly M0–M6.

---

## 6. Testing strategy
- **Unit:** schema parsing, input writer, and the writer → `ase.io.read(espresso-in)` round trip; parsers against golden
  output files from QE 7.2–7.5; k-spacing → mesh; cutoff selection; strain sets for each Laue class.
- **Integration with real QE:** a tiny fast suite (Si 2 atoms, Al 1 atom, Fe bcc spin-polarized, H₂ molecule) where
  each recipe runs in seconds on 2 cores. Run nightly in CI with a QE container.
- **Physics regression:** compare against published or reference values (lattice constants, bulk moduli, gaps at the
  given functional, phonon frequencies at Γ/X) with tolerances.
- **GUI:** `pytest-qt` for panel logic, such as "selecting SOC forces non-collinear and flags non-FR pseudos". Keep
  the GUI thin so most of the logic is tested in core.

---

## 7. Risks and pitfalls

| Risk | Mitigation |
|---|---|
| Scope: MedeA represents decades of work | Strict milestones; recipes before the flowchart editor; reuse ASE/pymatgen/phonopy |
| k-path vs cell mismatch: seekpath may return a different standardized primitive cell | Run the scf for a bands workflow **on seekpath's cell**, or transform the path. Never mix the two silently. |
| Pseudo inconsistency (mixed functionals, missing SOC/FR pseudos) | Validation layer blocks the run with clear messages |
| QE keyword drift between versions (e.g. the new `HUBBARD` card) | Version-tagged schemas; detect the QE version from `pw.x` and gate features on it |
| 3D performance for big cells and volumetric data | VTK, level-of-detail; downsample cubes for previews |
| Remote auth (2FA, jump hosts) | OpenSSH ControlMaster instead of a library re-implementing auth |
| Long-running workflows vs GUI lifecycle | Persistent state in SQLite, reattach logic, optional daemon |
| Naming: **"PWgui" is already the name of QE's official Tcl/Tk input-file GUI** (by A. Kokalj) | Choose a distinct name before release. Avoid MedeA/VASP trademarks in the name. |

---

## 8. Decisions

### Made (2026-12-14)
1. **Audience:** a public, open-source project. Code, docs and packaging are written for outside contributors and users.
2. **License:** **GPL-3.0-or-later**. This also lets the repository vendor QE's GPL `.def` input-definition files.
3. **Compute targets:** **local execution only for now**. Every calculation can also be **exported as a
   self-contained input deck** (inputs, optionally the pseudopotentials, `run.sh`, and a Slurm job-script template)
   to run elsewhere by hand. Remote backends (M4) are deferred, but the job-backend interface (§3.7) stays, so
   adding them later doesn't need a redesign.
4. **Starting point:** M0. The detailed plan is in [`docs/implementation/M0.md`](docs/implementation/M0.md).
5. **Input schema source (WP3):** the upstream `.def` files are vendored unmodified under
   `src/pwgui/core/qe/schema/defs/qe-<ver>/`, with tag and sha256 in `SOURCE.txt`. The parser **recovers** from
   defects found in upstream files (QE 7.5 `INPUT_PW.def`: a missing `}` after `bfgs_ndim`, a missing `-type`, a
   `defauls` typo, and an `&input_description` root). Each recovery that could hide a real problem stays a
   `ParseWarning`, pinned per version in the tests, so a new defect or an unknown construct fails CI instead of
   silently losing variables.
6. **Expert overrides (WP3):** the calculation dialog's Expert section edits **scalar** namelist variables
   only. The values are typed and validated against the schema and win over the simplified sections.
   Managed variables (`ibrav`, `nat`, `ntyp`, `pseudo_dir`, `celldm`/`A`…`cosBC`) are refused. Arrays are set
   in their sections, by kind label.
7. **Structures (WP4):** `Structure` holds read-only arrays, not an `ase.Atoms`, and converts with
   `from_ase`/`to_ase`. Initial moments are a structure property in μB. QE's `starting_magnetization` is not
   (it's per kind, and fractional for values ≤ 1), so the pw.x writer will derive it from the moments and the
   kinds. Cell-less molecules are boxed only when the user asks.

8. **Suggested cutoffs (WP5, 2026-12-15):** a UPF's suggested cutoffs are trusted only when `wfc_cutoff > 0`.
   ONCVPSP files store a radius in `rho_cutoff`. A missing rho suggestion means dual 4 (NC) or 8 (US/PAW).
   Files without suggestions use generic fallbacks with a warning. Cutoffs are rounded up and then ecutrho is
   raised to ≥ 4·ecutwfc. Default pseudo choice: functional, then non-SO, then has cutoffs, then
   PAW > US > NC, then file name.
9. **Validation and writing (WP6, 2026-12-15):**
   - Cutoff warnings compare each file against its own suggestion instead of a blanket
     "ecutrho ≥ 8·ecutwfc for US/PAW".
   - `starting_magnetization` is derived per kind from the structure's moments (m / Z_valence).
   - Explicit settings (`--set`, Expert overrides) win.
   - The GUI preview is the real writer's output, also when there are errors (`force=True`). Export and
     Run refuse inputs with errors.

10. **Local runs (WP7, 2026-12-15):**
    - The GUI runs one job at a time.
    - Stop and timeout kill the whole process group.
    - Until projects exist (WP9), work directories live under `default_runs_dir()`.
    - Results come from `data-file-schema.xml` only (not `pw.out`).
    - Stress uses ASE's sign convention (tensile positive), and `pressure_gpa` matches QE's P.

11. **Decks and projects (WP8–WP9, 2026-12-15):**
    - A deck's `run.sh` defaults to the exporting machine's pw.x and launcher, and can be overridden with
      `PW`, `MPIRUN`, `NP` and `NK`.
    - `pwgui.json` makes a deck re-importable (`load_deck`).
    - Pseudos are referenced by file name and md5. They can be found under another name, but a changed
      file is an error, never a silent substitution.
    - Project structures are stored as exact JSON (`structures/<id>.json`), not extxyz, because extxyz's
      8 decimals can move a value across the content id's rounding.
    - Project calculation work directories are `calcs/<uuid>/`; §3.8's `jobs/` becomes `calcs/`.
    - An SCF doesn't create a "final" structure. One is added only if atoms moved by more than 1e-6 Å.

12. **M1 design (2026-12-15),** detailed in [`docs/implementation/M1.md`](docs/implementation/M1.md):
    - Calculation options and smart defaults live in core (`CalcOptions` → `build_pw`). The dialog and the
      CLI are views of them.
    - The GUI and CLI take thresholds and smearing in eV/Å. Ry appears only in the input preview and in
      `--set`.
    - Detached local runs go through a Python supervisor per job. No psutil; Linux and macOS only.
    - No default Hubbard U values until M5 (hp.x).
    - For pseudopotential families, PWGui ships or fetches only the metadata (vendored if the license
      allows, else fetched with a pinned sha256), never the UPF files.
    - The raw-text input override is deferred to M2.
13. **M1 WP1 as built (2026-12-15):**
    - The precision levels also set relaxation thresholds, in eV/Å and eV per atom (table in §3.4).
    - Hybrid functionals use their parent functional's pseudopotentials and prefer norm-conserving files.
      `pseudo.hybrid_on_parent` is an info-level note, not a warning.
    - `build_pw` writes `nosym` for MD. pw.x aborts in `checkallsym` once thermostat velocities break the
      symmetry.
    - The dialog's `mixing_beta` default changes from 0.4 to pw.x's 0.7, so the dialog and the CLI agree.

14. **M1 WP3 as built (2026-12-15),** detached local runs:
    - One supervisor process per job, which is the only writer of `job.json` (atomic replace). Processes
      are identified by PID plus start time, so a reused PID is never taken for the job's.
    - `job.json` doesn't store the environment: it would copy the user's whole shell environment into the
      project. The supervisor inherits it instead.
    - The GUI runs up to `run.max_parallel` jobs at once (default 1; this replaces decision 10's one at a
      time). On quit it asks, and its default is to leave jobs running.
    - A job whose supervisor disappeared is `interrupted` (recorded as failed, diagnosis
      `run.interrupted`), never silently resumed.

15. **M1 WP4 as built (2026-12-15),** live job monitor:
    - The monitor's thresholds come from core (`pw_rules.RunTargets`, stored in `job.json`), never from
      the GUI. pw.x defaults without a numeric `.def` default (`press_conv_thr`, `nstep`) are pinned
      against the schema text by a test.
    - Max force is plotted as the per-atom |F|. pw.x tests each component, so the plot is conservative,
      and its tooltip says so.
    - Live plots use pyqtgraph without SI prefixes (units are in the axis labels). Energies are shown as
      E − E₀ in meV.

16. **M1 WP5 as built (2026-12-15),** results document:
    - One results mapping (`PwResults.to_dict()`, the project's results JSON) feeds every summary view:
      `results_table()` serves the GUI and `pwgui project show PATH CALC`.
    - "Continue relaxation" restarts from the last pw.out step (9–10-decimal cards), or else from the
      XML's final structure. It is a new calculation with the same settings and run spec, never a pw.x
      `restart_mode='restart'`.
    - Displacements are measured through periodic boundaries in the final cell.

17. **M1 WP6 as built (2026-12-15),** re-using calculations:
    - `options_from` + `with_leftovers` make every existing calculation (project, deck, imported
      pw.in) a `CalcOptions`. Fields hold what they can, Expert overrides hold the rest (`None` = not
      written), so the dialog reproduces the input byte for byte.
    - Imported pw.x inputs keep their string spellings and are never canonicalized.
    - Hubbard U has no defaults; only the manifold is suggested.
    - A pseudopotential with the same name and md5 in the library is preferred over the deck's own
      copy.

18. **`ibrav ≠ 0` imports (2026-12-15):**
    - We port QE's `latgen` instead of approximating the axes, because pw.x's choice of axes per
      `ibrav` is the contract. The port is pinned against a real pw.x for every lattice.
    - Imported inputs are rewritten to `ibrav = 0`, the only form PWGui writes.
    - `tpiba` k-point lists are converted to `crystal`, since alat changes in the rewrite.

19. **M1 WP7 as built (2026-12-15),** structure set-up:
    - Edits in a project are kept by an explicit **Save Structure to Project**, as one child per
      save, never one child per edit. Running an edited structure saves it first; leaving it unsaved
      asks.
    - The atom table lives in the structure document, not in the Properties dock.
    - Magnetic helpers refuse what cannot be periodic (odd layer stacks, frustrated sublattices)
      instead of silently breaking the order at the cell boundary.

20. **Pseudopotential families (M1 WP8, 2026-12-15):**
    - **SSSP 1.3.0** metadata (file names, md5s, cutoffs; PBE and PBEsol, Efficiency and
      Precision) is **vendored** unmodified in `core/qe/family_data/`, because the Materials Cloud
      record licenses it CC BY 4.0. `tools/fetch_families.py` refreshes it and writes `SOURCE.txt`
      with the attribution.
    - **PseudoDojo 0.4** metadata (the `djrepo` files) is **fetched on request** into the cache and
      checked against a pinned sha256. Its repositories and site state no licence for that data:
      CC BY 4.0 covers only the pseudopotentials and their inputs.
    - Membership is by **md5, never by name**. A file with a family's name but another md5 is an
      error (`pseudo.family_md5`) when that family is selected. Files of the family's functional
      count; SSSP's PBEsol files keep the PBE names, so a PBE file is not a "modified" PBEsol one.
    - A file a family lists gets the family's **tested cutoffs in place of its header hints**,
      whether or not the family is selected, in both the defaults and the cutoff check. The
      selected family wins when several list the file; otherwise the lowest recommendation does.
      This makes ONCV files, which carry no usable hints, usable without guesswork.
    - **Default family** (`default_family`, used by the dialog and the CLI): the first available
      family of the pseudopotential functional whose files the library holds for *every* element,
      SSSP Efficiency first, or PseudoDojo first for hybrids. Partial coverage selects nothing.
      `--family none` and the dialog's "None" entry turn it off.
    - PseudoDojo cutoffs are the `normal` hint (Ha → Ry), with ecutrho = 4·ecutwfc.
    - **Pseudopotential files are downloaded only on request** (`pwgui pseudo fetch`, Families →
      Download Files), from the publishers: SSSP from the Materials Cloud Archive, PseudoDojo from
      pseudo-dojo.org. The archives' sha256 values are pinned. PWGui never ships or mirrors the
      files, because they carry their own licences.
    - Each family goes into its own directory (`<data dir>/pseudos/<key>`), because PseudoDojo's
      tables share file names (`Fe.upf`). Only files whose md5 belongs to the family are written,
      by base name, and existing files are never overwritten. The directory is added to
      `pseudos.dirs`; an empty list keeps QE's default directory when it exists.

21. **Project usability (M1 WP9, 2026-12-15):**
    - The project tree follows provenance. Calculations sit under their input structure, and a
      relaxation's final structure under the calculation that produced it, so a workflow reads
      top-down.
    - Deleting is computed as a plan first, shown, then carried out:
      - A structure takes everything derived from it.
      - A calculation takes its final structure unless something still uses it.
      - Running jobs block deletion.
      - Only `calcs/<uuid>` directories are ever removed.
    - The last project reopens at start by default (a GUI preference). The CLI never reopens
      anything.

22. **M1 acceptance (WP10, 2026-12-15):**
    - M1's goal is tested twice. In the GUI, a CIF becomes a relaxed structure without a text field,
      against a replayed real run. With pw.x, a detached vc-relax converges to a pinned lattice.
    - The tutorial's screenshots come from a real run, and making them is part of the acceptance:
      it found four layout and camera bugs that no test had seen.
    - M1 is done except the first CI run, which needs a GitHub repository.

23. **M2 design (2026-12-15),** detailed in [`docs/implementation/M2.md`](docs/implementation/M2.md):
    - **Execution:** one detached supervisor per workflow runs its steps in order, so workflows
      survive the GUI like M1 jobs without a daemon. A single run is a one-step workflow.
    - **Branches:** each branch starts from a copy of the SCF's `prefix.save` (charge density and
      XML, no wavefunctions), so bands and DOS never overwrite each other.
    - **Restarts:** none automatic in M2. The handlers come with remote execution (M4).
    - **k-paths:** ASE's `bandpath` on the user's own cell. No seekpath and no change of cell.
    - **Results:** summaries in the database; bulky arrays (bands, DOS, PDOS, averages) in a gzipped
      JSON file per step.
    - **Planar averages** are computed in core from `pp.x`'s cube; `average.x` isn't used.
24. **M2 WP5 as built (2026-12-15),** electronic-structure analysis:
    - **Steps are analyzed once, when recorded.** `check_workflow` writes each step's
      `results.json.gz` and returns its summary, which the project keeps as `electronic` in the
      step's results JSON. A failed analysis is a note (`analysis_error`), never a failed step.
    - **The bands step's path is stored with it** (`kpath.json`), and a bands XML whose
      k-points differ from it is refused rather than plotted on the wrong axis.
    - **Gaps:** by electron count without spin, at the Fermi energy per channel with spin. The
      gap is the one along the path (it says so), not a Brillouin-zone minimum.
    - **Vacuum level:** the mean of the planar average over the middle half of the widest gap
      between atomic layers, with max − min there as its uncertainty.
    - **Cube data stays in pp.x's file.** Copying it into `results.json.gz` would double the
      bulkiest output for nothing.
25. **M2 WP6 as built (2026-12-15),** properties in the setup dialog:
    - **One model:** properties are `CalcOptions.properties`, and the Band structure and DOS
      calculation types only tick them on an SCF.
    - **No DOS energy window in the inputs:** dos.x's window is absolute and the Fermi energy is
      unknown before the run, so the viewers crop around E_F instead.
    - **The GUI follows workflows from WP6 on** (state, current step, recording as steps finish,
      resuming with the project). Without that, Run would start something nobody watches. The
      monitor and the tree remain WP7.
26. **M2 WP7 as built (2026-12-15),** workflow monitor and project tree:
    - **One output stream per workflow:** the job's output is every step's output in run
      order, under a header line per step, and pw.x steps are parsed one parser at a time.
      The poll never skips a step, even one that starts and ends between polls.
    - **Finished workflows open as monitors** read from their directory, so a workflow looks
      the same whether this window ran it or not.
    - **Steps are not edited one by one:** in the tree, a step is opened or shown in its
      folder. Renaming and deleting apply to its workflow.
27. **M2 WP8 as built (2026-12-15),** band structure and DOS/PDOS viewers:
    - **One document per workflow** with bands and DOS, read from the workflow folder, so it
      works with or without a project.
    - **One energy zero** (E_F, or the VBM when there is a gap) for both plots, without
      shifting either: both runs see the same SCF potential.
    - **Viewers analyze older runs again** rather than requiring a rerun: results files are
      extended, never replaced (same format number).
28. **M2 WP9 as built (2026-12-15),** volumetric viewer and work-function plot:
    - **The 3D preview thins large grids** (at most 96³ points, an integer stride). The
      slice and the numbers use the full grid.
    - **Signed data uses one color code everywhere:** red for +, blue for −, in 3D and on
      the slice, and the legend names the colors.
29. **M2 WP10 as built (2026-12-16),** acceptance, docs and CI:
    - **DOS defaults:** a 0.05 eV energy step for dos.x and projwfc.x, and dos.x on the job's
      ranks. dos.x's tetrahedron DOS costs time per energy point; Si's DOS step went from
      79 s to 10 s.
    - M2's goal is tested twice. In the GUI, the Si example becomes bands and DOS with the gap
      by ticking boxes, against a replayed real workflow. With QE, Si, Fe and Al(111) workflows
      match pinned values. The Al(111) bound in M2.md §4 was a guess and is corrected: three
      layers sit low (3.86 eV).
    - The tutorial's real run found three GUI bugs: the monitor's output stopped following,
      "&" in tab titles, and clipped band-edge labels.
    - M2 is done except the first CI run, which needs a GitHub repository.
30. **M3 design (2026-12-16),** detailed in [`docs/implementation/M3.md`](docs/implementation/M3.md):
    - **Libraries:** ASE and spglib for crystals, supercells and defects; pymatgen, an optional
      `builders` extra, for slab terminations and adsorption sites.
    - **OPTIMADE:** our own small client on `urllib`; queries only when the user searches.
    - **Dipole correction:** automatic for work functions of asymmetric slabs, with a work
      function per side. M2 had it off by default; a Pt(111)/O run showed the one-sided value is
      wrong for both sides.
    - **3D editing:** measure, add and move with typed values and picked atoms; no dragging.
    - **Deferred:** interfaces (to M7), interstitials, molecules from SMILES, Materials
      Project's own API.
31. **M3 done (2026-12-16),** detailed in [`docs/implementation/M3.md`](docs/implementation/M3.md) WP9:
    - M3's goal is tested twice. In the GUI, mp-126 from a recorded Materials Project answer
      becomes a Pt(111) slab with O in the fcc hollow and its two work functions, without a
      text field, against a replayed real workflow. With QE, clean Pt(111) gives 5.79 eV on
      both sides and O raises its side by 0.30 eV (6.07 and 5.77 eV).
    - The acceptance slab has 14 Å of vacuum, not the planned 7 Å: the dipole's drop needs room,
      and the fixture is the same slab.
    - The tutorial's real run (mp-126's lattice: 6.17 and 5.79 eV) found one GUI bug: "-0.0000"
      coordinates in the atom table.
    - M3 is done except the first CI run, which needs a GitHub repository.

32. **Codes built on QE (2026-12-16),** detailed in §10:
    - **In scope:** Wannier90, Yambo (GW and BSE), EPW, turboTDDFT, Bader/critic2, BoltzTraP2 and
      Environ. They run as separate programs, never bundled or linked.
    - **Split over M5 and M6** by dependency: the code registry, Wannier90, turboTDDFT and the
      small codes in M5; Yambo (after M5's convergence tests) and EPW (after phonons) in M6.
      Both milestones grow (8–12 and 12–17 weeks).
    - **GW-ready preset:** GW and BSE pick a norm-conserving PseudoDojo family by default.
    - **netCDF is an optional extra;** the core reads Yambo's text outputs.
33. **M5 design (2026-12-16),** detailed in [`docs/implementation/M5.md`](docs/implementation/M5.md):
    - **Scans are variant steps** of one workflow (strained or scaled cells, other cutoffs or
      k-meshes), run one after another on all ranks.
    - **Strained cells relax their ions:** without it Si's C44 is 33 % too high (measured).
    - **Elastic constants in the standardized conventional frame,** with only the strain
      patterns its Laue class needs.
    - **Convergence thresholds per precision level;** fits in core with numpy.
    - **One-shot hp.x U** by default (self-consistent U optional; no V). As built
      (2026-12-16): U is a property of an SCF; self-consistent U is not built yet (M5.md WP5).
    - **External codes are found, never installed.** As built (2026-12-16): a missing
      program leaves its property available for decks (export only), never disabled.
      Environ only if a release supports QE 7.5 (else M6); critic2 left out, Bader covers
      charges.
34. **M4 scheduled (2026-12-17),** detailed in [`docs/implementation/M4.md`](docs/implementation/M4.md):
    remote runs on Slurm over the system OpenSSH (shared master connection, password/OTP through
    askpass dialogs, background calls never prompt), PWGui's own supervisor inside the
    allocation (core uploaded into a venv in the user's account), the local job directory as a
    mirror of the remote one. M5 pauses after WP6 and resumes with WP7. Error handlers and
    PBS come later.
    - As built (2026-12-22): WP1–WP4 done (profiles/connection/askpass, cluster runtime,
      Slurm submission, and the mirror/poll/reattach/fetch/cancel/CLI layer); WP5 GUI and WP6
      cluster acceptance next. Slurm's terminal state decides when the mirrored `job.json` is
      stale; final fetch leaves wavefunctions and mixing files (`*.wfc*`, `wfc*.dat`,
      `*.mix*`, `mix_rho*`) on the cluster; background polling is always `BatchMode=yes`.

35. **Phase diagrams scheduled (2026-12-22),** detailed in [`docs/implementation/M5.md`](docs/implementation/M5.md)
    WP6a: ab initio atomistic thermodynamics (Reuter and Scheffler). Placement: M5, because it
    needs only energies of finished runs and none of the external codes (M3's builders and
    M1's runs are enough), runs right after M4 and before WP7, and stays numbered 6a so the
    references to WP7–WP12 hold. M5's effort rises from 8–12 to 10–15 weeks (decision 32).
    Staging: v1 (M5) is E<sub>DFT</sub> plus ideal-gas μ(T, p) from tabulated thermochemistry
    and optional constant corrections; vibrational free energies of solids, slabs and
    adsorbates, ideal-gas data from computed vibrations and configurational entropy arrive in
    M6 through the same `free_energy(T)` hook; one-click batch runs over the phases are M7's
    "batch over structure sets". Later: defect formation energies against the Fermi level and
    electrochemical (pH, potential) axes. Phases are independent project calculations (not
    variants); mixed methods are errors; the analysis is recomputed from the runs on load.
    Defaults E1–E5 in M5.md await the user's confirmation.

36. **Wannier90 built with SCDM starting values (2026-12-22), M5 WP7.** Projections are SCDM so
    that users choose no orbitals: `isolated` for insulators, `erfc` for entangled bands with
    μ = E<sub>F</sub> + offset (0) and σ = 2 eV as starting values; the projectability fit of
    Vitale et al. needs a projwfc.x run first and stays open. Each program runs in its own
    step directory with predecessors' files copied in; the three Wannier90 steps wait for
    the SCF's Fermi energy (a deck cannot know it, so erfc decks are refused). Spin-polarized
    runs are refused until a per-spin-channel recipe exists. The Wannier document shows the
    centres in 3D, the spread's convergence and the interpolated bands over DFT bands computed
    at the same k-points (a `wbands` step), with the deviation in the frozen window.

37. **Optics starts with epsilon.x (2026-12-22), M5 WP8.** Independent-particle ε(ω) for
    norm-conserving files, from an nscf run on the full mesh without symmetry or time reversal.
    The TDDFPT programs followed the same day: `turbo_lanczos.x` for molecules (Γ), `turbo_eels.x`
    for the loss function of solids, both through `turbo_spectrum.x`; Davidson and the
    Sternheimer (metal) calculator are left out.

38. **Bader charges (2026-12-23), M5 WP9.** The partition of a PAW run comes from the
    all-electron total density (pp.x 21) and the integrated density is the all-electron valence
    one (17), as the `bader` program recommends with `-ref`; without PAW only the valence
    pseudo-density exists and the result carries a warning. Dense grids are the user's
    ecutrho: the recipe warns and the analysis checks the electron count.

39. **Transport (2026-12-23), M5 WP10.** BoltzTraP2 reads the nscf run's QE XML directly (its
    own loader), so no conversion layer exists; the nscf keeps pw.x's symmetry. Coefficients stay
    per relaxation time and are labelled so: PWGui does not offer a τ.
40a. **Projectability fit (2026-12-23), closes the open part of 36.** `erfc` runs add a `wproj`
    step (projwfc.x on the nscf mesh); an erfc ½erfc((E−μ)/σ) is least-squares fitted to the
    bands' projectabilities, and μ, σ and `dis_froz_max` (the energy where the fit is 0.9) go
    into pw2wannier90.x and the `.win`. On Si (8 functions) the fit freezes six bands to
    7.3 eV; the deviation there is 0.30 eV max, 0.027 eV rms (4×4×4-ish mesh), against 0.08 eV
    when only the valence bands are frozen. `--wannier-no-fit` keeps the old starting values.
40. **Environ moves to M6 (2026-12-23), M5 WP11, by D9.** The dev machine's pw.x has no Environ,
    so no `environ.in` writer can be checked against a real run. The menu keeps a disabled
    "Implicit Solvation (Environ)" action. M5 closes with WP1–WP10 and WP12.

41. **Review of M4 and M5 (2026-12-23).** Corrected: gas chemical potentials are relative to 0 K
    (H(T) − H(0)), as DFT energies are; TDDFPT broadenings are written in Ry; Bader distances are
    converted from bohr; password logins work (`SSH_ASKPASS` must be one executable path). For
    40a, shifting the fitted SCDM centre to μ − 3σ (Vitale et al.) was measured and not adopted:
    with PWGui's frozen window Si is unchanged (242 against 243 meV) and Al is worse (634 against
    508 meV). Details in M4.md and M5.md.

42. **Phonons start with DFPT (2026-12-23), M6 WP1.** Property `phonons`: ph.x on a q-mesh,
    q2r.x, matdyn.x for dispersion and DOS, and harmonic thermodynamics from the DOS. Finite
    displacements stay open below. The rest of M6 is proposed in
    [`M6.md`](docs/implementation/M6.md).

43. **M6 order confirmed; long phonon runs are resumed, not split** (2026-12-23): DFPT first, then
    the order of M6.md. A stopped workflow continues in its directory (`resume_workflow`), ph.x
    from the representations it finished. Yambo is used from its own conda environment and Environ
    from a separate QE build, as other codes are.
44. **Molecular vibrations without dynmat.x; F_vib in phase diagrams** (2026-12-23): ph.x at Γ, then
    PWGui projects out translations and rotations itself (dynmat.x's `zero-dim` sum rule moved
    water's bend by 200 cm⁻¹ at 40 Ry). A phase diagram adds the harmonic free energy of the runs
    whose own workflow computed phonons, and the zero-point energy of gas references.
45. **Transition states with neb.x; PWGui makes the images** (2026-12-23): both ends run by the same
    calculation, then neb.x between their final structures. PWGui pairs the atoms and interpolates
    (IDPP). A run out of steps is resumed from neb.x's own path file. scipy, which ASE already
    needs, becomes a dependency of its own.
46. **Yambo G₀W₀ as a property; Yambo starts with its own launcher** (2026-12-23): pw.x → p2y → yambo,
    LDA/GGA insulators with norm-conserving files. Bands along the path are pw.x's plus the
    interpolated corrections, not Yambo's interpolated bands. Codes built with another MPI library
    than QE have `codes.<name>.mpirun`. Environ moves behind Yambo and EPW.
47. **Yambo BSE runs on the GW steps' databases** (2026-12-23): property `bse` always brings the GW
    steps and uses their k-mesh, screening and energies. The spectrum of a run that fell back to
    DFT energies is refused.
48. **EPW gives phonon-limited mobilities** (2026-12-23): property `mobility` adds the phonon steps,
    a full-mesh run that keeps the symmetry, one coupling step and one run per carrier. The band
    edges come from the interpolated bands on the fine mesh. Results are checked (fine mesh, Wannier
    functions, symmetry, Born charges) and carry warnings. Superconducting T<sub>c</sub>
    is not included.
49. **M6 grows before Environ** (2026-12-23): a monitor that follows every program (WP10, built),
    retrying a failed run with changed settings (WP11), EPW's Hall mobility, impurities, spin–orbit,
    slabs and superconductivity (WP12, WP13), Yambo's exciton analysis, spin and spin–orbit (WP14,
    WP15). Runs are never changed or retried without the user.
50. **A retry replaces a stopped workflow in its directory** (2026-12-23, M6 WP11): finished steps whose
    input and sources stay the same are kept, everything else runs again with its earlier inputs and
    outputs put aside, and nothing starts before the user has seen both lists. A new directory
    would have copied or repeated hours of finished work. An SCF that does not converge now fails its
    workflow step, although pw.x exits normally.
51. **Slab mobilities move the layer to z = 0** (2026-12-23, M6 WP12), where Wannier90 can localize its
    functions, and need the 2D Coulomb cutoff, set by the user. EPW runs with spin–orbit coupling but
    not with magnetism. Impurities are ionized dopants at a density the user gives.
52. **Superconductivity is a property of its own** (2026-12-23, M6 WP13), on the coupling steps of the
    mobility: α²F and λ, T<sub>c</sub> (Allen–Dynes and the linearized isotropic equation), then the
    gap. μ* is the user's setting, applied after α²F, so another one costs seconds. Equations that
    have no T<sub>c</sub> to find are skipped and the workflow still counts as done. EPW runs with
    ultrasoft or PAW files need `ecutrho` = 4 × `ecutwfc`: with two grids its coupling is wrong
    without an error, so PWGui refuses them, for mobilities too.
53. **Single excitons are looked at on request** (2026-12-23, M6 WP14), not planned as workflow steps:
    ypp takes seconds, and which exciton and where its hole sits are questions one asks of a finished
    BSE run. Its files stay in the workflow's directory and are used again. ypp's text files and
    cubes are enough, so Yambo's databases are not read and netCDF is still not needed.

54. **GW and BSE take collinear magnets and spin–orbit coupling** (2026-12-24, M6 WP15). The finished SCF's
    magnetization says how many bands each spin fills, and the run behind Yambo is smeared without a
    fixed magnetization, which p2y refuses. Noncollinear magnets and Hubbard U stay refused, so
    magnetic oxides that need a U cannot be done yet.

55. **One self-contained installer per system** (2026-12-24, for M8, after Environ), built with conda's
    `constructor`: GUI, codes and MPI in the user's folder, Yambo in its own environment (it needs an
    older Open MPI). Not a plain AppImage: it is unmounted when the window closes, under jobs that
    still run. Linux first, then macOS on Apple silicon, where conda-forge has QE only as 7.6 (its
    schema and tests come first) and no Yambo or BoltzTraP2. **Windows is later work** on a Windows
    machine, native rather than WSL2: MSYS2 builds QE 7.6 and Wannier90, apparently without MPI; job
    control and the SSH transport need porting, and Yambo has no known native build. GPU builds
    can be tried there too. Pseudopotentials stay a download on request.

56. **Implicit solvation is a pair of runs with a second pw.x** (2026-12-24, M6 WP6). Environ is a code of
    its own in the registry, because its pw.x is another build of QE. A solvation energy is the difference
    of two Environ runs, never of one and the plain SCF, whose correction for periodic images differs.
    Electrolytes and electrode potentials are left for later.

57. **M7 starts with batches** (2026-12-24, plan in M7.md): one setup over many structures, then the
    comparison table, MD analysis, custom flows, the editor and interfaces. A batch is a record over
    independent jobs, not a job. All its runs share one pseudopotential per element and the highest
    cutoffs any element needs, so that their energies can be compared.

58. **Custom flows are trees of calculations and properties** (2026-12-24, M7 WP4): a JSON file without a
    structure, planned into a normal workflow. A calculation does not inherit settings from the one
    above it. The editor (WP5, the same day) edits this file; its drawing follows from the tree.

59. **Interfaces are made from two slabs** (2026-12-24, M7 WP6) with PWGui's own lattice matching, not
    pymatgen's: equivalent cells once, with strain and twist. With this, M7's work packages are done.

60. **QE 7.6 is supported beside 7.5** (2026-12-24, M8 WP1), and is the version the installers will carry. Its
    epsilon.x gives a susceptibility four times too large without spin; PWGui corrects exactly that version
    and notes it, instead of refusing it or shipping a patched build.

61. **M9 adds more codes** (2026-12-24), chosen by the user from a list: lattice (phonopy, phono3py), molecules
    (xTB, Packmol), electronic structure (IFermi, KCW, WannierBerri, WannierTools, Z2Pack), spectra and bonds
    (xspectra.x, GIPAW, critic2), structures (icet, PyXtal) and DFT-D4. Machine-learned potentials were
    offered and not chosen.

62. **Only free and open-source codes** (2026-12-24, user). PWGui integrates, runs and bundles nothing else, not
    even as an optional program the user installs. LOBSTER was dropped for this reason.

63. **Crash reports stay on the user's computer** (2026-12-24, M8 WP5): no telemetry, no upload. Settings files carry
    a format number; an older PWGui reads a newer file as far as it can and copies it before writing.

### Still open (not needed for M0)
- **Property priority:** elastic constants and EOS (M5) before phonons and NEB (M6)? This is the current default.
- **Final project name:** "PWgui" clashes with QE's Tcl/Tk tool. The Python package name `pwgui` is a working name;
  renaming before the first public release is cheap, after it's expensive.

---

## 9. Prior art worth studying
- **QE PWgui** (Tcl/Tk): schema-driven input editing. It's the precedent for §3.2.
- **BURAI** (Java): a full QE GUI with builder, viewer and band/DOS plots. Good UX reference; development has stalled.
- **AiiDAlab QE app**: Jupyter-based wizard. Good reference for protocols and defaults (fast/moderate/precise).
- **aiida-quantumespresso**: workflows, protocols and error handlers to borrow logic from.
- **custodian** (pymatgen): error-handler patterns.
- **XCrySDen, VESTA**: visualization conventions users expect.
- **SSSP, Materials Cloud SeeK-path**: verified defaults and k-paths.

---

## 10. Codes built on QE (decided 2026-12-16, §8 decision 32)

Many codes start from a pw.x run: they read its `prefix.save` (or a converted copy) and compute
what plain DFT can't. PWGui would drive them the way it drives `dos.x` and `pp.x` since M2, as
workflow steps after an SCF. Their options live in core, each input is rendered just before its
step runs, and the outputs become results and plots. All candidates below are in scope (WEST and
BerkeleyGW aside), split over M5 and M6 (§10.3).

### 10.1 Candidates

| Code | What users get | Interface to QE | On the dev machine | Licence | Depends on |
|---|---|---|---|---|---|
| **Wannier90** (+ `pw2wannier90.x`) | Wannier functions: interpolated bands, tight-binding Hamiltonians, centres and spreads; the basis for EPW, WannierTools and Z2Pack | nscf on a full uniform mesh → `wannier90.x -pp` → `pw2wannier90.x` → `wannier90.x` | yes (with QE) | GPL-2 | — |
| **Yambo** | GW quasiparticle gaps and corrected bands; BSE optical absorption with excitons | nscf with many empty bands → `p2y` (in `prefix.save`) → `yambo` setup → GW or BSE run | no | GPL-2 (since 5.0) | M5 convergence tests |
| **turboTDDFT** (`turbo_lanczos.x`, `turbo_davidson.x`, `turbo_eels.x`, `turbo_magnon.x`; part of QE) | Optical absorption (TDDFPT), EELS, magnon spectra | Reads the SCF's `prefix.save` | yes | GPL-2 (QE) | — |
| **EPW** (part of QE) | Electron–phonon coupling: mobilities, superconducting T<sub>c</sub>, phonon-limited lifetimes | `ph.x` on a coarse q-mesh + Wannier90 → `epw.x` | yes | GPL-2 (QE) | M6 phonons, Wannier90 |
| **Bader** (Henkelman) / **critic2** | Atomic charges and volumes; QTAIM critical points | Cube files from `pp.x` (we have them since M2); `pw2critic.x` | critic2: no | Bader: check; critic2: GPL-3 | — |
| **BoltzTraP2** | Transport: Seebeck coefficient, σ/τ, electronic thermal conductivity | Band energies on a dense mesh (nscf); Python package | no | GPL-3 | — |
| **Environ** (pw.x plugin) | Implicit solvation and electrochemical interfaces (e.g. the M3 slabs in water) | `pw.x --environ` with `environ.in`; needs a pw.x built with Environ (built, M6 WP6; 3.1.1 works with QE 7.5) | no | GPL-2 | — |
| **KCW** (`kcw.x`, part of QE) | Koopmans-compliant band gaps and alignment | After Wannier90 | yes | GPL-2 (QE) | Wannier90 |
| **xspectra.x** (part of QE) | XANES/K-edge spectra | Core-hole pseudopotentials, supercell | yes | GPL-2 (QE) | core-hole pseudos |
| **WannierTools**, **Z2Pack** | Topological invariants, surface states | Wannier90's `_hr.dat` (WannierTools); Z2Pack drives pw.x itself | no | GPL-3 | Wannier90 |

WEST and BerkeleyGW (GW, also on QE) are left out for now. Yambo covers GW and BSE in one code.

**Yambo facts to check before planning** (like M3's §0):
- `p2y` refuses ultrasoft and PAW files: GW/BSE needs norm-conserving pseudopotentials (PseudoDojo
  NC, SG15). Reported on Yambo's forum ([p2y error](https://www.yambo-code.eu/forum/viewtopic.php?p=8288),
  [NC only](https://www.yambo-code.eu/forum/viewtopic.php?p=2245)).
- Yambo writes its own input templates: `yambo -F gw.in -gw0 p -g n …` for GW and `-optics`
  `-kernel` for BSE ([ENCCS tutorial](https://enccs.github.io/max-coe-workshop/day5-tutorials)).
  The flags changed between 4.x and 5.x.
- The latest release found is 5.3 (2025); fully GPL since 5.0
  ([5.3](https://www.yambo-code.eu/2025/02/12/yambo-release-5-3/),
  [GPL](https://yambo-code.org/2021/05/25/yambo-5-0-x-release/)).
- To check: symmetry (fractional translations, `force_symmorphic`), spin-orbit, the text outputs
  (`o-*.qp`, `o-*.eps*`) vs the netCDF databases, and MPI parallel variables.

### 10.2 How: one pattern for every code

1. **Code registry in core** (`core/codes/`): each code declares its executables, a version
   probe (run in a temporary directory, like pw.x's), its licence, citation and web page. Its
   location is in `Config` (`codes.<name>.bin_dir`, else QE's bin dir). A missing code disables
   its properties, with a tooltip naming what to install, as the `builders` extra does for slabs.
2. **Inputs from upstream where possible.** Yambo writes its own templates: PWGui runs
   `yambo -F … <flags>` in a temporary directory, sets the variables it manages in that text and
   pins the generated templates per Yambo version in tests. This follows the `.def` rule: never
   a hand-written full template. Wannier90 has no machine-readable schema, so its keywords become
   a typed subset plus Expert overrides, as in the pw.x dialog.
3. **Options and properties in core:** new properties (`wannier_bands`, `gw_gap`,
   `bse_absorption`, `optics_tddfpt`, `bader_charges`) and one options dataclass per code
   (`WannierOptions`, `GwOptions`, `BseOptions`), in eV and Å. `plan_from_options` adds the steps,
   e.g. GW: scf → nscf (enough empty bands) → p2y → yambo setup → yambo GW. Inputs are rendered
   just before each step runs (existing rule), so they use the parent's real outputs.
4. **Requirements as issues:** NC pseudopotentials for Yambo (`gw.pseudo_not_nc`), a full mesh
   without symmetry for Wannier90 (`wannier.mesh`), enough bands (`gw.bands`). Each gets positive
   and negative tests. Where a smart default exists, it is the default. Example: SCDM projections
   (`pw2wannier90.x` `scdm_proj`) spare users from choosing Wannier projections by hand.
5. **Runner:** steps already run programs other than pw.x (dos.x, projwfc.x, pp.x). Generalize
   the step to any program with its own working directory, command line and inputs (`p2y` runs
   inside `prefix.save`, Yambo takes `-F` and `-J`), with ranks per step.
6. **Parsers and analysis** read text outputs first (`.wout`, `_band.dat`, Yambo's `o-*` files),
   so the core needs no netCDF. Analysis runs in `check_workflow` as now. Plots reuse
   `CurvesPlot`: DFT and GW-corrected bands overlaid, ε₂(ω) with excitons marked, Wannier centres
   in the 3D view.
7. **Decks:** exported decks include these steps. `run.sh` checks for each executable and names
   any that is missing.
8. **Tests:** fake `wannier90.x`, `p2y`, `yambo` in `fake_qe`, replaying real recorded runs
   (`PWGUI_FAKE_STEPS` layout, fixtures from a `tools/make_*_fixtures.py` with the privacy
   check). Integration markers per code (`-m wannier90`, `-m yambo`), skipped when a code is
   missing.
9. **Licences and credit:** codes run as separate programs and are never bundled or linked.
   Results show what to cite for each code that produced them.
10. **Convergence:** unconverged GW and BSE numbers are meaningless (bands, response cutoff,
    k-mesh). GW therefore comes after M5's convergence-test recipe, generalized to any parameter.

### 10.3 Order: split over M5 and M6

Ordered by dependency (efforts ±50%; each milestone's plan, `docs/implementation/M<n>.md`, details
them):

| Milestone | Content | Effort | Why there |
|---|---|---|---|
| M5 | Code registry and generalized program steps | 3–5 days | Everything else uses them |
| M5 | **Wannier90** (SCDM projections by default, interpolated bands vs DFT) | 2–3 weeks | Installed with QE, no new dependency; EPW, KCW and topology build on it |
| M5 | **turboTDDFT** optics (ε(ω), EELS) | 1 week | Part of QE; the cheap optics baseline before BSE |
| M5 | Bader/critic2 charges, BoltzTraP2 transport, Environ solvation | 3–5 days each | Independent; use cubes and meshes we already make |
| M6 | **Yambo GW** (QP gap, corrected bands, convergence scans) | 3–4 weeks | Needs M5's convergence-test recipe, generalized to any parameter |
| M6 | **Yambo BSE** (absorption, excitons) | 2–3 weeks | Reuses GW's setup and screening |
| M6 | **EPW** (mobility, T<sub>c</sub>) | 3–4 weeks | Needs M6's phonons and M5's Wannier90 |

KCW, xspectra.x, WannierTools and Z2Pack are in M9. GW and BSE are costly. While runs are local
only, they suit small cells, and they raise M4's priority (remote execution).

**Decisions (2026-12-16):**
- **GW-ready pseudopotentials:** ticking GW or BSE selects a norm-conserving PseudoDojo family by
  default (downloaded only on request, against pinned sha256 values, like every family). An
  ultrasoft or PAW file in a Yambo workflow is an error naming the file and suggesting the family.
- **netCDF is an optional extra** (like pymatgen for builders). The core reads Yambo's text
  outputs (`o-*`: gaps, bands, spectra); netCDF4 is imported lazily, only for what needs Yambo's
  databases (exciton analysis).
