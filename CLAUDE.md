# CLAUDE.md

Guidance for Claude Code (and human contributors) working in this repository.

## What this is
**PWGui** (working name) is an open-source (**GPL-3.0-or-later**) desktop GUI for **Quantum ESPRESSO**, with
MedeA-VASP-like functionality: structure builders, calculation setup with smart defaults, job execution and
results analysis.
- Roadmap and architecture: [`PLAN.md`](PLAN.md).
- Current milestone: **M9, more codes** ([`docs/implementation/M9.md`](docs/implementation/M9.md)): WP1 (phonopy), WP2 (phono3py), WP3 (Packmol, xTB) and WP4 (IFermi) done.
  **M8, polish and distribution** ([`docs/implementation/M8.md`](docs/implementation/M8.md)):
  WP1 (QE 7.6), WP2 (Linux installer), WP4 (documentation) and WP5 (crash reports) done; WP3 (macOS) needs a Mac. Windows and GPU builds are not part of it.
  **M7, batches, comparison, MD analysis, workflow editor**: WP1 (batch), WP2
  (comparison table), WP3 (MD analysis), WP4 (custom flows), WP5 (workflow editor) and WP6 (interfaces) done ([`docs/implementation/M7.md`](docs/implementation/M7.md)).
  **M6, phonons, NEB and beyond DFT**: WP1–WP5 (phonons, resume, vibrations, F_vib in phase diagrams, NEB), WP7 (Yambo GW), WP8 (Yambo BSE), WP9 (EPW mobility), WP10 (monitor), WP11 (retry), WP12 (Hall, impurities, spin–orbit, slabs in EPW), WP13 (superconductivity), WP14 (single excitons), WP15 (spin and spin–orbit in GW and BSE) and WP6 (Environ) done; converged references open
  ([`docs/implementation/M6.md`](docs/implementation/M6.md)).
  **M5, properties and codes on QE: done** (WP1–WP10 and WP12; WP11 Environ
  moved to M6, PLAN decision 40). Plan: [`docs/implementation/M5.md`](docs/implementation/M5.md).
  **M4, Remote execution** (Slurm over SSH, PWGui's supervisor on the cluster, local mirror of
  each remote job; [`M4.md`](docs/implementation/M4.md)) is built (WP1–WP5) and tested against
  offline fakes; its WP6 acceptance on a real cluster is still open (`pytest -m cluster`,
  needs an interactive login). Follow each plan's work-package order and its decisions; if the
  implementation has to deviate, update the plan in the same change. M0–M3
  ([`M0.md`](docs/implementation/M0.md) … [`M3.md`](docs/implementation/M3.md)) are done,
  except the first CI run on GitHub.
- Execution is local or on a Slurm cluster over SSH (`core/remote/`, no PBS or other schedulers
  yet), plus **exported input decks** (`pwgui export`).

## Commands
```bash
conda env create -f environment.yml && conda activate pwgui   # dev env (conda-forge)
pip install -e ".[dev,gui,builders,phonons,fermi]"

pwgui-gui                          # run the desktop app (or: python -m pwgui.gui)
pwgui jobs list [--project P]      # detached/remote runs; `jobs sync|fetch|cancel` a remote mirror
pwgui run S W --properties bands,dos   # a workflow (also `export --properties`); `pwgui workflow show|cancel|resume`
pwgui run S W --properties hubbard --hubbard Fe-3d=0   # U by linear response (hp.x); prints the HUBBARD card
pwgui report                       # versions of PWGui and its parts, and the last crash; printed only, never sent
pwgui codes                        # the codes PWGui runs: programs found, versions (core/codes)
pwgui thermo P.pwgui --phase A:2 --phase B:2 --reservoir O=O2@REF --reservoir Pt=solid@BULK --temperature 300:900 --pressure 1e-6   # phase diagram of finished runs
pwgui run S W --insulator --properties phonons   # ph.x, q2r.x, matdyn.x: dispersion, DOS, F_vib; --phonon-qspacing
pwgui run S W --properties vibrations   # a molecule's modes and infrared intensities (ph.x at Γ)
pwgui run S W --properties optics   # epsilon.x spectra (norm-conserving only)
pwgui run S W --properties transport --transport-temperatures 300,600   # BoltzTraP2: S, σ/τ, κe/τ
pwgui run S W --properties fermi_surface   # dense nscf mesh; then `pwgui fermi W [--energy EV] [--interpolation N] [--csv F]` (IFermi)
pwgui run S W --properties bader   # Bader charges (the bader program; PAW = all-electron partition)
pwgui run S W --properties tddfpt   # molecular absorption (Γ); `eels --eels-q 0.5 0 0` for the loss function
pwgui run S W --properties wannier   # SCDM Wannier functions (Wannier90 + pw2wannier90.x); --wannier-mode isolated|erfc|projections
pwgui run S W --insulator --properties gw   # G0W0 gap and bands (Yambo, norm-conserving); --gw-kspacing --gw-bands --gw-block --gw-check
pwgui run S W --insulator --properties bse   # absorption with excitons on the GW run; --bse-range V C --bse-solver haydock
pwgui workflow exciton W --state 1 --hole-atom 1   # what an exciton of a finished BSE run is made of; its wavefunction as a cube (ypp)
pwgui run S W --insulator --properties mobility   # phonon-limited mobilities (EPW); --mobility-temperatures 100:500:50 --mobility-fine-kspacing --mobility-hall z --mobility-impurities 1e17
pwgui run S W --properties superconductivity   # λ, Tc and gap of a metal (EPW); --supercond-muc 0.13 --supercond-gap isotropic|anisotropic|none
pwgui run S W --properties solvation   # energy and work function in an implicit solvent (Environ's pw.x); --solvent-permittivity --solvent-model
pwgui run A W --study neb --final B --images 7   # transition state (neb.x) between two structures; resume when out of steps
pwgui workflow retry W --fix --set electrons.mixing_beta=0.3 --option gw_nbnd=200   # a stopped workflow with other settings; prints what runs again, --yes runs it
pwgui batch run A.cif B.cif --project P   # one setup over many structures (options of `run`); --dry-run; `batch show|continue`
pwgui compare P [--batch B] [--sort KEY] [--reference ID] [--csv F]   # runs side by side: ΔE, formation energies, gaps; --list
pwgui build interface SUB OUT --film F [--list] [--match N] [--max-strain %]   # two slabs in a common cell
pwgui build pack OUT --molecule H2O:32 --density 1 | --box a,b,c | --around SLAB   # molecules in a box (Packmol)
pwgui build xtb IN OUT   # quick relaxation with GFN-xTB (tblite); a start for DFT, no energies
pwgui flow list|show|save|settings   # custom workflows (JSON); `run S W --flow NAME|FILE`, also `export`, `batch run`
pwgui md RUN [--project P] [--skip PS] [--csv DIR] [--xyz F]   # temperature, g(r), diffusion of an MD run
pwgui run S W --study convergence|eos|elastic   # a scan (`--scan`, `--volume-*`, `--strains`); prints the result
pwgui run S W --study phonopy --supercell 2 2 2   # phonons from forces in displaced supercells (phonopy); `--study qha` = thermal expansion
pwgui run S W --study phono3py --supercell 3 3 3   # lattice thermal conductivity; `pwgui conductivity W [--mesh A B C] [--exact] [--zt TRANSPORT_W --tau FS]`
pytest -m "not qe"                 # unit + GUI tests (GUI runs offscreen with PWGUI_NO_3D=1)
python tools/fetch_test_pseudos.py DIR   # test pseudos for `-m qe` (pinned sha256; never commit them)
pytest -m qe                       # integration: pw.x on PATH + PWGUI_TEST_PSEUDO_DIR (+ PWGUI_TEST_MPIRUN for 2 ranks);
                                   # `-m wannier90|bader|boltztrap2|yambo|environ|molecules` select tests that need those codes (each skips without its program;
                                   # PWGUI_TEST_YAMBO=<bin dir>, PWGUI_TEST_ENVIRON=<dir of Environ's pw.x>, PWGUI_TEST_MOLECULES=<bin dir of packmol and tblite>)
pwgui cluster connect NAME; PWGUI_TEST_CLUSTER=NAME PWGUI_TEST_PSEUDO_DIR=DIR pytest -m cluster   # M4 acceptance on a real Slurm cluster (interactive login, minutes to hours)
pytest tests/gui/test_calc_setup.py -k ecutrho   # single test
ruff check . && ruff format .      # lint + format
mypy                               # strict on pwgui.core
lint-imports                       # core/cli must not import Qt or the GUI
python tools/check_spdx.py         # SPDX headers

python tools/fetch_qe_defs.py qe-7.6   # vendor upstream .def files for a QE tag
python tools/build_schema.py           # regenerate committed schema JSON (must be reproducible)
```

## Architecture rules (non-negotiable)
- **`pwgui.core` never imports Qt** (PySide6) or any GUI or plotting library. The GUI (`pwgui.gui`) is a thin
  layer over core APIs. Import-linter enforces this in CI.
- Every user-visible action is a core API call, so it is scriptable and testable headless. The CLI
  (`pwgui.cli`) is also a thin wrapper.
- **Structures are immutable.** Edits return a new `Structure`, with provenance pointing to the parent. `Structure.id`
  is a content hash. `Structure` holds read-only arrays, not an `ase.Atoms`: use `from_ase()` / `to_ase()` (copies).
- **Input generation is deterministic:** the same inputs give byte-identical `pw.in`. Golden-file tests depend on it.
- The **QE input schema comes from QE's own `.def` files**. They are parsed by `core/qe/schema/defparser.py` into
  per-version JSON under `core/qe/schema/data/qe-<ver>/`. Never hand-edit the JSON; fix the parser or the build
  script. New QE versions are added with the fetch and build tools, never by copying.
  The vendored `.def` files (`schema/defs/qe-<ver>/`) are unmodified upstream copies. The parser recovers from
  known upstream defects. Unknown constructs become `ParseWarning`s, and the tests fail on any warning not
  pinned in `KNOWN_UPSTREAM_WARNINGS`. Handle new constructs in the parser; never pin a warning just to
  silence it.
- **Calculation options live in core:** `core/qe/options.py` `CalcOptions` → `build_pw()`. The dialog
  (`options()`) and the CLI flags are views of it. Defaults (precision levels, thresholds, smearing, spin,
  pseudopotential preference) belong there, never in the GUI. `CalcOptions` is in eV, Å, fs and GPa;
  `build_pw` converts to Ry, bohr and Ry time with `pwgui/units.py`. Only values that differ from pw.x's
  defaults are written.
- pw.x facts shared by the GUI and the writer (managed variables, which namelists are read for a calculation)
  live in `core/qe/pw_rules.py`. Don't duplicate them in the GUI.
- **Persistence formats are versioned JSON:** `Structure.to_dict()`, `PwCalculation.to_dict()` (pseudos as
  filename + md5), `Workflow.recipe()` and the deck's `pwgui.json` each carry a `format` number. Project
  databases migrate through `core/project/db.py` `MIGRATIONS`: append a step, never edit a released one. A pseudo md5 mismatch on load
  is an error, never a silent substitution.
- No global mutable state: pass `Config` explicitly. `Config` is frozen: `with_value()` and then `save()`.
  `Config.load()` is the effective config (environment overrides applied); `load_file()` is what gets edited
  and saved.

## GUI (`src/pwgui/gui/`)
- The GUI calls core for everything: the former `gui/_interim.py` stand-ins were all replaced by M0 WP6.
  Don't add GUI-side stand-ins for missing core APIs; a missing feature is a disabled `_planned()` action.
- `main_window.py` holds actions, menus and docks. Features that don't exist yet are **disabled actions whose
  tooltip says "Planned for M…"**, built with `_planned()`. Keep this when adding menus, and enable the action
  when the feature lands.
- `dialogs/calc_setup.py` produces `parameters()` as a `{namelist: {var: value}}` mapping, and `calculation()`
  wraps it in a core `PwCalculation`. The preview is `to_text(force=True)` and the issues are `validate()`, plus
  run-setting checks. Issues are shown inline under the field (keyed by `"namelist.var"`, most severe wins) and
  in the issues list. `set_options()` is the inverse of `options()`. `set_calculation()` starts from an existing
  calculation through core `options_from`/`with_leftovers`, so values no field can show end up as Expert
  overrides, never silently changed.
- The dialog's Properties section is a view of `CalcOptions.properties` and `PostOptions`. With
  properties ticked, `workflow()` is core `plan_from_options`, and the preview gets one tab per step
  from `render_all`. Step issues are keyed `property.<name>` (`post.path` for the band path), and
  core `unavailable_properties` disables what the calculation cannot have. "Band structure" and
  "DOS/PDOS" calculation types tick their properties on an SCF; they are never a calculation of
  their own.
- Design: Fusion style, tokens in `theme.py` (light/dark, one accent, semantic colors ≥ 4.5:1). Use the label
  `role` property (`issue-error`, `muted`, `heading`, …) instead of hard-coded colors. Issue text always carries
  a prefix ("Error:"), so meaning never depends on color alone. Form pages are at most 720 px wide.
- Structure documents (`gui/documents/structure.py`) show the 3D view over the atom table
  (`widgets/atoms_table.py`). Every edit is a core call (`Structure.with_*`, `core/structure/edit.py`)
  emitted as `edited(structure, text)` and pushed on the document's `QUndoStack`. In a project, edits
  are stored only by Save Structure to Project (one child per save); `ask_save_structures` is the
  prompt that tests patch. The document's tools sit at the front of the view's tool bar:
  `mode` "select" or "measure" (`pick()`, core `measure.measure`, minimum image chained in pick
  order; `view.set_measurement` draws it), and Add Atom / Move (`gui/dialogs/edit_atoms.py`,
  core `edit.add_atom`, `translate`, `set_position`, `placement_issues`). Tests drive clicks
  through `_on_atom_clicked(index, additive)` and patch the dialogs' `exec`.
- `StructureView` (pyvistaqt/VTK): call `dispose()` before discarding it, and use `clear_actors()`, not
  `clear()`, which also removes the lights. Never override `QWidget.render`; the view uses `redraw()`.
  New geometries (`set_atoms`: trajectory steps, live relax updates, edits) keep the user's camera.
  It is framed along `default_view()`, which keeps atoms apart on screen (the isometric view stacks
  diamond Si's two atoms): on the first draw, by Reset, and on resizes until the user moves the
  camera. Framing after a resize waits one event-loop turn: VTK fits the render window's aspect,
  which is resized after the widget. Never `camera.zoom()` after `reset_camera()` (it compounds).
- On Wayland, `app.py` forces `QT_QPA_PLATFORM=xcb`, because VTK's Qt widget needs X11/GLX. It first
  probes the X server (libX11 in a child process). After a GNOME Shell restart, a shell's `XAUTHORITY`
  is stale and Qt would abort. The probe then switches to the newest working
  `.mutter-Xwaylandauth.*` cookie, or falls back to native Wayland with `PWGUI_NO_3D=1`. `PWGUI_NO_3D=1`
  replaces the 3D view with a placeholder (CI, remote sessions).
- GUI-only state (layout, theme) uses QSettings in `gui/settings.py`. Everything shared with the CLI (QE
  executables, MPI launcher, pseudo dirs) is `pwgui.config.Config`. The GUI keeps the effective config in
  `MainWindow.config`; Preferences edits `Config.load_file()`. Its Codes page finds programs
  with the settings as entered and reads versions only on "Check Versions" (in the background).
- `MainWindow.project` is the open `Project` (or `None`: session mode). Project calls go through
  `_project_call()`, which reports errors in a dialog. They are small SQLite writes and run on the GUI thread.
  Jobs carry `project_calc=(root, id)`, and `_record_job` keeps the database in step with the job's status.
  A workflow is one `Job` (`submit_workflow`, `project_workflow=(root, id)`): the poll task checks steps
  as they finish (`check_workflow`, off the GUI thread) and leaves them in `job.check`, which
  `_record_workflow_job` records with `record_workflow`.
- "Run on" in the setup dialog lists `Config.clusters`. A cluster target shows the Slurm fields
  (time limit, partition, account, QOS, nodes) prefilled from the profile and a `job.sh` preview
  tab (core `batch_script`). `cluster_profile()` is the profile with those edits; the time limit
  becomes `RunSpec.timeout_s` (core `parse_slurm_time`). `run_cluster`/`run_nodes` go to
  `MainWindow.submit_job/submit_workflow` and `Job.cluster`; cluster jobs skip the
  `run.max_parallel` limit, and Run connects first (`Connection.connect()`, askpass) off the GUI thread.
- Cluster jobs in the GUI: `Job.remote`/`cluster_text` (`lab · Slurm 5150`), the panel's Cluster
  column and `status_text` ("Queued on cluster", "Running (disconnected)"). The monitor banner and
  both Connect/Fetch/Delete Remote Files buttons call `JobManager.connect_cluster`,
  `fetch_remote`, `delete_remote_files` (background; only Connect may open a login). Delete asks
  through `jobs_panel.ask_delete_remote` (tests patch it) and needs a finished job.
- Project tree (`widgets/project_explorer.py`): context-menu actions are signals that `MainWindow`
  carries out through core (`rename_*`, `plan_deletion`/`delete`). Deletion always goes through a
  `DeletionPlan` shown in `ask_delete`, and it never removes anything but `calcs/<uuid>` and
  structure files. `reopen_last_project()` is called only from `app.main`.
  Workflows sit under their structure with their steps (run order) under them. A step is
  renamed or deleted only with its workflow.
- A workflow job's monitor adds a steps table (`Job.step_info`, `step_messages`) and one output
  tab per step (`step_outputs`; `Job.output`, for the jobs panel, has them all under `step_header`
  lines). `progress`/`targets` belong to `Job.progress_step`, the latest pw.x step;
  `Job.step_progress` says how far each step got, with the series to plot (`step_plots`,
  `series_table`). It follows the running step until `pick_step`. A workflow without a live job opens through
  `workflow_view` (in the background).
- Job monitor (`gui/documents/monitor.py`) and plots (`gui/plots.py` `SeriesPlot`): thresholds come from
  core `RunTargets`, never from the GUI. Parsing happens in the `JobManager` poll task, and the GUI reads
  the frozen `Job.progress`. Every plotted series also appears in a table. Tests assert on `series()`
  and `thresholds()`, not pixels. Disable pyqtgraph's SI prefixes: the axis label carries the unit.
- Bands & DOS (`gui/documents/electronic.py`) show core `load_electronic` (read in the
  background) through the pure helpers of `core/workflow/electronic_data.py`. One energy zero
  per document, legends outside the plots (curve list, labelled points), tests on
  `CurvesPlot.curves()`/`points()`/`lines()`.
- Builders (`gui/dialogs/builders.py`) are views of core builders: `BuilderDialog.compute()`
  returns core issues and the result, tests read `structure()`/`issues()`, and the result is
  `dialog.built` (never `result`: it is `QDialog.result()`). `MainWindow.open_builder(kind)`
  opens the result as a new document. Buttons in dialogs other than the default are not
  auto-default.
- Database search (`gui/dialogs/database_search.py`) is one non-modal dialog per window
  (`MainWindow.open_database_search()`), kept with its results; `import_requested` opens a
  structure. One background task per database, dropped by a generation counter on Stop or a
  new search; failures stay in that database's row (`OptimadeError.reason`, "unreachable" and
  "timeout" everywhere = offline). Tests serve `tests/data/optimade/` by patching
  `optimade._download`. Qt item views re-show cell widgets: create them when needed, don't hide.
- Studies (`gui/documents/study.py`: `StudyDocument` for convergence, `EosDocument`,
  `ElasticDocument`) show core
  `load_study` (read in the background; reopening reads again). Calculation types in `STUDY_TYPES` set `CalcOptions.study` on an
  SCF and disable the properties. "Use These Values" is `MainWindow.new_calculation(revise=…)`
  with core `suggested_options`. Tests read `ScanView.result`, `plot.marker()`/`thresholds()`.
- Hubbard U (`gui/documents/hubbard.py`) shows core `load_hubbard` (hp.x's table, read in the
  background); "Use Computed U…" is `new_calculation(revise=…)` with core `computed_u_options`.
- Volumetric data (`gui/documents/volume.py`) reads cubes in the background
  (`core/workflow/volumetric.py`). `StructureView.set_volume` draws isosurfaces on a
  downsampled grid; tests read `view.isosurfaces`/`view.plane` and `SlicePlot.values()`. The
  document owns a 3D view: dispose it.
- Results (`gui/documents/results.py`) come from a `ResultsSource`: the stored results JSON (core
  `results_table`, `input_rows`), never a re-parse in the GUI thread. pw.out and pw.in are read in the
  background. Document actions are signals that `MainWindow` carries out. Deck export goes through
  `gui/export.py`.
- Document tab titles go through `main_window.tab_label()`: a lone `&` is a Qt shortcut marker
  (it vanishes). Tests read titles with `MainWindow.tab_title()`.
- Never block the GUI thread on subprocesses or I/O. Use `gui/workers.run_in_background(fn, on_done,
  owner=widget)`.
- Screenshots for visual checks: on GNOME/Wayland, `QScreen.grabWindow` returns black. Use `widget.grab()`, and
  `plotter.screenshot()` for the VTK view. Keep throw-away screenshot scripts outside the repository.

## Wannier90 (`core/qe/wannier.py`, M5 WP7)
- Property `wannier` = SCF → `wnscf` (pw.x `nscf` on the explicit full mesh, `nosym`) → `w90pp`
  (`wannier90.x -pp pwgui`) → `pw2wan` (`pw2wannier90.x`) → `w90` (`wannier90.x pwgui`). Seed name
  `pwgui` (`post.WANNIER_SEEDNAME`). Wannier90 takes its seed name as an argument, not `-in`:
  `Step.arguments`; `wannier90.x -pp` logs no "All done", so `Step.done_marker` is
  `pwgui.nnkp written`. Steps copy their predecessors' files (`RenderedStep.copy_files`).
- SCDM projections (no orbital choice): `isolated` (occupied bands, insulators) or `erfc`
  (entangled), or explicit `projections` (Expert). `erfc` fits μ, σ and `dis_froz_max` to the
  bands' projectability (`wproj`: projwfc.x on the `wnscf` run, `wannier.fit_scdm`, the
  `|psi|^2` of its stdout; the frozen window ends where the fit falls to 0.9). The Wannier steps
  read the fit from `wproj`'s output, so they are `provisional` until it ran and a deck refuses
  them. `wannier_fit=False` (`--wannier-no-fit`) uses μ = E_F + offset and σ instead. The number of
  functions comes from `PP_CHI` (Σ(2l+1)), else it is a required setting.
  Spin-polarized and noncollinear runs are refused (`wannier.spin`). Wannier90's k-list must be in
  its own order (first index slowest), identical in the nscf input and the `.win`.
- `wbands` (pw.x `bands`, `wannier_compare`) runs after `w90` at Wannier90's interpolation
  points (`render_step(steps_dir=…)` reads `w90/<seed>_band.kpt`); it is skipped when `w90` is
  not done and left out of decks. `load_wannier` computes the deviation inside the frozen window;
  the document (`gui/documents/wannier.py`) shows centres (`StructureView.set_centres`), spreads
  and bands. Dispose it (3D view).
- Wannier90 built without MPI exits 0 on errors: success is the marker in `<seed>.wout`. The
  results (`analysis` kind `wannier`, `results.json.gz`) are read from `.wout` and `_band.dat`.

## Optics (`core/qe/optics.py`, M5 WP8)
- Property `optics` = SCF → `onscf` (nscf, automatic mesh, `nosym` + `noinv`: epsilon.x stops with
  "non uniform kpt grid" if time reversal reduces the mesh) → `epsilon` (`epsilon.x -in`,
  kind `eps`). Norm-conserving pseudopotentials only (PAW/US: "USPP are not implemented").
  epsilon.x has no `.def`: `optics.epsilon_text` writes its two namelists; it reads the nscf's
  outdir in place. Files: `epsr/epsi/eels/ieps_<prefix>.dat` (eV; columns x, y, z).
- **QE 7.6's epsilon.x gives χ four times too large without spin:** the step's analysis corrects exactly
  that version (`optics.needs_correction`). Never read those files without it.

## TDDFPT (`core/qe/tddfpt.py`, M5 WP8)
- `tddfpt` (molecules) = SCF → `turbo_lanczos.x` (`ipol = 4`) → `turbo_spectrum.x`; `eels` (solids at
  q) = SCF → `turbo_eels.x` → `turbo_spectrum.x` with `eels = .true.`. They read the SCF's outdir in
  place. Restrictions are issues (Γ only and no PAW for molecules; mesh, NC only and q ≠ 0 for
  EELS; no spin, no metals): tests assert on the codes. Spectra are in eV (`units = 1`);
  `chi` is e²a₀²/eV (α in bohr³ = χ·27.211).
  `epsil` is in Ry whatever `units` says.

## Phonons (`core/qe/phonon.py`, M6 WP1)
- Property `phonons` = SCF (`conv_thr` 1e-12) → `ph` → `q2r` → `phbands`, `phdos` (both matdyn.x).
  ph.x reads a title line first and writes `_ph0/` into the SCF's outdir, so these steps are planned
  last (nscf and bands steps copy that outdir). q2r.x and matdyn.x run serially.
- ε∞ and Z* come by themselves with fixed occupations only; smearing or tetrahedra = metal, no
  LO–TO splitting (`phonon.metal`). matdyn.x takes the LO–TO direction at Γ from the previous
  q-point, or the next if the previous is Γ: `dispersion_points` lists Γ twice inside a segment.
- Frequencies are in cm⁻¹ (imaginary < 0), read from `.modes` (6 decimals; `.freq` has 4).
  `zasr` and `asr` are the same rule. No free energy when > 1 % of the modes are imaginary.
- **Resuming** (`resume_workflow`, `resume_remote`, M6 WP2): only `plan_resume` changes a job
  record; steps in state `done` never run again. ph.x recovers from `_ph0/<prefix>.phsave`
  (`can_recover`), always without its `*.recover*` files. A resumed ph.x prints no q-point list:
  `PhOutParser` needs the earlier outputs (`earlier_outputs`) first.
- **Retrying with other settings** (`core/run/retry.py`, `core/workflow/revise.py`, M6 WP11):
  `plan_retry` alone decides which finished steps stay (same rendered input, same sources). A new
  step option must be a `PostOptions` field of the same name (or be in `_RENAMED`/`_WIRING`), so
  that `workflow_options` reads it back; the round-trip test covers every property. Steps that
  start anew keep their earlier files in `earlier/<n>/`, never beside the new ones.
- Load a job's workflow with `Workflow.load(path)`: cluster jobs have relative pseudopotential
  paths.
- pw.x exits 0 on an unconverged SCF: the supervisor fails that workflow step.
- An unconverged ph.x leaves no `CRASH`: `diagnose_post` reads `ph.out`.
- **Molecules** (`core/qe/vibrations.py`, WP3): property `vibrations` = SCF → `vib` (ph.x, one
  q = 0). ph.x refuses Γ-trick runs: `vibration_root` turns `KGamma` into a 1×1×1 mesh. Rigid
  motions are projected out of `<prefix>.dyn` by PWGui; never use dynmat.x's `asr = 'zero-dim'`,
  which spoils real modes. Charges in `.dyn` are E field, then displacement.
- **Animation:** `core/structure/modes.py` `mode_animation` (u(R) = u·exp(2πi q·R), R a lattice
  vector), played by `gui/widgets/mode_view.py`; tests call `advance()`. The documents own a 3D
  view: dispose them.
- GUI document `gui/documents/phonons.py`: tests read `band_plot`, `dos_plot`, `thermo_plot`.

## Finite displacements (`core/workflow/displacements.py`, `quasiharmonic.py`, M9 WP1)
- Studies `phonopy` and `qha`; the displaced supercells are variant steps. phonopy is imported only in `_phonopy()`/`_model()`.
  Results are `PhononData` (`supercell=True`): `phonon_data` dispatches on the study's kind, and `open_study` opens
  the phonon document.
- A supercell needs its extensive settings multiplied and its meshes divided (`variants._repeat_settings`): a new such pw.x
  variable needs a rule there.
- Forces need `conv_thr` ≈ 1e-15 Ry per atom, in the root too: its residual forces are subtracted.
- With GGAs the forces need a finer density grid than ph.x: compare at a higher `ecutrho` before suspecting the code.
- phonopy orders a supercell's atoms its own way: always map through `_order`.
- `qha` sums over a mesh's modes (`mesh_modes`), never over a DOS: its bins make α noisy. A low cutoff makes E(V) noisy; the
  check of B against the stress says so.
- `qha` never extrapolates: temperatures end where V(T) leaves the scanned volumes. GUI document
  `gui/documents/quasiharmonic.py` (no 3D view): tests read `plot`, `table`, `notes`.

## Lattice thermal conductivity (`core/workflow/conductivity.py`, `figure_of_merit.py`, M9 WP2)
- Study `phono3py`: variant steps with every atom displaced at random (`random_distance`, `random_seed`), fitted by symfc. Never go back to
  phono3py's systematic pairs by default: they need ten times the runs, and noise of 1e-4 eV/Å halves the result.
- `random_displacements` uses `RandomState`, whose stream is frozen: finished studies are read by regenerating them.
- The mesh note extrapolates (`endless_mesh`, 1/n): silicon's default 19³ is 16 % low though 13³ is only 9 % away. Keep it.
- `exclude_gamma_acoustic=True` always: without it the acoustic modes at Γ spoil the conductivity.
- phono3py's exact solver holds Python's lock: the GUI uses `load_apart` (a process of its own), never `load`. Results are kept in
  `phono3py/`, keyed by the forces.
- A variant's `conv_thr` is per atom: the parent's value is scaled to the supercell.
- ZT needs a relaxation time, which is the user's assumption: always say so. κe of BoltzTraP2 is at zero current, as ZT needs.
- GUI document `gui/documents/conductivity.py` (one of `STUDY_DOCUMENTS`): tests read `plot`, `path_plot`, `table`, `notes`.

## Transition states (`core/qe/neb.py`, M6 WP5)
- Study `neb` = `initial` → `final` (the root's calculation on `options["structure"]`) → `neb`
  (neb.x). The band reads both final structures at run time (positions only: labels, moments and
  constraints are the initial structure's), so it is `provisional` below relaxations.
- Pairing and interpolation are `core/structure/path.py`; PWGui writes every image, neb.x
  interpolates nothing. `num_of_images` ≥ 4.
- neb.x out of steps prints `JOB DONE` and exits 1: `diagnose_post` reads `neb.out`. Resuming
  writes `restart_mode = 'restart'` if `<prefix>.path` is complete; `nstep_path` counts the
  steps of all runs. `.path` is in Ha and bohr, `.dat`/`.int` in eV relative to image 1.
- The starting moments decide the magnetic state of every image: H + H₂ started at 1 μB per atom stays
  high-spin.
- GUI document `gui/documents/neb.py` (one of `STUDY_DOCUMENTS`; owns a 3D view: dispose it);
  tests read `profile_plot`, `error_plot`, `table` and `view`.

## Quasiparticle energies (`core/qe/gw.py`, M6 WP7)
- Property `gw` = SCF → `gwnscf` (irreducible mesh, `force_symmorphic`: p2y refuses fractional
  translations) → `p2y` → `yinit` (yambo without an input: a GW run without the setup stops
  silently) → `gw`, plus `gwbands` (pw.x path) and with `gw_check` `gwb50/75`, `gwg50/75`.
- **p2y and yambo exit 0 on every error.** Success is in the newest log or report
  (`Program` markers); `gw.error_message` reads the `[ERROR]` lines. Rarely every energy is `NaN`
  in a "successful" run: `Program.nan_files` fails the step.
- **Yambo has its own MPI library:** always `Config.launcher_for(program)`, never `cfg.mpirun`.
  QE's launcher would start N serial copies that all "succeed".
- Bands along the path = pw.x's bands + `interpolate_corrections`; never ypp's whole bands.
- Yambo rounds the dielectric matrix to whole G-shells: compare `block_size`, not Ry.
  `VXCRLvcs` stays at `ecutrho`. A resumed run writes `o-qp.qp_01`: `gw.newest`.
- **Spin** (WP15): the filled bands of each spin (`gw.filled`) come from the finished SCF's
  magnetization (`_Renderer._counted`); until then the GW steps are `provisional`. `gwnscf` is smeared
  and never has `tot_magnetization` (p2y aborts on two Fermi energies); after an SCF that had it,
  pw.x writes its one level twice (`read_bands`). Yambo's zero is then the Fermi level:
  `arrange_spins` shifts it. Always go through `channels()`, `qp_gap()` and `spin_gap`, never one
  spin's bands alone. Spinor bands hold one electron: `gw.window` doubles the numbers of bands.
- GUI document `gui/documents/gw.py` (no 3D view): tests read `band_plot`, `correction_plot`,
  `gap_table`, `check_table`.

## Absorption with excitons (`core/qe/bse.py`, M6 WP8)
- Property `bse` = the GW steps → `bse` (yambo) → `excitons` (ypp; not with Haydock). It reads
  `../gw/qp` in place: the screening variables must repeat the GW input's
  (`gw.screening_lines`), or Yambo recomputes it.
- Never name a Yambo job (`-J`) like its step: Yambo does not search `../gw/gw`.
- Yambo goes on with DFT energies if it cannot read `ndb.QP`: `read_spectrum` refuses that run.
- Slabs give `alpha` (2D polarizability, bohr), not ε. GUI document `gui/documents/bse.py`.
- **Single excitons** (`core/qe/exciton.py`, `core/workflow/exciton.py`, WP14) are not workflow steps:
  ypp runs on request in `excitons/<name>-<hash>/`, off the GUI thread, and is used again. It
  averages states within 0.01 eV (weights sum to their number), refuses negative hole coordinates,
  wants odd numbers of cells and exits 0 on errors. The function's period is the k-mesh's supercell:
  measure sizes over that, not over the cube. A hole on an atom sits on a p state's node.
- GUI document `gui/documents/exciton.py` (owns a 3D view: dispose it): tests read `band_plot`,
  `table`, `view` and `wave_text`; the fake ypp needs `PWGUI_FAKE_EXCITON`.

## Carrier mobility (`core/qe/epw.py`, M6 WP9)
- Property `mobility` = the phonon steps (ph.x with `fildvscf`) plus `enscf` (full coarse mesh) and
  `eproj` (SCDM fit) → `epw` (Wannier functions, coupling; `Step.needs` those two) →
  `mob_electrons`, `mob_holes`. Steps read each other through relative links
  (`RenderedStep.links`); a resumed step's directory is cleared first (`clear_step`).
- Every MPI process is its own pool (`Program.pool_per_rank`); success is `Total program execution`.
- **`enscf` keeps the symmetry** (no `nosym`/`noinv`, unlike Wannier90's nscf): EPW sizes arrays by
  its number of operations and otherwise dies with "double free or corruption".
- `fermi_energy` centres the energy window: it is the band edge on the fine mesh, from `_hr.dat`
  (`band_edges`), never the coarse mesh's.
- Coarse Wannier meshes break the crystal's symmetry (`symmetry_error`), and which way depends on
  pw.x's wavefunctions, even on its number of ranks: Si on 4×4×4 gives 754 to 1267 cm²/Vs. Never
  pin such numbers across rank counts; `load_mobility` notes it above k_B T / 4.
- Mobilities fail silently, so `load_mobility` checks: the fine mesh (`conductivity_mass` against
  48³ points; Si at 0.1 Å⁻¹ is 5 to 10 times too low), the Wannier functions' convergence, the
  bands' and the tensor's symmetry, and the raw Born charges' sum (`phonon.charge_sum`: a coarse
  SCF k-mesh). Keep these checks, and look at them before suspecting the coupling.
- Hall mobility (`mobility_hall`) and ionized impurities change only the carriers' steps. With a field
  the last tables of `epw.out` are the solution in it: the drift mobility and the Hall factor come
  from the summary, and EPW's "did not converge" there is judged by the error (`_field_converged`).
  Impurities need a fine mesh that resolves 1/λ (`screening_wavevector`), far finer than phonons do.
- **Slabs:** vacuum along z, `assume_isolated = '2D'`, densities per cm². `layer_root` moves the layer
  to z = 0: with one k-point along z, Wannier90 cannot localize functions at c/2.
- Spin–orbit: bands hold one electron and there are twice as many functions. Fully relativistic
  files list p1/2 and p3/2 apart (`wannier.chi_count`). Magnets stay refused.
- GUI document `gui/documents/mobility.py` (no 3D view): tests read `plot`, `table`, `notes`.

## Superconductivity (`core/qe/supercond.py`, M6 WP13)
- Property `superconductivity` = the phonon and coupling steps of `mobility` (metals only, never both)
  → `a2f` (α²F, matrix elements) → `tc` (linearized isotropic equation) → `gap`. Marker option
  `superconductivity: True` on the shared steps.
- **EPW with ultrasoft or PAW files needs `ecutrho = 4 × ecutwfc`** (`epw.grid_issues`, also for
  mobilities): with two grids it reads beyond an array, and the coupling is NaN or, worse, a plausible
  wrong number, depending on the number of processes. NaN fails the `epw` step (`nan_files`).
- α²F does not depend on μ*: the `a2f` step runs with `A2F_MUC` and PWGui applies the real one
  (`tc_estimates`, EPW's formulas), so a retry with another μ* keeps the coupling.
- A step may turn out **not needed** (`RenderedStep.unneeded`: no Tc to look for). It becomes
  `skipped` with `unneeded: True` in `job.json`, its dependants too, and the workflow is `done`.
- Never `lpade`: NaN, which spoils the next temperature. EPW stops, successfully, at the first
  temperature that does not converge.
- `load_supercond` checks the fine k-mesh (density of states against 48³ points), the bands' symmetry
  at the Fermi level, imaginary phonons, the Wannier window and gaps of zero. Keep these checks.
- GUI document `gui/documents/superconductivity.py` (no 3D view): tests read `spectrum_plot`,
  `gap_plot`, `table`, `estimate`.

## Implicit solvation (`core/qe/environ.py`, M6 WP6)
- Property `solvation` = SCF → `solvvac`, `solvent` (kind `environ`, program `pw-environ.x`: the file
  `pw.x` of a second QE, `Program.file`). Subtract these two only, never the plain SCF.
- **A pw.x without Environ ignores `--environ` and prints `JOB DONE`.** `Program.build_mark` finds the
  right build; success is `Environ routines`. Code that treats pw.x specially tests
  `program in PW_PROGRAMS`, not `== "pw.x"`.
- `environ.in` is written beside the input (`RenderedStep.files`). Never use `environ_type = 'water'`: it
  overrides the numbers in the input without a word.
- The Fermi level is relative to the vacuum or the bulk solvent (parabolic correction): the work
  function is −E_F, the mean of both sides if they differ. It needs a cubic cell for molecules and the
  slab away from the cell's boundary (`centred`).
- SCCS can oscillate without end for molecules: "auto" uses soft spheres there. No stress in the solvent.
- These runs are no candidates for phase diagrams. GUI document `gui/documents/solvation.py` (no 3D
  view): tests read `table`, `summary`, `notes`.

## Batches (`core/batch.py`, M7 WP1)
- `plan_batch` gives one item per structure with its own issues; errors leave that structure out only.
  One pseudopotential per element and the highest cutoffs any element needs, for all runs: never
  give items their own unless `own_cutoffs` is set.
- Settings made in the setup dialog belong to its structure: always pass them through
  `batch_options` (k-mesh → spacing, automatic cutoffs stay automatic, U and per-kind values also by
  element). A new structure-specific option needs a rule there.
- A batch is no job: a `batches` row and `batch_id` on independent runs. The GUI queues them in the
  `JobManager`; the CLI's `run_batch` keeps to `run.max_parallel` and can be called again.
- GUI dialog `gui/dialogs/batch.py`: tests patch `CalculationSetupDialog.exec` and `ask_files`.

## Comparing runs (`core/compare.py`, M7 WP2)
- Rows come from the stored results JSON only. A new analysis shows up in the table once its keys are in
  `_ANALYSIS` and its quantity in `QUANTITIES`.
- ΔE and formation energies only between runs without `method_differences` (it reads
  `thermo.phases.method_settings`, shared with the phase diagrams) and only for converged ones: leave
  the value out and add a note, never show a number across methods.
- GUI document `gui/documents/compare.py`: tests read `table`, `notes`, `status`, `plot.points()`.

## Custom flows (`core/workflow/flow.py`, M7 WP4)
- A `Flow` holds no structure; `plan_flow` makes a normal `Workflow`. Later calculations are `calc` steps with
  their whole settings in the options.
- **A workflow can have several SCFs with different settings.** Never use `workflow.root` or `kind in
  ("pw", "scf")` for "the SCF of this step": use `calculation_of(name)`, `source(name)`, `SELF_CONSISTENT`,
  and the closest ancestor. `test_properties_below_a_later_calculation` checks every property.
- A new `PostOptions` field needs its property in `_PROPERTY_FIELDS` (a test fails otherwise). A property
  whose steps are found by fixed names is not `REPEATABLE`.
- `workflow_options` refuses flows: they can be resumed, not retried with other settings.
- **Editor** (WP5): every change is a function of `core/workflow/flow_edit.py` pushed on the `FlowDocument`'s
  undo stack; `gui/widgets/flow_canvas.py` only draws and emits. It clears its scene on every change, so mouse
  events are handled by the view, never by items. Tests read `flow`, `canvas.rects()`, `settings_table`,
  `issues`, and patch `ask_save_flows`, `ask_overwrite_flow`. Run is `BatchDialog(flow=…)`.

## Molecular dynamics (`core/md.py`, M7 WP3)
- pw.x's defaults spoil MD without a word: `nraise = 1` (thermostat at every step), `cell_dynamics =
  'none'` (vc-md with a fixed cell), a start from rest. `build_pw` always writes them; `_dynamics_checks` tests.
- **vc-md:** ignores svr, berendsen and andersen; prints T as a running average (take it from `Ekin`);
  the XML's stress is multiplied by the volume (`_vcmd_stress`). `.mdtrj` holds the target temperature.
- pw.x prints Ekin after the *next* positions, but it belongs to the SCF's geometry: the parser closes an
  MD step at the energies, not at the card.
- Cold smearing (`mv`, the default) can make the conserved energy jump by tens of meV on a coarse mesh:
  use fixed occupations for insulators before suspecting the time step or the parser.
- `displacements` gives D only for diffusive motion; keep that and the notes.
- GUI document `gui/documents/trajectory.py` (owns a 3D view: dispose it): tests wait for `analysis`, read
  the plots, `table`, `notes`, and call `advance()`.

## Interfaces (`core/structure/interface.py`, M7 WP6)
- Inputs are slabs or layers (`is_slab`), never bulk crystals; numpy, scipy and spglib only, no pymatgen.
- `find_matches` keeps one of each set of equivalent cells (`_fold`: twists modulo the slabs' symmetry). Tests compare
  it with a plain search: keep that test when changing it.
- pymatgen's `StructureMatcher` cannot tell fcc from faulted stackings: compare distances instead.

## Fermi surfaces (`core/qe/fermi.py`, `core/workflow/fermi_data.py`, M9 WP4)
- Property `fermi_surface` = SCF → `fsnscf` (irreducible automatic mesh, `tetrahedra_opt`). IFermi is a library, not a step: the
  surface is made on load (`load_fermi`, tens of seconds, off the GUI thread) and stored beside the XML, keyed by its md5.
- IFermi unfolds the mesh with spglib's symmetry, not pw.x's: `compute` compares the number of points. Species of one element go in as
  moments (`_labels`), and turned cells are refused, as for BoltzTraP2.
- Its dimensionality words mean the opposite of what they seem to: "3D" is closed, "quasi-3D" is open along all directions.
- Band kinks at zone boundaries spoil velocities there; check against a smooth model band, never against free electrons.
- A coarse mesh breaks small sheets into pieces, and the electron count does not always show it.
- GUI document `gui/documents/fermi.py` (owns a 3D view: dispose it): tests read `table`, `notes`, `view.drawn`. VTK's font has no
  Γ and no superscripts.

## Packed boxes and xTB (`core/structure/packing.py`, `tightbinding.py`, M9 WP3)
- Both run a program through `structure/_program.py` (`run`: time limit, stop). They are builders, not workflow steps:
  a `Code` in the registry, no `Program`. Never call them on the GUI thread (`ProgramDialog` runs them).
- Packmol refuses fixed atoms outside the cell (`packmol_input` wraps them; the result keeps the original positions),
  fills rectangular cells only, keeps the distance to a few percent, and exits 173 without room.
- **Never use the `xtb` program for periodic cells:** its optimizer changes the cell (10 → 4900 Å, "converged") and it
  refuses GFN1/2 there without `--tblite`. tblite gives energy and forces, ASE moves the atoms.
- xTB energies are never stored or shown (decision G4). tblite uses only the Γ point: `xtb.gamma` warns.
- Tests use the `fake_builders` fixture; `PWGUI_FAKE_FAIL=packmol|tblite`.

## Installer (`packaging/`, M8 WP2)
- `build_installer.py` (conda's `constructor`) makes one offline `.sh`. Yambo has its own environment (Open MPI 4).
- `share/pwgui/bundle.toml` names the bundled programs; `Config.with_bundle` uses them where nothing is set and never
  saves them. Use `Config.load()` or `effective()`, never `with_env()` alone, to run programs.
- Always test an installer with `test_installer.sh` in a bare container without network: missing ssh, tools and
  libraries do not show on a developer's machine.

## Documentation (`gui/resources/help/`, `gui/help_viewer.py`, M8 WP4)
- The Markdown pages are the only copy of the documentation, and `index.md` gives their order. **Bold** marks a label of
  the GUI and nothing else: `tests/gui/test_help.py` checks that each exists, so renaming one means editing the page.
- New dialogs that users read the help beside call `leave_help_usable(self)`.

## Crash reports and settings formats (`core/report.py`, `core/settings_format.py`, M8 WP5)
- Nothing is ever sent. Text that leaves the log for a report goes through `Privacy.clean`; the log itself is raw.
- `CrashHandler` (installed only by `app.main`) shows one non-modal dialog from the event loop. Never open a
  dialog inside the hook. The same error is counted, not logged again.
- `run_in_background` without `on_error` sends unexpected exceptions to `sys.excepthook`: they fail a GUI test.
- Hard crashes: `SessionTrace` (faulthandler). `take_hard_crash` runs before the session's log opens.
- `config.toml` and QSettings carry `format`. To change a key, append a step to that file's `MIGRATIONS`; never
  edit a released one. Loading never writes; `save` copies a file of another format first and keeps
  `Config.unknown`. Use `GuiSettings.value`/`set_value`, never `q`. Raise `STATE_VERSION` when docks change
  incompatibly.

## Bader charges (`core/qe/bader.py`, M5 WP9)
- Property `bader`: PAW → pp.x `plot_num` 17 (all-electron valence, integrated) and 21
  (valence + core, the `-ref` partition), else `plot_num 0` (valence pseudo-density, approximate
  near the nuclei). The `bader` step copies those cubes and its success is `NUMBER OF ELECTRONS`
  in stdout; results come from `ACF.dat` (in bohr for cubes; `read_acf` converts to Å). `-vac` is
  always written: bader's own default is off. PAW cubes need ecutrho ≈ 16× ecutwfc: check the
  integrated electron count against the valence count (`BaderData.coarse`).

## Transport (`core/qe/transport.py`, M5 WP10)
- Property `transport` = SCF → `tnscf` (nscf on a dense **irreducible** mesh: BoltzTraP2 checks the
  k-set against its own symmetry, so never `nosym`, and it accepts automatic meshes only. pw.x finds
  symmetries only along its own axes: `pw_finds_symmetry` refuses cells turned otherwise, as primitive cells from a CIF; smearing so the XML has a Fermi level) →
  `btp2i` (`btp2 interpolate`, reads `../tnscf/out/<prefix>.save`) → `btp2t` (`btp2 integrate`
  with a temperature *list*). Results are per relaxation time (σ/τ, κe/τ); `N` is positive for
  holes. `btp2` is its own environment: `codes.boltztrap2.bin_dir`.

## Phase diagrams (`core/thermo/`, M5 WP6a)
- Ω_φ = [E_φ + correction − Σ N_i μ_i(T, p_i)] / norm (Reuter–Scheffler). Every species of a
  phase needs a reservoir (gas from NIST-JANAF Shomate fits in `data/gases.json`, solid = a
  finished element bulk run, free = Δμ axis). Gas μ is relative to the molecule at 0 K, H(T) − H(0),
  as a DFT energy is. A gas of several elements needs reservoirs for the others too
  (μ_O = μ(H₂O) − 2 μ_H). Vendor gas data with `tools/fetch_thermo.py`,
  never by hand; gases are never extrapolated beyond their tabulated range.
- `PhaseDiagramSpec.vibrations` (M6 WP4) adds F_vib(T) of solids and the zero-point energy of gas
  references, read from the workflow of the run itself (`phonon_parents`), never from another run.
- Specs (`PhaseDiagramSpec`, versioned JSON, `diagrams` table) name runs by id; energies are
  read from the runs on load (`build_system`), never stored. `compat.check` errors (different
  functional, cutoffs, pseudopotential md5s or Hubbard U of a shared element, lateral cell, unconverged, asymmetric slab) block
  the diagram (decision E4). Variables: `T`, `p.<species>` (log10 bar), `dmu.<species>` (eV).
- `references.py` builds the molecule/bulk runs a reservoir lacks with the phases' method (GUI
  "Run Missing References…"). Tests can use the EAM `pw.x` surrogate (`eam_qe` fixture,
  `tests/fakes/eam`): deterministic Fe/O SCF energies.
- GUI document `gui/documents/phase_diagram.py` is a view of this; tests read `plot.curves()`,
  `map.regions()` and `crossings()`.

## Remote execution (`core/remote/`, M4)
- **The local job directory is a mirror of the remote one.** `remote.json` (profile, host,
  remote dir, Slurm job ID/cluster, complete flag) is written by the desktop and never synced.
  `core.run.local.attach()` returns a `RemoteJob`/`RemoteWorkflowJob` when `remote.json` exists;
  readers (monitor, `check_workflow`, `collect`, project) use the same files as local jobs.
- **Background commands never prompt.** `Connection.run/get/put` and Slurm queries use
  `BatchMode=yes` over the shared ControlMaster; only an explicit user action (`connect()`, CLI
  actions, Run/Test in the GUI) may open the interactive login. A dead master shows the job as
  disconnected until a poll succeeds; it never starts a login dialog. Disconnected
  `RemoteJob.poll()` keeps the mirror's last active state and records `disconnected=True`.
  `Connection` reads the process environment at call time when constructed without `env`.
- **`SSH_ASKPASS` is one executable path** (`askpass_command()` writes a wrapper script); ssh
  cannot run a command line.
- **`RemoteJob.refresh()`** is one poll plus sync/fetch; loops use it at `poll_interval_s`.
  `fetch_final()` fetches twice if Slurm says COMPLETED before the final `job.json` shows up.
  An unanswered `squeue` never means that a job failed.
- **`RemoteJob.status()` uses the cached poll** (`apply_poll`) so the GUI thread never runs
  ssh. `poll()` always queries Slurm; background jobs call it. `JobManager` groups active remote
  jobs by `(profile, cluster)` and makes one `squeue`/`sacct` query per group per profile
  `poll_interval_s`, then syncs running mirrors and fetches terminal ones once. Local and remote
  background tasks have separate done callbacks; `stop()` cancels remote jobs in the background.
- **Slurm's terminal state wins over a stale `job.json`.** `map_slurm_state`: PENDING/
  CONFIGURING → submitted (`queued: <reason>`), RUNNING/COMPLETING → running, CANCELLED; TIMEOUT/
  DEADLINE → timeout, other Slurm-terminal states without a final `job.json` → failed. A final
  mirrored `job.json` always wins. When a fetch pulls a stale non-final `job.json`, keep the
  Slurm terminal status instead of mapping an empty query (`wait()` and `ensure_remote_fetched`).
- **`sync()`** checksums `job.json` and pulls small (`<= 10M`) `*.out`, `*.err`, `CRASH` from the
  root and `steps/` with `--append-verify` (never wavefunctions); it marks the mirror incomplete
  again if the still-active job had been complete. **`fetch()`** pulls everything except
  wavefunctions/mixing (`EXCLUDE_PATTERNS`: `*.wfc*`, `wfc*.dat`, `wfc*.hdf5`, `*.mix*`,
  `mix_rho*`, ph.x's `_ph*`) and marks the mirror complete (decision D8). `ensure_remote_fetched` fetches once
  when the job is final; `check_job` tolerates a failed transfer and retries on the next poll.
- **Cancel** uses `scancel` while pending; while running it writes the remote `cancel` file
  (the supervisor stops the step group and records `cancelled`), waits
  `CANCEL_SCANCEL_DELAY_S` (60 s) and only then `scancel`s if Slurm still runs it. Remote
  directories are never removed automatically; `delete_remote` requires `confirmed=True`, refuses
  non-absolute, unnormalized or shallow (< 2 levels) paths, and removes only a directory that
  holds `job.json` or `job.sh`.
- Remote tests use the offline fakes in `tests/fakes/remote/` through the shared
  `fake_remote` fixture (`tests/conftest.py`); fake `sbatch` runs `job.sh` locally unless
  `FAKE_REMOTE_SBATCH_NO_RUN=1`, fake `rsync` implements the include/exclude/max-size/
  append-verify filters. For end-to-end tests install a runtime Python wrapper that execs
  `sys.executable` instead of the real `install_runtime`. Tests never cancel remote mirrors in
  the `isolated_config` teardown.

## Conventions
- **Only free and open-source codes** may be integrated, run or bundled (PLAN decision 62), not even as an option
  the user installs. Check the licence in the code's own repository first.
- Python ≥ 3.11, `src/` layout, full type hints, frozen dataclasses for value objects.
- Every source file starts with `# SPDX-License-Identifier: GPL-3.0-or-later`.
- **Internal units are Å and eV** (forces eV/Å, stress GPa), as in ASE. Convert only at QE boundaries, with the
  constants in `pwgui/units.py`. Those constants are QE's own values, not CODATA from ASE.
- Validation problems are `Issue(level, code, message, where)`. Tests assert on the stable `code`, never on the
  message wording. Writers refuse to emit input when there are error-level issues, unless `force=True`.
- Dependencies: keep the core light (numpy, scipy, ase, spglib, platformdirs). Heavy or optional packages (pymatgen,
  PySide6, pyvista, phonopy) go in extras and are imported lazily.
- Error messages for users name the file, variable or kind involved and suggest a fix.

## Quantum ESPRESSO gotchas (learned the hard way, don't relearn them)
- Write cells with **`ibrav=0`** plus `CELL_PARAMETERS angstrom`, positions in `crystal` with ≥ 10 decimals.
  pw.x detects symmetry itself; too few digits break symmetry detection.
- **Parse pw.out by its message texts** (the `WRITE` formats in QE's sources), not by layout. Every converged SCF
  starts with `!` (`!!` for hybrids). pw.x echoes geometry in the header with only 6 decimals, so
  `ATOMIC_POSITIONS`/`CELL_PARAMETERS` cards (9–10 decimals) win. QE 7.5 says `too few bands`; "too many
  bands are occupied" no longer exists.
- **`data-file-schema.xml` is in Hartree atomic units** (Ha, Ha/bohr, Ha/bohr³), while `pw.out` prints Ry. Don't mix them.
- **QE's stress sign is the opposite of ASE's** (QE: positive = compressive, P = trace/3). `PwResults.stress_gpa`
  uses ASE's convention; `pressure_gpa` is QE's P.
- **Runs are detached** (`core/run/`): `submit()` starts a supervisor process, which is the only writer of
  `job.json` once it runs. Read the job only through `LocalJob` and `attach()`. Identify processes by PID
  plus start time (`jobfile.process_alive`), never by PID alone. Don't put the environment in `job.json`.
  Cancel by writing the `cancel` file or signalling the supervisor, which stops pw.x's group.
  **Workflows** (`core/workflow/`, `core/run/workflow.py`) use the same supervisor: their
  `job.json` has `"kind": "workflow"`, and each step's input is rendered just before it runs, in
  `steps/<name>/`. Never pre-write step inputs: steps below a relaxation use its final structure.
  **Variant steps** (M5, `core/workflow/variants.py`) rerun their parent from scratch with
  changes (strain, volume, cutoffs, k-spacing, ions relaxed at fixed cell). They keep the
  parent's k-mesh unless `kspacing` is set and always compute stress and forces. A variant of a
  relaxation waits for its final structure (`render.moves_atoms`). A workflow's `Study` names the
  fit that reads its variants (workflow format 2; format 1 still loads). Studies are planned
  from `CalcOptions.study` (`core/workflow/studies.py`); their analysis is recomputed from the
  runs' XML on load (`load_study`), never stored. A variant deforms its parent's final
  structure only if the parent moves atoms; otherwise its exact input (XML copies are in bohr).
  **Elastic constants** use Voigt order xx, yy, zz, yz, xz, xy with engineering shears and
  ASE's stress sign (σ = σ₀ + C e). Strains are defined in spglib's standardized conventional
  frame and applied to the structure's own cell as Rᵀ ε R (`symmetry.standard_frame`); never
  build the conventional cell for them. The allowed form of C comes from the point group
  (`elastic.symmetric_basis`), not from per-class tables.
  In a project, a workflow is a `workflows` row plus one calculation per step (`workflow_id`,
  `step`); steps are recorded through `check_workflow` → `record_workflow` and deleted only with
  their workflow. Workflow decks render every step at export, so a relaxation root is refused.
- Stop a run by signalling its **process group** (the runner starts pw.x in a new session). Killing only
  `mpirun` can leave ranks running.
- **k-spacing is in Å⁻¹ and includes 2π**, as VASP `KSPACING` does: `n = max(1, ceil(2π|b|/spacing))`.
  Non-periodic directions get k = 1. ASE's `ase.io.espresso` k-spacing uses *no* 2π and rounds differently
  (CASTEP style), so never use it as a reference.
- **Band paths** (`core/qe/kpath.py`) come from ASE's `bandpath` on the user's cell, never on a
  standardized one. In `K_POINTS crystal_b`, a vertex's weight is its number of points up to the
  next vertex, so weight 1 at a segment's end makes a break. pw.x prints k-points in Cartesian
  2π/alat units (alat = |a1| with `ibrav = 0`). `KPath.kpoints()` repeats pw.x's expansion, so
  plots never read the points back from QE.
- **Species labels (kinds)** are at most 3 characters (`Fe1`, `C_h`). AFM and different U values need distinct
  kinds. Per-kind arrays (`starting_magnetization`, `Hubbard_*`) are set by kind label in our API and mapped to
  1-based indices by the writer.
- **ASE's `espresso-in` reader drops species labels** (`Fe1`/`Fe2` → `Fe`) and maps `starting_magnetization`
  by element. `read_structure` re-reads the labels from `ATOMIC_POSITIONS` and doesn't import the magnetization.
- Use `ibrav`, `nat`, `ntyp` and `pseudo_dir` as **managed keys** computed by the writer. Users must not set them.
- **Inputs with `ibrav ≠ 0`** are read through `core/qe/latgen.py` (a port of QE's `latgen`, pinned against
  pw.x) and rewritten to `ibrav = 0`. `K_POINTS tpiba` is in units of 2π/alat, and alat becomes |a1| in the
  rewrite, so such lists are converted to `crystal`.
- **Hybrids (PBE0, HSE, …) use the parent functional's pseudopotentials** (`pw_rules.hybrid_parent`).
  Hybrid-consistent pseudopotentials are research-only, and ld1.x can't make them. pw.x runs hybrids best
  with NC files: `ecutfock` isn't implemented for US/PAW files or for stress.
- **MD needs `nosym`.** Otherwise pw.x aborts in `checkallsym` once thermostat velocities break the
  symmetry.
- **Tetrahedron occupations need an automatic mesh.** With a k-list or path, pw.x stops with
  "tetrahedra need automatic k-point grid", so `bands` children of a tetrahedron SCF use smearing.
- **`bands` and `nscf` runs overwrite the wavefunctions in `outdir/prefix.save`.** Each branch
  starts from its own copy of the SCF's outdir (M2 decision D3).
- **Post-processing inputs** (`core/qe/post.py` `NamelistInput`) take `prefix`, `outdir` and the
  output file names from their parent calculation; users never set them. Units follow each `.def`
  file: dos.x and projwfc.x take `degauss` in Ry but energies in eV.
- **dos.x's tetrahedron DOS costs time per energy point** (about 0.05 s each on a 22³ mesh), so
  DOS steps use a 0.05 eV step (`DEFAULT_DOS_STEP_EV`), not dos.x's 0.01 eV. dos.x divides its
  tetrahedra over MPI ranks (identical output, pools too): it runs on the job's ranks.
- **projwfc.x projects on the pseudopotentials' atomic wavefunctions (`PP_CHI`)**, counted by
  `PseudoInfo.n_wfc`. With none at all it stops: "Cannot project on zero atomic wavefunctions!".
- **pp.x cubes are in bohr and Rydberg units** (density e/bohr³, potential Ry); `read_cube` converts
  them to Å, e/Å³ and eV. projwfc.x's PDOS grid can have one point more than dos.x's for the same
  window. A workflow step's analysis (`core/workflow/analysis.py`) runs in `check_workflow`, and
  its failures are notes (`analysis_error`), never exceptions.
- **Dipole correction** (`core/qe/dipole.py`): `tefield` and `dipfield` (in `&CONTROL`) plus
  `edir`, `emaxpos`, `eopreg` and **`eamp = 0`** (`&SYSTEM`); `eamp` defaults to 0.001 Ha a.u.,
  an external field on top. The sawtooth drops over [emaxpos, emaxpos + eopreg] of cell vector
  `edir` (modulo 1), which must lie in the vacuum. `CalcOptions.dipole_correction` "auto" turns
  it on for slabs with a work function or two different surfaces (symmetry decides); bands and
  nscf children inherit it. pp.x's plot_num 11 includes the sawtooth, and the SCF's XML records
  it (`input/electric_field`), so the work-function analysis splits the vacuum at the drop and
  reports each side, averaged next to the drop (the potential still rises near a surface).
  Fixtures for it need real cutoffs: at 25 Ry, O on Pt(111) gives the dipole's sign wrong.
- Use the **HUBBARD card** syntax (QE ≥ 7.1), not the legacy `lda_plus_u`/`Hubbard_U` namelist variables.
- **hp.x** (`core/qe/hp.py`) stops unless the **Hubbard atoms come first** in `ATOMIC_POSITIONS`,
  and U = 0 is no Hubbard manifold: seed it (0.0001 eV). `hp_root` does both and converges the
  SCF to 1e-10 Ry. hp.x writes U only to `<prefix>.Hubbard_parameters.dat` in its working
  directory (hp.out has none; the manifold column exists since QE 7.3) and its scratch to
  `outdir/HP/`. A 1-atom bcc Fe U on a 2×2×2 q-mesh takes minutes; 4-atom AFM FeO takes hours.
- pw.x writes a **`CRASH` file** in its working directory on error. When it reads from stdin, it also copies stdin
  to **`input_tmp.in`**. Run probes (e.g. version detection) in a temporary directory, never in the repository.
- The **MPI launcher must be configured explicitly** (`qe.mpirun`) and not taken from `PATH`. On the dev machine,
  `pw.x` is linked against the system OpenMPI (`/usr/lib64/openmpi`), while `PATH` has conda's `mpirun`.
- **Progress of a running step** (`core/qe/progress.py`, M6 WP10): a new program that runs long gets a
  `StepParser` in `step_parser()`, tested on a real output, and `Program.live_logs` if it reports
  to files. A fraction is of the step, or of `stage`; never invent one for runs that end when they
  converge. pw.x names its k-points only with `verbosity = 'high'` (`_non_scf` sets it).
- **Codes** (`core/codes/registry.py`): every program a step runs has a `Program` convention
  (MPI or serial, pools, input flag, success marker and its log, failure files); add one,
  checked against a real install, before a step runs it. QE programs: `JOB DONE` on stdout and
  no `CRASH`. Wannier90 logs to `<seedname>.wout` and, built without MPI, exits 0 on errors:
  success is "All done" in that log. Other codes' directories are `codes.<name>.bin_dir`
  (authoritative when set; else QE's directory, then PATH). A missing program never disables
  a property: decks run elsewhere; Run says what to install.
- **Put the launcher's directory first on `PATH`** when running it (`run_environment()`). Fedora's Open MPI 5
  (external PRRTE) runs the first `prterun` on `PATH`, so a GUI started without the MPI module fails with "unable
  to find an underlying prterun", and a shell with conda on `PATH` silently uses conda's `prterun`. Exported
  `run.sh` scripts need the same.
- Pass the input with `pw.x -in pw.in`, not `< pw.in`, because some launchers don't forward stdin. Set
  `OMP_NUM_THREADS=1` unless the user configures threads.
- When reading UPF files, read **only the `PP_HEADER`** (streamed, regex on attributes). Many files have PP_INFO
  that isn't valid XML. Suggested cutoffs are often 0, which means unknown. Support UPF v1 too.
- **Builders** (`core/structure/build.py`, `surface.py`): each returns a new `Structure` whose
  provenance carries `params` (`with_params`), so it can be rebuilt. Slab `layers` are atomic
  planes (not pymatgen's units); slabs use a standard frame (a along x, b in xy, c normal along
  z, centred) and Miller indices of the conventional standard cell. pymatgen is the optional
  `builders` extra: import it lazily, only in `surface.py`/`sites.py`, and never use its
  `lll_reduce` (it tilts a and b out of the surface). Adsorption sites are PWGui's own
  (`sites.py`): pymatgen's site finder mislabels four-fold hollows. Count periodic images
  when classifying sites: in a 1×1 cell a bridge's two atoms are one atom.
- **OPTIMADE** (`core/structure/optimade.py`, our own `urllib` client): queries go out only on
  request, to the databases the user chose. Request only `RESPONSE_FIELDS` (Alexandria answers
  400 to any field it doesn't know) and expect optional filters (`space_group_it_number`,
  `structure_features`) to be refused: every failure is that provider's `OptimadeError`, never
  the others'. `links.next` is a string or `{href}`; follow it only on the provider's host and
  never downgrade to http (Materials Project's is `http://`). COD names species per site, so
  sites become elements. Disordered or non-3D entries are refused, never ordered by guessing.
  Tests replay `tests/data/optimade/` (real answers); the autouse fixture blocks `_download`.
- **Pseudopotential families** (`core/qe/families.py`): match files by **md5, never by name**. PseudoDojo
  renames files (`Fe-sp.psp8` → `Fe.upf` in its UPF archive), and users rename them too. SSSP's PBEsol
  files keep the PBE file names. SSSP metadata is vendored (CC BY 4.0, `tools/fetch_families.py`);
  PseudoDojo metadata is fetched into the cache with a pinned sha256. Tests use synthetic families and
  never download: the autouse fixture makes `families._download` and `family_files._download_to`
  fail. Family files are downloaded only on request, from the publishers, against pinned sha256
  values, into one directory per family (`$PWGUI_PSEUDO_HOME`); existing files are never overwritten.
- **ONCVPSP files (SG15, PseudoDojo) put a radius in bohr into `rho_cutoff`** and have no `wfc_cutoff`. Trust
  suggested cutoffs only when `wfc_cutoff > 0`. Rounding cutoffs up separately can break `ecutrho ≥ 4·ecutwfc`;
  re-apply the floor after rounding.

## Testing
- GUI tests (`tests/gui/`, marker `gui`) use pytest-qt, run offscreen, and isolate QSettings into `tmp_path`
  (see `tests/gui/conftest.py`). They must never touch the user's real settings.
- Tests never touch the user's config, cache, run or pseudopotential directories: `tests/conftest.py`
  points `PWGUI_CONFIG`, `PWGUI_CACHE_DIR`, `PWGUI_RUNS_DIR` and `PWGUI_PSEUDO_HOME` at temporary paths.
- Runner, CLI and GUI tests use the `fake_qe` fixture (fake `pw.x`/`mpirun` scripts; `PWGUI_FAKE` selects
  crash, sleep, no JOB DONE or `replay:<pw.out>`; `PWGUI_FAKE_SLEEP`, `PWGUI_FAKE_DELAY` and
  `PWGUI_FAKE_PAUSE_AT` tune them, `PWGUI_FAKE_UNTIL=<file>` ends a `sleep` run when the test makes that file, and `PWGUI_FAKE_XML` picks the XML a replay writes) instead of QE.
  Fake `dos.x`, `projwfc.x`, `pp.x` and `hp.x` serve workflows; fake `wannier90.x`/`postw90.x`
  (version, `<seed>.wout`, errors that exit 0), `bader` and `btp2` serve the code registry. `PWGUI_FAKE_FAIL`/`PWGUI_FAKE_HOLD` crash or
  hold one step, named by pw.x `calculation` or by program. `PWGUI_FAKE_STEPS=<dir>` replays a real
  workflow: each program prints `<dir>/<step>/<program>.out` and copies that step's files (the
  `post_run` fixtures' layout).
  Real pw.x tests are `@pytest.mark.qe` under `tests/integration/`.
- Every test has a timeout (pytest-timeout): 120 s, and `QE_TIMEOUT_S` for `qe` tests
  (`tests/conftest.py`). A hang fails that test with its stack instead of stalling the suite.
  A test waiting for a workflow step's process must also check `process_alive`: `current`
  names the step before its process starts.
- Runs outlive the test that started them. Cancel or wait for every job you submit; `isolated_config`
  cancels leftovers in `tmp_path` and the runs directory as a safety net. GUI tests must patch any
  `QMessageBox` they open (an unpatched `exec()` fails the test; offscreen it would hang).
- Tests count the files of `tests/data/pseudos/`: a new synthetic UPF goes into `pseudos-metal/`
  (or `pseudos-nc/`: H, He and fully relativistic Si, norm-conserving).
- Unit tests use only `tests/data/` fixtures: synthetic UPF headers, small CIFs, golden inputs, a sample XML.
  **Never commit third-party UPF files.** Never reference paths on the developer's machine (`~/espresso/...`) in tests.
- Integration tests are marked `@pytest.mark.qe` and are skipped automatically when `pw.x` or the required pseudos
  aren't available. Keep them seconds-fast: Si 2-atom SCF takes about 4 s on 2 ranks.
- The sample XMLs in `tests/data/qe/xml/` are real pw.x outputs made with a relative `pseudo_dir` (no local paths).
  When regenerating them, keep it that way and update the pinned pw.out numbers in `test_results.py`.
- The pw.out fixtures in `tests/data/qe/out/` are real pw.x 7.5 runs made by `tools/make_pw_out_fixtures.py`
  (relative `pseudo_dir`; it refuses to write outputs that contain your home path or host name). After
  regenerating them, update the values pinned in `test_pw_out.py`.
- The post-processing fixtures `tests/data/qe/post/*.tar.gz` are real workflow decks run with QE 7.5 by
  `tools/make_post_fixtures.py` (same privacy check, reproducible tarballs). Tests unpack them with the
  `post_run` fixture. After regenerating them, update the values pinned in `test_post_out.py`,
  `test_electronic.py` and `tests/unit/workflow/test_analysis.py`.
  `pt-o-slab` also pins `tests/gui/test_acceptance_m3.py` and the real-QE
  `tests/integration/test_m3_acceptance_qe.py` (same settings; Pt and O pslibrary files from
  `tools/fetch_test_pseudos.py`).
- Run diagnoses (`core/qe/pw_out.py` `diagnose`) are `Diagnosis(code, message, suggestion)`. Tests assert on
  the code. Each code has a test from a real output or from pw.x's exact message text (taken from the QE
  sources, not invented).
- Round-trip check: generated `pw.in` → `ase.io.read(format="espresso-in")` must reproduce the structure.
- Golden pw.x inputs live in `tests/data/golden/`. After an intended writer change, regenerate them with
  `PWGUI_UPDATE_GOLDEN=1 pytest tests/unit/qe/test_pw_input.py` and review the diff.
- Every new validation rule gets a positive and a negative test.
- Bug fixes start with a failing test.

## Workflow
- Keep `PLAN.md` (decisions, roadmap) and `docs/implementation/M*.md` in sync with reality. Record decisions with a
  date in `PLAN.md` §8.
- Keep changes small and reviewable, one work package or sub-feature at a time. Run ruff, mypy and the unit tests
  before declaring something done.
- Commit only when asked. Use Conventional Commit style messages (`feat(qe): …`, `fix(pseudos): …`, `test: …`).
