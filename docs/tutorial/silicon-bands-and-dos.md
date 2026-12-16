# Band structure and DOS of silicon

This tutorial computes silicon's band structure, density of states (DOS) and projected DOS
(PDOS) from one SCF calculation. You tick three boxes, press Run, and read the gap from the
plots. You don't edit any text. PWGui runs the steps as one workflow: about 70 seconds on two
cores at the default (Normal) precision.

You need:
- PWGui installed with the GUI extra (see the [README](../../README.md#install-development));
- `pw.x`, `dos.x` and `projwfc.x` from Quantum ESPRESSO ≥ 7.1 (they are built together);
- a Si pseudopotential with atomic wavefunctions, which projwfc.x projects on. The SSSP and
  pslibrary files have them. If you have no pseudopotential, see the setup in
  [From a CIF to a relaxed structure](cif-to-relaxed-structure.md).

## 1. Open silicon in a project

Use **File → Open Example → Si (diamond)**: the primitive cell of diamond silicon, a = 5.431 Å for
the conventional cube. Then **File → New Project…** creates a `.pwgui` directory, and the
structure joins it.

## 2. Tick the properties

**Calculation → New pw.x Calculation…** opens the setup dialog. Keep the calculation an SCF at
Normal precision, and open the **Properties** page:
- **Band structure along the high-symmetry path.** The path is the standard one for the
  lattice (ASE's `bandpath`, on your cell as it is): here Γ–X–W–K–Γ–L–U–W–L–K | U–X, 158
  points. The `|` is a jump in the path, which the plot leaves open.
- **Density of states (dos.x)** and **Projected DOS (projwfc.x)**. They share a non-SCF run
  on a denser mesh, by default twice the SCF's (here 22×22×22) with the optimized tetrahedron
  method, so they need no smearing width.

![The Properties page with the band structure, DOS and PDOS ticked](images/bands-01-properties.png)

The preview now has one tab per step: `scf`, then `bands`, `nscf`, `dos` and `pdos`, which read
the SCF's charge density. The issues list checks every step.

![The preview of the bands step](images/bands-02-preview.png)

## 3. Run it and watch

Press **Run**. The steps run one after the other in the workflow's directory inside the
project, independent of the GUI: you can close PWGui and reopen the project, and the workflow
is picked up again. The project tree shows the workflow under its structure, with its steps.

Select the job in the **Jobs** panel and press **Monitor**. The table lists every step with its
state and time, and the output pane follows the step that is running.

![The workflow monitor during the nscf step](images/bands-03-monitor-running.png)

When a step finishes, its result appears in the table: the SCF energy, the gap from the band
structure, the DOS at the Fermi energy, and projwfc.x's spilling parameter (0.0091: the atomic
wavefunctions describe the occupied states well).

![The finished workflow](images/bands-04-monitor-done.png)

## 4. Read the gap

Double-click the `bands` step in the monitor (or in the project tree), or use **Analysis →
Band Structure**. The **Bands & DOS** document shows the band structure with the DOS beside it,
on a shared energy axis.

![Bands and DOS of silicon](images/bands-05-plots.png)

- Silicon has a gap, so energies are relative to the valence band maximum (VBM). **Zero**
  switches to the Fermi energy.
- The VBM is at Γ and the conduction band minimum (CBM) on Γ–X, at 83 % of the way to X (the path point nearest the minimum): an
  **indirect gap of 0.573 eV**. The smallest direct gap along the path is 2.563 eV, at Γ. PBE
  underestimates silicon's measured gap of 1.17 eV, as all semilocal functionals do.
- The DOS is zero across the gap. Both runs use the SCF's potential, so the bands and the DOS
  line up without shifting either.

**DOS** groups the projections by element, site or orbital. Untick **DOS beside the bands** to
give the DOS its own energy axis. Here, by orbital, the valence band runs from s-like at its
bottom to p-like at its top:

![The DOS by orbital](images/bands-06-dos-orbitals.png)

The curve list on the right is the DOS legend: untick a curve to hide it. **Window** sets the
energy range of both plots.

## 5. Next steps

- The **Data** tab lists every plotted value. **Export Bands CSV…** and **Export DOS CSV…**
  save them for other plotting tools.
- For a magnetic material, give the atoms moments in the atom table (**Magnetism**): spin up and
  down then appear as two sets of bands (spin down dashed) and a mirrored DOS.
- The same Properties page computes charge and spin densities, the electron localization
  function, and a slab's work function. **Analysis → Volumetric Data** shows them.
- **Export Deck…** in the setup dialog writes the whole workflow as a deck: every step's
  input, the pseudopotentials and a `run.sh` that runs the steps in order on another machine.

The same workflow from the command line (the project is created if needed):

```bash
python -c "from ase.build import bulk; import ase.io; ase.io.write('Si.cif', bulk('Si', 'diamond', a=5.431))"
pwgui run Si.cif --properties bands,dos,pdos --project Silicon.pwgui
pwgui project show Silicon.pwgui
```
