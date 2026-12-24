# From a CIF to a relaxed structure

This tutorial relaxes silicon whose cell is 2 % too large. You import a CIF, start a variable-cell
relaxation (`vc-relax`), watch it run, and read the relaxed lattice constant, all without writing
an input file. It takes about a minute on one core.

You need:
- PWGui ([Installation](installation.md));
- `pw.x` from Quantum ESPRESSO ≥ 7.1;
- a Si pseudopotential. If you have none, open **Tools → Pseudopotential Library…**, tab
  **Families**, choose **SSSP Efficiency 1.3.0 (PBE)**, and press **Download Files…**: PWGui fetches the
  family from its publisher and adds it to the library.

Check **Edit → Preferences…** once: the Quantum ESPRESSO page should show your `pw.x` (and the MPI
launcher, if you want parallel runs), and the Pseudopotentials page your pseudopotential
directories. The status bar shows the `pw.x` version when everything is found.

## 1. Import the structure

Any CIF of silicon works. To follow along with the same numbers, copy these lines into a text file and
save it as `Si-strained.cif`: silicon with a cube edge of 5.5396 Å, which is 2 % too long.

```text
data_Si-strained
_cell_length_a 3.9171
_cell_length_b 3.9171
_cell_length_c 3.9171
_cell_angle_alpha 60
_cell_angle_beta 60
_cell_angle_gamma 60
_space_group_name_H-M_alt "P 1"
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Si1 Si 0.00 0.00 0.00
Si2 Si 0.25 0.25 0.25
```

Then use **File → Import Structure…** (or drop the file on the window). The structure opens in a tab,
with the 3D view above the atom table. The Properties panel shows the cell: the primitive cell of
diamond silicon, with a = 3.9171 Å, which is 5.5396 Å for the conventional cube.

Next, **File → New Project…** creates a `.pwgui` directory. The open structure joins the project and
appears in the project tree.

![The imported structure in a new project](images/01-imported.png)

## 2. Set up the relaxation

**Calculation → New pw.x Calculation…** (Ctrl+Shift+N) opens the setup dialog for the active structure.
- On the **Calculation** page, choose **Geometry + cell optimization (vc-relax)**.
- On the **Precision** page, keep **Normal**. A precision level sets the cutoffs (from the
  pseudopotentials' suggestions, or a family's tested values), the k-point spacing and the
  convergence thresholds together. You can still change each of them.

The preview on the right is the `pw.in` that will run, and the issues list underneath checks it as
you go. Settings that only repeat pw.x's defaults are not written.

![The Normal precision level](images/03-setup-precision.png)

## 3. Run it and watch

Press **Run** (F5). The run starts in the calculation's own directory inside the project and is
independent of the GUI: you can close PWGui and reopen the project later, and the run is picked up
again.

Select the job in the **Jobs** panel and press **Monitor**. The monitor plots the SCF convergence,
the energy, the largest force and the pressure for each ionic step, each against its threshold. Next
to the plots is the current geometry. The same data is in the Ionic Steps and SCF tables.

Here the pressure starts at about −3 GPa (the cell is too large, so it is under tension) and reaches
0 GPa within a few steps. Silicon's forces stay zero by symmetry.

![The monitor after the run](images/04-monitor.png)

## 4. Read the results

When the run is done, the project tree shows the calculation with a ✓ and its energy, and the relaxed
structure under it as `Si-strained (final)`. Press **Results** in the monitor, or double-click the
calculation, to open its results.
- **Summary** lists the energy, Fermi energy, forces, pressure and stress, read from pw.x's XML.
- **Trajectory** shows the energy, force and pressure for each ionic step. The **Step** slider under
  the 3D view moves through the geometries, and the camera stays where you put it.
- **Geometry Change** compares the input with the relaxed structure.

![The results summary, with the relaxed structure selected in the project tree](images/05-results.png)

![The trajectory of the relaxation](images/06-results-trajectory.png)

The primitive cell shrank from 3.9171 Å to 3.8672 Å, and the volume by 3.8 %:

![Geometry before and after](images/07-results-geometry.png)

The conventional lattice constant is 3.8672 Å × √2 = 5.469 Å. PBE usually overestimates
silicon's experimental 5.431 Å by about 0.04 Å, as it does here.

## 5. Next steps

From the results document:
- **Open Final** opens the relaxed structure in a tab;
- **New Calculation…** sets up another calculation of it with the same settings (for example an SCF
  at High precision);
- **Continue** runs the relaxation again from its last geometry;
- **Export Deck…** writes a portable input deck (`pw.in`, the pseudopotentials, `run.sh`) for
  another machine.

Right-click items in the project tree to rename or delete them, or to open a calculation's work
directory.

The same calculation from the command line (the project is created if needed):

```bash
pwgui run Si-strained.cif --calc vc-relax --precision normal --project Silicon.pwgui
pwgui project show Silicon.pwgui
```
