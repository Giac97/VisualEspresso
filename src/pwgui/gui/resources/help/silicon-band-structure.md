# Silicon band structure

In this tutorial you compute the band structure of silicon and read its band gap. You only use the
mouse. It takes about 15 minutes; the calculation itself takes one or two minutes on two processor
cores.

You need PWGui and Quantum ESPRESSO on this computer ([Installation](installation.md)), and an internet
connection for one download.

Keep this window open beside PWGui while you work.

## 1. Check that PWGui finds Quantum ESPRESSO

Look at the bottom right of the main window. If you see a version, such as "QE 7.5", all is well.

If you see "Warning: pw.x not found", PWGui does not know where Quantum ESPRESSO is. Open
**Edit → Preferences…**, go to **Quantum ESPRESSO**, and choose the directory that contains the program
`pw.x` with **Browse…**. Press **Check**, then **OK**. More about this:
[Codes and settings](codes-and-settings.md).

## 2. Open silicon

Choose **File → Open Example → Si (diamond)**. A tab opens with the crystal in 3D. Turn it with the left
mouse button and zoom with the wheel.

The cell has only two atoms. This is the *primitive cell*, the smallest one that repeats to give the
whole crystal. The **Properties** panel on the right shows its size and its space group, Fd-3m.

For your own work you would use **File → Import Structure…**, or build a crystal
([Get, build and edit structures](structures.md)).

## 3. Create a project

Choose **File → New Project…**, type a name such as "Silicon" and save. A project keeps your structures,
runs and results together on disk. The silicon that you opened is now in the **Project** panel on the
left.

## 4. Open the setup

Choose **Calculation → Workflows → Band Structure…**. The setup window opens. On the left it has a list
of sections. On the right you see the input that PWGui writes for you, and under it a list of
**Issues**.

You are in the section **Properties**, where **Band structure along the high-symmetry path** is ticked
already. The line **Points** shows the path: Γ–X–W–K–Γ–L–U–W–L–K | U–X. These letters are special points
of the reciprocal space of this crystal. You do not need to change anything.

![The Properties section with the band structure ticked](images/si-properties.png)

## 5. Get a pseudopotential

Quantum ESPRESSO replaces the inner electrons of each atom by a *pseudopotential*, a file for each
element. PWGui does not contain these files, but it can download them.

Open the section **Pseudopotentials**. If the table shows a file for Si, go to step 6.

If it says **— none found —**:
1. Press **Get Pseudopotentials…**. The library opens on **Families**, with **SSSP Efficiency 1.3.0 (PBE)**
   selected. This is a tested set for most elements, and a good default.
2. Press **Download Files…** and confirm. The download is about 60 MB.
3. Wait until the table shows the files in the library, then close the library window.

The setup window now shows the file for Si. You do this only once: the files serve all later
calculations.

![The Pseudopotentials section with a file for Si](images/si-pseudopotentials.png)

## 6. Check and run

Look at the list of issues. It should say **No issues found.** The other settings have good defaults, and
you can leave them:
- **Precision level** is **Normal** (section **Precision**). It sets the plane-wave cutoff and the number
  of k-points.
- **Run on** is **This computer** (section **Resources**). **MPI processes** is the number of processor
  cores to use; 2 is enough here.

Press **Run**. If the button is grey, the line above it says why.

## 7. Watch the run

The **Jobs** panel at the bottom shows the run. Press **Monitor** to see more.

The run has two steps:
1. `scf` finds the electron density of silicon. It repeats the calculation until the density does not
   change any more. The plot **SCF accuracy** shows this: the points must fall below the green line. When
   the second step runs, click the line `scf` to see the plot again.
2. `bands` uses that density to compute the energies along the path.

![The monitor after both steps](images/si-monitor.png)

You may close PWGui during a run. The run goes on, and you find it again when you open the project.

## 8. Open the band structure

When the state of `bands` is "done", double-click that line. Or choose **Analysis → Band Structure** while
the monitor is in front. A tab named "Bands & DOS" opens.

![The band structure of silicon](images/si-bands.png)

Each line is an energy band. The horizontal axis is the path from step 4. Energies are relative to the
highest occupied level: **Zero** is set to **Valence band maximum**.

## 9. Read the gap

The line above the plot says: band gap 0.574 eV (indirect, along the path). Two circles mark where it
comes from:
- **VBM**, the *valence band maximum*, is the highest occupied state. It is at Γ.
- **CBM**, the *conduction band minimum*, is the lowest empty state. It is between Γ and X, close to X.

The two are at different places on the path, so the gap is *indirect*. This is why silicon emits light
badly. The smallest *direct* gap is 2.563 eV, at Γ.

Your last digit can differ a little with another version or another pseudopotential.

## 10. Why is it smaller than in experiment?

The measured gap of silicon is about 1.17 eV at low temperature, twice the value here. Nothing went
wrong. The calculation uses the PBE functional, an approximation of density-functional theory (DFT).
PBE is made for total energies and structures. The difference between its empty and its occupied levels
is not the energy that is needed to excite an electron, and it is typically 30 to 50 % too small in
semiconductors. More k-points or a higher precision do not repair this.

What you can trust in this plot is the shape of the bands, that the gap is indirect, and where its edges
are. For the size of the gap you need a better theory, such as GW
([Properties and studies](properties.md)).

## What next?

- Add the density of states: do step 4 again and also tick **Density of states (dos.x)** and
  **Projected DOS and Löwdin charges (projwfc.x)**. The plot then shows the density of states beside the
  bands, by element or by orbital.
- Save the numbers with **Export Bands CSV…**, for another plotting program.
- Relax a structure before you compute its bands: [From a CIF to a relaxed
  structure](cif-to-relaxed-structure.md).
