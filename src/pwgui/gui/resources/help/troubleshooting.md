# Troubleshooting

## Before a run

**Run** is grey. The line above the button says why. The usual reasons:
- *A program was not found.* Set its directory: [Codes and settings](codes-and-settings.md).
- *No pseudopotential for an element.* Press **Get Pseudopotentials…** in the section **Pseudopotentials**. If the
  family that you downloaded does not have the element, try another family.
- *There are errors under Issues.* Double-click an error to go to its field.

**New pw.x Calculation…** is grey. It needs a structure: open one, or click its tab.

A download fails. Check the internet connection and try again. Some institutes block downloads; then get
the files with a web browser and add their directory in **Edit → Preferences…**, **Pseudopotentials**.

## A run fails

Open **Monitor**. PWGui shows the problem and what to do about it. The tab **Output** has the full text of the
program, and **Next Warning or Error** jumps to the important lines.

| Problem | What to try |
|---|---|
| The SCF does not converge | in **SCF**, lower **Mixing factor, mixing_beta** to 0.3; for a metal use smearing; for a slab use **Local Thomas–Fermi (surfaces, inhomogeneous)** |
| Out of memory | fewer **MPI processes**, 1 for **k-point pools (-nk)**, or a smaller cell |
| The relaxation ran out of steps | press **Continue** in its results |
| The run does not start with several processes | the **MPI launcher (mpirun)** does not belong to this `pw.x` |
| The time or the computer stopped a workflow | press **Resume** in **Jobs** |

A run with several processes is not faster, or writes everything several times: this is also the wrong
MPI launcher.

## A strange result

- The gap is too small: normal with PBE. See the end of [Silicon band
  structure](silicon-band-structure.md).
- A magnetic material has no moment: give the atoms starting moments with **Magnetism** above the atom table.
- Phonons have negative (imaginary) frequencies: relax the structure first, with a higher
  **Precision level**. If they stay, the structure may really be unstable.
- Energies of two runs cannot be compared: they need the same pseudopotentials, cutoffs and functional. See
  [batches](batches-and-comparison.md).

## The window

- The 3D view is empty or says that it is disabled: the graphics driver or a remote connection does not
  support it. Everything else works.
- A panel disappeared: **View → Reset Layout**.
- The panel **Log** at the bottom shows what PWGui did, with its warnings.

## Something went wrong in PWGui itself

PWGui shows a report that you can copy or save. It sends nothing. **Help → Problem Report…** (or `pwgui report` in
a terminal) shows the versions and the last crash. Read a report before you pass it on: it can name your files
and structures.

The log is `logs/pwgui.log` in PWGui's cache folder (on Linux `~/.cache/pwgui`).
