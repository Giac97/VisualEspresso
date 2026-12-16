# Work function of Pt(111) with oxygen

This tutorial takes platinum from a structure database to the work function of a Pt(111) slab
with oxygen on one side. O pulls electrons towards itself, so its side's work function rises
and the two surfaces' values differ. PWGui sees that the slab is asymmetric, turns on pw.x's
dipole correction and reports one work function per surface. You don't edit any text. The run
takes about 6½ minutes on two cores at Low precision.

You need:
- PWGui installed with the GUI and builders extras (`pip install -e ".[gui,builders]"`; the
  builders extra brings pymatgen, for slabs and adsorption sites);
- `pw.x` and `pp.x` from Quantum ESPRESSO ≥ 7.1;
- PBE pseudopotentials for Pt and O. The pslibrary files `Pt.pbe-n-kjpaw_psl.1.0.0.UPF` and
  `O.pbe-n-kjpaw_psl.1.0.0.UPF` are used here (`python tools/fetch_test_pseudos.py DIR`
  downloads them); SSSP works as well;
- a network connection for the search. Everything else works offline.

## 1. Find platinum in a database

Create a project first (**File → New Project…**), so every structure you make is kept with
the one it came from. Then **Build → Search Structure Databases (OPTIMADE)…**:
- **Elements:** type `Pt`, or press **Table…** and click Pt in the periodic table.
- **Number of elements:** up to 1, for the pure metal.
- **Databases:** Materials Project, Alexandria and COD are ticked; OQMD is listed but often
  slow. Queries go out only when you press **Search**, and only to the ticked databases.

Each database answers in its own row: how many matches it has, or why it refused the query.
Select **mp-126**: the preview shows the fcc cell with its space group and density. **Import**
opens it as a structure in the project.

![The search dialog: Materials Project's answer, mp-126 selected and previewed](images/pt-01-search.png)

The structure remembers where it came from: its provenance holds the database, the entry's id,
its OPTIMADE address and the date. The project tree names it "Pt (Materials Project mp-126)".

## 2. Cut the (111) slab

**Build → Surface Slab…** cuts the current structure. The defaults are (111) and the
symmetric termination; set **Layers** to 3 and **Vacuum** to 14 Å. Layers are atomic planes,
and the slab is centred in its cell with c along the surface normal.

![The slab dialog: Pt(111), 3 layers, 14 Å of vacuum](images/pt-02-slab.png)

Three layers are thin: they keep the run short. For production work, add layers until the
work function stops changing.

## 3. Put oxygen in the fcc hollow

**Build → Adsorbate…** lists the slab's adsorption sites on the top surface: top, bridge and
the two hollows. The fcc hollow (above a third-layer atom) is where O sits on Pt(111). Pick
**hollow (fcc)** with O as the adsorbate; the height is the O–Pt bond length. One O per
surface cell is a full monolayer.

![The adsorbate dialog: O in the fcc hollow of the 1×1 cell](images/pt-03-adsorbate.png)

## 4. Set up the work function

**Calculation → New pw.x Calculation…** on the slab with oxygen:
- **Precision:** Low, for this tutorial.
- **Properties:** tick **Work function of a slab**. The preview gets a
  second tab, `potential`: pp.x writes the potential that the analysis averages over planes.

![The Properties page with the work function ticked](images/pt-04-properties.png)

On the **Hamiltonian** page, **Dipole correction** is Auto, and its note says what Auto
decided: on, because the two surfaces differ. A slab whose two surfaces differ has a dipole,
and periodic images would put an artificial field across the vacuum. pw.x's correction adds a
sawtooth potential that cancels it, dropping in the middle of the vacuum. The note says where
(here 0.9829–1.0829 of c: the drop passes the cell boundary). PWGui writes `eamp = 0`, so the
sawtooth corrects the dipole and adds no external field.

![The Hamiltonian page: the dipole correction is on, with the drop in the vacuum](images/pt-05-dipole.png)

A symmetric slab, the clean Pt(111) one for example, has no dipole: Auto turns the correction
on only for the work function's sake, and both surfaces then give the same value.

## 5. Run it

**Run** starts the workflow: the SCF (6½ minutes here), then pp.x (a few seconds). The monitor
shows both steps and the SCF's convergence. When pp.x finishes, the `potential` row reads
*work function 6.170 eV (top), 5.786 eV (bottom)*.

![The workflow monitor: both steps done, one work function per surface](images/pt-06-monitor.png)

## 6. Read the work functions

Double-click the `potential` step in the project tree (or select the workflow and use
**Analysis → Volumetric Data**); the **Work Function** tab opens. The plot shows the planar average of the electrostatic potential along c and
its macroscopic average, which smooths the oscillations inside the slab.

![The work function plot: the dipole drop shaded, the two vacuum levels marked](images/pt-07-work-function.png)

The sawtooth's drop is shaded (at the cell's two ends: it passes the boundary). It splits the
vacuum into the side above the O and the side below the bare Pt. Each side's vacuum level is
averaged on the flat stretch next to the drop, away from the surface where the potential still
rises:

| Surface | Vacuum level | Φ = vacuum level − E_F |
|---|---|---|
| top (with O) | 9.649 eV | **6.170 eV** |
| bottom (bare Pt) | 9.264 eV | **5.786 eV** |

E_F is 3.478 eV. The bare side's 5.79 eV matches PBE literature for Pt(111) (about
5.7–5.8 eV). The full O monolayer raises its side by 0.38 eV. Without the dipole correction,
a single value would come out between the two, right for neither surface; PWGui warns when a
work function is set up that way.

The numbers depend on the settings: with Materials Project's PBE lattice (a = 3.94 Å) and
the Low precision defaults, these are the values; the test fixture (a = 3.97 Å, coarser k
points) gives 6.07 and 5.77 eV. Converge the k points, cutoffs, vacuum and layers before
trusting the second decimal.

## 7. Measure the O–Pt bond

Open the slab with oxygen and press **Measure** on the view's tool bar. Click the O atom, then
a Pt atom of the top layer: the view draws the bond and labels it, and the tool bar and status
bar repeat the value (here O4–Pt3: 2.020 Å). Three atoms give an angle and four a dihedral;
the measurement uses the closest periodic images, so atoms on opposite sides of the cell are
measured across the boundary. **Add Atom…** and **Move…** next to it edit the structure, with
undo.

![Measuring the O–Pt distance in the 3D view](images/pt-08-measure.png)

The project tree keeps the whole chain: mp-126, the slab cut from it, the slab with O, and the
workflow with its two steps.
