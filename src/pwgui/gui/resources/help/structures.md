# Get, build and edit structures

Every calculation starts from a structure. It opens in its own tab, with a 3D view above a table of the
atoms.

## Open a structure

- **File → Open Example** has four crystals to try.
- **File → Import Structure…** reads CIF, POSCAR, XYZ, PDB, XSF and Quantum ESPRESSO inputs. You can also
  drop a file on the window. If a file has no unit cell (a molecule), PWGui offers to put it in a box.
- **Build → Search Structure Databases (OPTIMADE)…** searches Materials Project, Alexandria, COD and OQMD.
  Type the elements, press **Search**, select a result and press **Import**. This needs an internet
  connection.

## Build a structure

All builders are in the menu **Build**. Each shows the result in 3D before you press **Build**.

| Entry | What it makes |
|---|---|
| **Crystal from Space Group…** | a crystal from its space group, lattice and atoms |
| **Molecule in a Box…** | a small molecule in an empty box |
| **Supercell / Transform…** | a larger cell, or the primitive or conventional cell |
| **Surface Slab…** | a surface: a slab of the crystal with vacuum |
| **Adsorbate…** | an atom or molecule on a slab |
| **Interface…** | two slabs or layers on each other, in a cell that fits both |
| **Defect…** | a missing or replaced atom |

All except the first two start from the structure in the current tab, so open one first.

## Look and measure

The buttons above the 3D view turn it (**Along a**, **Along b**, **Along c**, **Reset**) and save a picture
(**Screenshot…**). With **Measure**, click two atoms for a distance, three for an angle, four for a
dihedral angle. **Select** goes back to selecting atoms.

## Edit atoms

- Change a value in the table, or use **Add Atom…** and **Move…** above the 3D view.
- **Substitute…** and **Delete** act on the selected atoms.
- **Magnetism** gives the atoms starting moments. Do this for magnetic materials: without starting
  moments the calculation is not magnetic.
- **Constraints** keeps atoms fixed during a relaxation, for example the lower layers of a slab.
- **Edit → Undo** takes back a change.

In a project, **File → Save Structure to Project** keeps the changed structure as a new one. The original
stays as it was.

## Limits

- Slabs and adsorption sites need the package pymatgen. The *builders* option of the installation
  contains it.
- Partly occupied sites (disorder) are not supported. The database search refuses such entries; check the
  atoms of a CIF file yourself.
