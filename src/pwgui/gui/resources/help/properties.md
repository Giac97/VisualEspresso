# Properties and studies

A *property* is computed after the main calculation, in the same workflow. Tick it in the section
**Properties** of the setup window, or choose it in **Calculation → Workflows**, which ticks it for you. When
the run is done, open the result in the menu **Analysis**.

After a relaxation, properties are computed for the relaxed structure.

## With Quantum ESPRESSO alone

| In Calculation → Workflows | Result in Analysis | Notes |
|---|---|---|
| **Band Structure…** | **Band Structure** | gaps are too small with PBE |
| **DOS / PDOS…** | **Density of States** | by element, atom and orbital |
| **Charge Density / ELF…** | **Volumetric Data** | in 3D and as a slice |
| **Work Function…** | **Volumetric Data** | slabs only |
| **Phonons (DFPT)…** | **Phonons** | relax first; slow: hours for more than a few atoms |
| **Molecular Vibrations (DFPT)…** | **Molecular Vibrations** | with the infrared spectrum |
| **Hubbard U (hp.x)…** | **Hubbard U** | slow |
| **Optical Spectra (epsilon.x)…** | **Optical Spectra** | norm-conserving files; no excitons |
| **Molecular Absorption (TDDFPT)…** | **TDDFPT Spectra** | molecules, Γ point only |
| **Electron Energy Loss (TDDFPT)…** | **TDDFPT Spectra** | norm-conserving files, insulators |
| **Carrier Mobility (EPW)…** | **Carrier Mobility (EPW)** | very slow; non-magnetic semiconductors |
| **Superconductivity (EPW)…** | **Superconductivity (EPW)** | very slow; non-magnetic metals |

*Norm-conserving files* are a kind of pseudopotential. The PseudoDojo families in
**Tools → Pseudopotential Library…** have them; the SSSP families mix several kinds.

## With another program

These need a program that you install yourself. **Edit → Preferences…**, **Codes** shows which ones PWGui
finds.

| In Calculation → Workflows | Program | Notes |
|---|---|---|
| **Wannier Functions…** | Wannier90 | not for magnetic materials |
| **Bader Charges…** | bader | best with PAW files |
| **Transport (BoltzTraP2)…** | BoltzTraP2 | per relaxation time, which it does not compute |
| **Fermi Surface…** | IFermi | metals; opens in **Analysis → Fermi Surface** |
| **Quasiparticle Bands (GW)…** | Yambo | better gaps; insulators, norm-conserving files |
| **Absorption with Excitons (BSE)…** | Yambo | adds the GW steps |
| **Implicit Solvation (Environ)…** | Environ | molecules and neutral slabs |

If a program is missing, the setup says "Export only": you can write the inputs and run them elsewhere.

## Studies

A study runs the same calculation several times. They are at the end of **Calculation → Workflows**:
- **Convergence Test…** finds the cutoff and k-points that you need. In the result,
  **Use These Values…** starts a calculation with them.
- **Equation of State…** gives the equilibrium volume and the bulk modulus.
- **Elastic Constants…** gives the stiffness matrix and the moduli.
- **Phonons by Displacements…** gives phonons from the forces in larger cells with one atom moved
  (phonopy). Use it for what **Phonons (DFPT)…** refuses, such as hybrid functionals. Relax the structure first, or
  choose a relaxation under **Start from**. The result is in **Analysis → Phonons**. Check that a larger supercell
  gives the same frequencies.
- **Thermal Expansion…** repeats those phonons at several volumes. It gives the expansion, the bulk modulus and the
  heat capacity against temperature, in **Analysis → Thermal Expansion**. If the temperatures end early, scan larger
  volumes. The expansion needs a high cutoff and dense k-points: repeat it with better ones and compare. It is slow: with 7 volumes, seven times the runs of the phonons.
- **Lattice Thermal Conductivity…** finds how much heat the phonons carry (phono3py), from the forces in several large
  cells with every atom moved a little. Relax the structure first. The result is in
  **Analysis → Lattice Thermal Conductivity**, where you can also change the q-points. Compare
  larger cells and more of them before you trust a number. With a transport calculation, **Figure of merit ZT** in
  **Analysis → Transport Coefficients** uses it: **From Study…** takes the study's folder. ZT also needs a relaxation
  time, which you have to assume.
- **Transition State (NEB)…** finds the path and the barrier between two structures.

## From finished runs

- **Analysis → Phase Diagram…** shows which phase is stable at a temperature and pressure.
- **Analysis → Trajectory (MD)** shows temperature, pair distances and diffusion of a molecular dynamics
  run.

## Limits

- The default meshes of GW, excitons, mobility and superconductivity give a first look, not a final
  number. These results converge slowly: repeat them with finer meshes and compare.
- Properties that a calculation cannot have are grey, and the reason is written under them.
