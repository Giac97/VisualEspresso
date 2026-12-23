# Elastic constants of aluminium

This tutorial computes the elastic constants C₁₁, C₁₂ and C₄₄ of fcc aluminium, with the bulk
modulus and the stability checks, from strained copies of one SCF calculation. A metal needs
care: its stresses depend on the smearing and the k-mesh, so you converge those first.

You need:
- PWGui with the GUI extra (see the [README](../../README.md#install-development));
- `pw.x` from Quantum ESPRESSO ≥ 7.1;
- an Al pseudopotential (the pslibrary PAW file `Al.pbe-n-kjpaw_psl.1.0.0.UPF` or an SSSP one).
  Setup of the pseudopotential library is in
  [From a CIF to a relaxed structure](cif-to-relaxed-structure.md).

Aluminium's constants at the settings below are C₁₁ 104.2, C₁₂ 64.4 and C₄₄ 22.1 GPa, K 77.7 GPa
(PBE; experiment 107–114, 61–62, 28–32 GPa). PBE underestimates them, and C₄₄ is the most
sensitive to the mesh.

## 1. Converge the k-mesh and smearing first

At Low precision the shear stresses of aluminium are k-point noise (C₄₄ comes out negative, and
PWGui flags it `elastic.noisy`). Start with a convergence test:

**Calculation → Convergence Test…** (or `pwgui run al.cif work/ --study convergence`) scans the
cutoff and the k-spacing as variants of one workflow and reports where the energy, pressure and
forces stop changing, against thresholds that depend on the precision level (5 / 1 / 0.5 /
0.1 meV/atom from Low to Accurate). **Analysis → Convergence Test** plots every scan with its
threshold, and **Use These Values** starts a new calculation with the suggested cutoff and
k-spacing.

For this tutorial use a k-spacing of 0.12 Å⁻¹ with 0.27 eV smearing (Marzari–Vanderbilt), at Normal
precision.

## 2. Ask for the elastic constants

In the setup dialog choose the calculation type **Elastic Constants**, with those settings.
The command line equivalent is

```bash
pwgui run al.cif --project Al --precision normal --kspacing 0.12 --study elastic
```

PWGui strains the SCF's structure in the spglib-standardized conventional frame, with the strain
patterns of the Laue class (two for cubic), relaxes the ions where symmetry leaves them free,
and fits σ = σ₀ + C·e to the stresses. Every strained run is a variant step of one workflow:
the monitor lists them, and one project entry keeps them.

## 3. Read the results

Open **Analysis → Elastic Constants** on the finished workflow. The document shows:
- the Cᵢⱼ matrix in Voigt notation (xx, yy, zz, yz, xz, xy; engineering shears; GPa), with the
  allowed form for the point group (cubic: three independent constants);
- Voigt, Reuss and Hill bulk and shear moduli, Young's modulus and Poisson's ratio;
- the stability check (Born criteria: the eigenvalues of C), and the fit's scatter per
  constant. A warning means the stresses are noisy: raise the k-mesh or the smearing.

Compare K with the bulk modulus of the equation of state (**Calculation → Equation of State…**,
the same SCF over ±6 % in volume): they agree within a few percent when both are converged.

## What to remember

- Metals: converge k-points and smearing before reading shear constants.
- The strain frame is the standardized conventional cell, which is why the matrix looks cubic
  even when you started from a primitive cell.
- A relaxed cell is the reference: elastic constants of a cell that is not at zero pressure are
  not the ones of the material. Relax first (the workflow starts from your structure's cell as
  it is).
