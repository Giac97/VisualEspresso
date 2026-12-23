# Wannier functions of silicon

This tutorial builds localized Wannier functions of silicon with Wannier90, from the SCF
calculation in one click, and checks that the interpolated bands follow the DFT bands. PWGui
chooses the projections for you (SCDM), so you don't write a projections block.

You need:
- PWGui with the GUI extra (see the [README](../../README.md#install-development));
- `pw.x` and `pw2wannier90.x` from Quantum ESPRESSO ≥ 7.1, and `wannier90.x` ≥ 3.0
  (`conda install -c conda-forge wannier90`). Set its directory in **Preferences → Codes**
  if it is not on `PATH`;
- a Si pseudopotential with atomic wavefunctions (`PP_CHI`): PWGui takes the number of
  functions from them (Σ(2l+1): 4 for sp³).

## 1. Tick Wannier functions

Open silicon (**File → Open Example → Si (diamond)**) and **Calculation → New pw.x
Calculation…**. On the **Properties** page tick **Wannier functions**. The modes are:
- **isolated** (SCDM, occupied bands): an insulator's valence bands, 4 functions for silicon;
- **erfc** (SCDM, entangled): the valence and the lower conduction bands, with μ and σ set from
  the Fermi energy (silicon: 8 functions, `num_wann` 8);
- **projections** (Expert): your own projections block.

The steps are the SCF, a non-SCF run on the full uniform mesh without symmetry (`wnscf`),
`wannier90.x -pp`, `pw2wannier90.x`, `wannier90.x`, and a DFT bands run at Wannier90's
interpolation points (`wbands`). The mesh defaults to 0.4 Å⁻¹ spacing; the preview shows every
input, including the `.win` file.

The CLI does the same: `pwgui run si.cif --properties wannier --wannier-mode erfc
--wannier-num-wann 8`. An `erfc` workflow needs the SCF's Fermi energy, so a deck export refuses
it (a run on the machine does not).

## 2. Run it and open the results

**Analysis → Wannier Functions** shows, for the finished workflow:
- the Wannier centres in the 3D view (for silicon's `isolated` run: on the Si–Si bonds) and the
  spreads in a table (about 1.65 Å² each for the 8 functions of the entangled run);
- the interpolated bands against the DFT bands from the `wbands` step, and the maximum and rms
  deviation inside the frozen window.

On a 4×4×4 mesh the maximum deviation in the frozen window is about 0.08 eV (rms 0.02 eV). It
falls as the mesh gets denser; use the deviation to decide when the mesh is enough.

## What to remember

- Wannier90 built without MPI exits 0 on errors: PWGui reads success from `All done` in the
  `.wout` file, never from the exit status.
- Spin-polarized and noncollinear calculations are refused (`wannier.spin`).
- The k-list order of the `.win` file and the nscf input is Wannier90's (first index slowest);
  PWGui writes both, so you never edit them.
