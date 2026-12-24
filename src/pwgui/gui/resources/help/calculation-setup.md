# Set up a calculation

Open a structure, then choose **Calculation → New pw.x Calculation…**. The entry is grey when no structure
tab is in front.

The setup window has sections on the left, the input that PWGui writes on the right, and the **Issues**
under it. An error stops you from running; a warning does not. Double-click an issue to go to its field.

## The sections

**Calculation**: what the main calculation does.
- **Single point energy (scf)**: the energy and forces of the structure as it is.
- **Geometry optimization (relax)**: moves the atoms until the forces are small.
- **Geometry + cell optimization (vc-relax)**: also changes the cell. Use it for a new crystal.
- **Molecular dynamics (md)**: atoms moving at a temperature.
- The other types are described in [Properties and studies](properties.md).

**Hamiltonian**: the physics.
- **Exchange–correlation**: the functional. It normally follows the pseudopotentials (PBE for most).
- **Spin treatment**: automatic means magnetic if the atoms have starting moments.
- **van der Waals correction**: for layered materials and molecules on surfaces.
- **DFT+U (HUBBARD card)**: for localized d and f electrons, for example in oxides of iron.

**Precision**: the numerical quality.
- **Precision level** sets the cutoffs, the k-points and the thresholds together. **Low** is for tests,
  **Normal** for most work, **High** and **Accurate** for small energy differences and stresses.
- **Method** (under **Occupations**): **Smearing (metals, safe default)** works for everything. Choose
  **Fixed (insulators)** for phonons, GW and optical properties of insulators.

**SCF**: how the electron density converges. Change it when a run does not converge
([Troubleshooting](troubleshooting.md)).

**Relaxation & MD**: thresholds and steps for moving atoms.

**Properties**: what else to compute after the main calculation ([Properties and
studies](properties.md)).

**Pseudopotentials**: one file for each element. **Family** follows a tested set. **Get Pseudopotentials…**
downloads one.

**Resources**: where and with how many processors to run.

**Expert**: any other variable of `pw.x`, with its documentation.

## Run or export

- **Run** starts the calculation. When it is grey, the line above it says why.
- **Export Deck…** writes a directory with the inputs, the pseudopotentials and a script, to run on another
  computer.

## Start from an existing calculation

- Right-click a calculation in the project and choose **Clone Settings…**.
- **File → Import pw.x Input…** opens an input file that you already have. **File → Import Input Deck…**
  opens an exported directory.

## Limits

- The defaults are a good start, not a proof. Test the cutoff and k-points for your material with
  **Calculation → Workflows → Convergence Test…**.
- After a relaxation the later steps are not known in advance, so a relaxation with properties can be run
  but not exported.
