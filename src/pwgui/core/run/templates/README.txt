pw.x input deck "${name}"
==========================

Exported by PWGui ${pwgui_version} on ${date}.
Input checked against the Quantum ESPRESSO ${qe_version} input schema.

Contents
--------
  pw.in            pw.x input (ibrav=0, CELL_PARAMETERS in Å, crystal positions)
${pseudo_line}
  structure.cif    the structure, for viewers (species labels such as Fe1/Fe2 are not kept)
  structure.extxyz the structure, lossless (labels, constraints, magnetic moments)
  run.sh           run here:            bash run.sh
  job.slurm        Slurm template:      edit the lines marked EDIT, then  sbatch job.slurm
  pwgui.json       machine-readable description (PWGui can re-import it)

Running
-------
run.sh defaults to the settings of the exporting machine:
  PW=${pw_text}
  MPIRUN=${mpirun_text}
  NP=${nprocs}  NK=${npool}  OMP_NUM_THREADS=${omp_threads}
Override any of them on another machine, e.g.:  PW=pw.x MPIRUN=mpirun NP=8 bash run.sh
Use the MPI launcher that matches the MPI library pw.x was built with.

Pseudopotentials (md5)
----------------------
${pseudo_table}
${pseudo_note}
