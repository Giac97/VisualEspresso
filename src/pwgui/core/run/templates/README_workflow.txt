Workflow deck "${name}"
${underline}

Exported by PWGui ${pwgui_version} on ${date}.
Inputs checked against the Quantum ESPRESSO ${qe_version} input schemas.

Steps (run in this order, each in steps/<name>/)
------------------------------------------------
${step_table}

Contents
--------
  steps/           one directory per step, with its input
${pseudo_line}
  structure.cif    the structure, for viewers (species labels such as Fe1/Fe2 are not kept)
  structure.extxyz the structure, lossless (labels, constraints, magnetic moments)
  run.sh           run here:            bash run.sh
${slurm_line}
  pwgui.json       machine-readable description (PWGui can re-import it)

Running
-------
run.sh runs the steps in order. A step whose parent failed is skipped; the other branches still
run. bands and nscf steps start from a copy of their parent's outdir without the wavefunctions,
so branches never overwrite each other. dos.x always runs on one process.

run.sh defaults to the settings of the exporting machine:
${program_lines}
  MPIRUN=${mpirun_text}
  NP=${nprocs}  NK=${npool}  OMP_NUM_THREADS=${omp_threads}
Override any of them on another machine, e.g.:  BIN=/opt/qe/bin MPIRUN=mpirun NP=8 bash run.sh
Use the MPI launcher that matches the MPI library the programs were built with.

Pseudopotentials (md5)
----------------------
${pseudo_table}
${pseudo_note}
