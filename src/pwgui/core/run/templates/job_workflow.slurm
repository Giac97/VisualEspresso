#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Slurm job for the workflow deck "${name}" (exported by PWGui ${pwgui_version} on ${date}).
# Lines marked EDIT depend on your cluster. Submit with:   sbatch job.slurm
#SBATCH --job-name=${job_name}
#SBATCH --nodes=1
#SBATCH --ntasks=${nprocs}
#SBATCH --cpus-per-task=${omp_threads}
#SBATCH --time=01:00:00              # EDIT: wall-clock limit
#SBATCH --partition=EDIT_PARTITION   # EDIT
#SBATCH --account=EDIT_ACCOUNT       # EDIT (or delete this line)

# EDIT: make Quantum ESPRESSO (validated against ${qe_version}) available, e.g.
# module load quantum-espresso

cd "$${SLURM_SUBMIT_DIR:-.}"
# run.sh runs every step in order; the programs come from PATH, the ranks from srun.
export OMP_NUM_THREADS=$${SLURM_CPUS_PER_TASK:-1}
BIN= PW=pw.x DOS=dos.x PROJWFC=projwfc.x PP=pp.x \
    MPIRUN=srun NPFLAG=-n NP=$${SLURM_NTASKS:-${nprocs}} NK=${npool} bash run.sh
