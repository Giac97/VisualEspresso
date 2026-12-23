#!/bin/bash
#SBATCH --job-name='Si bands'
#SBATCH --partition=work
#SBATCH --account=project123
#SBATCH --qos=normal
#SBATCH --time=01:00:00
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=2
#SBATCH --nodes=2
#SBATCH --signal=B:USR1@120
#SBATCH --output=slurm-%j.out
module load quantum-espresso/7.5
module load python/3.11
export OMP_NUM_THREADS=2
export SRUN_CPUS_PER_TASK=2
cd /scratch/pwgui/jobs/si-bands
exec "$HOME"/.local/share/pwgui-remote/0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef/venv/bin/python -m pwgui.core.run.supervisor /scratch/pwgui/jobs/si-bands
