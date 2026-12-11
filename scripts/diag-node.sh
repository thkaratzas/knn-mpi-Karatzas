#!/bin/bash -l
#SBATCH --job-name=diag-node
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --exclude=cn17
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out
# All 8 processes on ONE node (not cn17): does the progress thread hang
# when every message goes through shared memory?
source /mnt/apps/share/pds-data/sw/env.sh
echo "job $SLURM_JOB_ID on $SLURM_JOB_NODELIST"

echo "--- thread off, mnist"
MPIR_CVAR_ASYNC_PROGRESS=0 timeout 400 srun ./bin/part1 mnist both -
echo "exit code $?"

echo "--- thread on, personal n=20000 (small messages)"
MPIR_CVAR_ASYNC_PROGRESS=1 timeout 60 srun ./bin/part1 personal both - 20000
echo "exit code $?"

echo "--- thread on, mnist (large messages)"
MPIR_CVAR_ASYNC_PROGRESS=1 timeout 400 srun ./bin/part1 mnist both -
echo "exit code $?"
