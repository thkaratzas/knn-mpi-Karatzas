#!/bin/bash -l
#SBATCH --job-name=diag-mnist
#SBATCH --partition=batch
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:25:00
#SBATCH --output=logs/%x-%j.out
# mnist, 8 x 2 cores: is it just slow, or does the progress thread hurt?
source /mnt/apps/share/pds-data/sw/env.sh
echo "job $SLURM_JOB_ID on $SLURM_JOB_NODELIST"
lscpu | grep -E "Model name|^CPU\(s\)"

echo "--- thread off, both"
MPIR_CVAR_ASYNC_PROGRESS=0 timeout 420 srun ./bin/part1 mnist both -
echo "exit code $?"

echo "--- thread on, compute only"
MPIR_CVAR_ASYNC_PROGRESS=1 timeout 420 srun ./bin/part1 mnist compute -
echo "exit code $?"

echo "--- thread on, both"
MPIR_CVAR_ASYNC_PROGRESS=1 timeout 420 srun ./bin/part1 mnist both -
echo "exit code $?"
