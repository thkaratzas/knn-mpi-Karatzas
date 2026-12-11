#!/bin/bash -l
#SBATCH --job-name=part1-personal
#SBATCH --partition=rome
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# Part 1 on the personal data set, 64 processes x 2 cores:
#   step 0: both, progress thread on (writes the output)
#   step 1: computation only     step 2: communication only
#   step 3: both, progress thread off
# Submit from the repository root:  sbatch scripts/part1-personal.sh
source /mnt/apps/share/pds-data/sw/env.sh
echo "job $SLURM_JOB_ID on $SLURM_JOB_NODELIST"

export MPIR_CVAR_ASYNC_PROGRESS=1
srun ./bin/part1 personal both $SCRATCH/knn-personal-part1.mat
srun ./bin/part1 personal compute
srun ./bin/part1 personal comm

export MPIR_CVAR_ASYNC_PROGRESS=0
srun ./bin/part1 personal both

sacct -j $SLURM_JOB_ID -o JobID,NTasks,AllocCPUS,Elapsed,MaxRSS,State
