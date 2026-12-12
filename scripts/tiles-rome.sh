#!/bin/bash -l
#SBATCH --job-name=tiles
#SBATCH --partition=rome
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --acctg-freq=task=1
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# What limits the kernel? Part 1 on personal with three tile sizes,
# 64 x 2 (thread on) and 128 x 1 (thread off), on ONE node.
# Also the memory of parts 2 and 3 on personal, sampled every second.
source /mnt/apps/share/pds-data/sw/env.sh
echo "job $SLURM_JOB_ID on $SLURM_JOB_NODELIST"

for T in 512x2048 256x1024 128x512; do
  echo "--- tiles $T"
  MPIR_CVAR_ASYNC_PROGRESS=1 srun ./bin/part1-$T personal both -
  MPIR_CVAR_ASYNC_PROGRESS=0 srun --ntasks=128 --cpus-per-task=1 ./bin/part1-$T personal both -
done

echo "--- memory of parts 2 and 3, 64 x 2"
export MPIR_CVAR_ASYNC_PROGRESS=1
srun ./bin/part2 personal -
srun ./bin/part3 personal -

sacct -j $SLURM_JOB_ID -o JobID%15,NTasks,AllocCPUS,Elapsed,MaxRSS,State
