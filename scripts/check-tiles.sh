#!/bin/bash -l
#SBATCH --job-name=check-tiles
#SBATCH --partition=batch
#SBATCH --ntasks=7
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:05:00
#SBATCH --output=logs/%x-%j.out
# After the change of the tile size: parts 1-3 against the serial result.
source /mnt/apps/share/pds-data/sw/env.sh
export MPIR_CVAR_ASYNC_PROGRESS=1
srun ./bin/part1 personal both $SCRATCH/c1.mat 20000
srun ./bin/part2 personal $SCRATCH/c2.mat 20000
srun ./bin/part3 personal $SCRATCH/c3.mat 20000
for N in 1 2 3; do
  srun --ntasks=1 ./bin/compare $SCRATCH/t1.mat $SCRATCH/c$N.mat
done
