#!/bin/bash -l
#SBATCH --job-name=extra
#SBATCH --partition=rome
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --acctg-freq=task=1
#SBATCH --time=00:50:00
#SBATCH --output=logs/%x-%j.out
# Two questions left by job 2823915 (one node):
#  1. the computation of part 1 alone, WITHOUT the progress thread
#  2. large d: 8 MB tile (512x2048) or 2 MB (256x1024)? Part 3, 64 x 2, thread on
source /mnt/apps/share/pds-data/sw/env.sh
echo "job $SLURM_JOB_ID on $SLURM_JOB_NODELIST"

MPIR_CVAR_ASYNC_PROGRESS=0 srun ./bin/part1 personal compute -

export MPIR_CVAR_ASYNC_PROGRESS=1
for D in sift1m gist1m; do
  srun ./bin/part3-512x2048 $D -
  srun ./bin/part3 $D -
done

sacct -j $SLURM_JOB_ID -o JobID%15,NTasks,Elapsed,MaxRSS,AveRSS,State
