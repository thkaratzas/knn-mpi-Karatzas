#!/bin/bash -l
#SBATCH --job-name=measure2
#SBATCH --partition=rome
#SBATCH --nodes=1
#SBATCH --acctg-freq=task=1
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out
# All the measurements of the statement, in one job on one rome node (128 cores).
# Every program prints a line  csv,job,step,data,part,p,thread,total,mode
# Submit from the repository root:  sbatch scripts/measure-rome.sh
source /mnt/apps/share/pds-data/sw/env.sh
echo "job $SLURM_JOB_ID on $SLURM_JOB_NODELIST"
OUT=$SCRATCH/knn
mkdir -p $OUT
export MPIR_CVAR_ASYNC_PROGRESS=1

# 1. parts 1-3 on personal and mnist, 64 x 2, thread on
for D in personal mnist; do
  srun ./bin/part1 $D both $OUT/knn-$D-part1.mat
  srun ./bin/part2 $D $OUT/knn-$D-part2.mat
  srun ./bin/part3 $D $OUT/knn-$D-part3.mat
done

# 2. part 1 on personal: computation alone, communication alone,
#    thread off, and 128 single-core processes without the thread
srun ./bin/part1 personal compute -
srun ./bin/part1 personal comm -
MPIR_CVAR_ASYNC_PROGRESS=0 srun ./bin/part1 personal both -
MPIR_CVAR_ASYNC_PROGRESS=0 srun --ntasks=128 --cpus-per-task=1 ./bin/part1 personal both - \
  || echo "128 x 1 step failed"

# 3. part 3 on personal, five times, for the variance
for R in 1 2 3 4 5; do
  srun ./bin/part3 personal -
done

# 4. personal, parts 1-3, p = 8, 16, 32 (2 cores each; p = 64 is in 1.)
for P in 8 16 32; do
  srun --ntasks=$P ./bin/part1 personal both -
  srun --ntasks=$P ./bin/part2 personal -
  srun --ntasks=$P ./bin/part3 personal -
done

# 5. parts 1-3 on sift1m, then part 3 on gist1m, 64 x 2
srun ./bin/part1 sift1m both $OUT/knn-sift1m-part1.mat
srun ./bin/part2 sift1m $OUT/knn-sift1m-part2.mat
srun ./bin/part3 sift1m $OUT/knn-sift1m-part3.mat
srun ./bin/part3 gist1m $OUT/knn-gist1m-part3.mat

# 6. part 3 with 128 single-core processes, thread off
for D in mnist personal sift1m gist1m; do
  MPIR_CVAR_ASYNC_PROGRESS=0 srun --ntasks=128 --cpus-per-task=1 ./bin/part3 $D -
done

sacct -j $SLURM_JOB_ID -o JobID%15,NTasks,AllocCPUS,Elapsed,MaxRSS,State
