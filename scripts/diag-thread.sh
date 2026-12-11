#!/bin/bash -l
#SBATCH --job-name=diag-thread
#SBATCH --partition=batch
#SBATCH --ntasks=7
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:06:00
#SBATCH --output=logs/%x-%j.out
# Why does the progress thread make the runs time out? Small test, n = 20000.
source /mnt/apps/share/pds-data/sw/env.sh
echo "job $SLURM_JOB_ID on $SLURM_JOB_NODELIST"

echo "--- cores of each task"
srun bash -c 'echo "task $SLURM_PROCID on $(hostname): cores $(taskset -cp $$ | cut -d: -f2)"'

echo "--- thread off"
MPIR_CVAR_ASYNC_PROGRESS=0 srun ./bin/part1 personal both - 20000

echo "--- thread on (limit 2 minutes)"
MPIR_CVAR_ASYNC_PROGRESS=1 timeout 120 srun ./bin/part1 personal both - 20000
echo "exit code $?   (124 = stopped by timeout)"
