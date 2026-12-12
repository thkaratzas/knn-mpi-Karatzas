#!/bin/bash -l
#SBATCH --job-name=rome-cpu
#SBATCH --partition=rome
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:02:00
#SBATCH --output=logs/%x-%j.out
# Are Slurm's "CPUs" on rome physical cores or hardware threads?
lscpu | grep -E "Model name|^CPU\(s\)|Thread\(s\) per core|Core\(s\) per socket|Socket\(s\)"
echo "this task may use cores: $(taskset -cp $$ | cut -d: -f2)"
cat /sys/devices/system/cpu/cpu0/topology/thread_siblings_list
