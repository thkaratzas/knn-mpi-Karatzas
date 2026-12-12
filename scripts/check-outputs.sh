#!/bin/bash -l
#SBATCH --job-name=check-outputs
#SBATCH --partition=batch
#SBATCH --ntasks=1
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.out
# Do the three parts give the same neighbors on the real data sets?
source /mnt/apps/share/pds-data/sw/env.sh
K=$SCRATCH/knn
for D in personal mnist sift1m; do
  echo "--- $D: part 1 vs part 2, part 1 vs part 3"
  srun ./bin/compare $K/knn-$D-part1.mat $K/knn-$D-part2.mat
  srun ./bin/compare $K/knn-$D-part1.mat $K/knn-$D-part3.mat
done
