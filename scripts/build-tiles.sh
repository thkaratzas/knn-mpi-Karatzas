#!/bin/bash
# Part 1 with three tile sizes TQ x TC (G is 8 MB, 2 MB, 0.5 MB).
# Run on the login node, from the repository root, after sourcing env.sh.
for T in "512 2048" "256 1024" "128 512"; do
  set -- $T
  mpicc -O3 -Wall -Istarter -Isrc -DTQ=$1 -DTC=$2 -o bin/part1-$1x$2 \
        src/part1.c src/kernel.c starter/knnio.c -lmatio -lhdf5 -lopenblas -lm
  echo "built bin/part1-$1x$2"
done
