# On Aristotle, first:  source /mnt/apps/share/pds-data/sw/env.sh
.RECIPEPREFIX = >
CC     = mpicc
CFLAGS ?= -O3 -Wall -Istarter -Isrc
LDLIBS  = -lmatio -lhdf5 -lopenblas -lm
IO      = starter/knnio.c

bin/test_kernel: src/test_kernel.c src/kernel.c src/knn.h $(IO)
> @mkdir -p bin
> $(CC) $(CFLAGS) -o $@ src/test_kernel.c src/kernel.c $(IO) $(LDLIBS)

clean:
> rm -rf bin
.PHONY: clean
