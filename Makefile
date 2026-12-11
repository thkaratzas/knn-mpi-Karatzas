# On Aristotle, first:  source /mnt/apps/share/pds-data/sw/env.sh
.RECIPEPREFIX = >
CC     = mpicc
CFLAGS ?= -O3 -Wall -Istarter -Isrc
LDLIBS  = -lmatio -lhdf5 -lopenblas -lm
IO      = starter/knnio.c

all: bin/test_kernel bin/part1 bin/part2 bin/part3 bin/compare

bin/test_kernel: src/test_kernel.c src/kernel.c src/knn.h $(IO)
> @mkdir -p bin
> $(CC) $(CFLAGS) -o $@ src/test_kernel.c src/kernel.c $(IO) $(LDLIBS)

bin/part1: src/part1.c src/kernel.c src/knn.h $(IO)
> @mkdir -p bin
> $(CC) $(CFLAGS) -o $@ src/part1.c src/kernel.c $(IO) $(LDLIBS)

bin/part2: src/part2.c src/kernel.c src/knn.h $(IO)
> @mkdir -p bin
> $(CC) $(CFLAGS) -o $@ src/part2.c src/kernel.c $(IO) $(LDLIBS)

bin/part3: src/part3.c src/kernel.c src/knn.h $(IO)
> @mkdir -p bin
> $(CC) $(CFLAGS) -o $@ src/part3.c src/kernel.c $(IO) $(LDLIBS)

bin/compare: src/compare.c
> @mkdir -p bin
> $(CC) $(CFLAGS) -o $@ src/compare.c $(LDLIBS)

clean:
> rm -rf bin
.PHONY: all clean
