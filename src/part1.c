/* part1.c -- all-kNN on a ring. Each process keeps its own points as the
 * queries; the blocks of all processes pass around the ring, and the next
 * block is received while the current one is computed.
 *   srun ./bin/part1 <mnist|sift1m|gist1m|personal> <both|compute|comm> [out.mat|-] [n]
 * mode: both = normal, compute = no messages, comm = no computation.
 * n: only for personal, a smaller set for tests (default 2^19).
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>
#include "knnio.h"
#include "knn.h"

#define AEM 10514

/* the points of process r, as in the starter */
static int64_t share_first(int64_t n, int r, int p) { return n * r / p; }
static int64_t share_size(int64_t n, int r, int p)  { return n * (r + 1) / p - n * r / p; }

int main(int argc, char **argv)
{
    int provided, rank, p;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    if (argc < 3) {
        if (rank == 0)
            fprintf(stderr, "usage: %s data both|compute|comm [out.mat|-] [n]\n", argv[0]);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    const char *data = argv[1];
    const char *mode = argv[2];
    const char *out  = (argc > 3 && strcmp(argv[3], "-") != 0) ? argv[3] : NULL;
    int do_comp = strcmp(mode, "comm") != 0;
    int do_comm = strcmp(mode, "compute") != 0;

    /* 1. read only this process's points */
    int64_t n, d, first, m;
    double *X;
    if (strcmp(data, "personal") == 0) {
        n = (argc > 4) ? atoll(argv[4]) : (1 << 19);
        d = 64;
        first = share_first(n, rank, p);
        m = share_size(n, rank, p);
        X = personal_share(AEM, n, d, first, m);
    } else {
        char file[256];
        snprintf(file, sizeof file, "/mnt/apps/share/pds-data/%s.mat", data);
        if (read_share(file, rank, p, &n, &d, &first, &m, &X))
            MPI_Abort(MPI_COMM_WORLD, 2);
    }

    /* 2. buffers: cur is being computed, next is being received */
    int64_t mmax = (n + p - 1) / p;
    double  *cur  = malloc(sizeof(double) * mmax * d);
    double  *next = malloc(sizeof(double) * mmax * d);
    double  *qn   = malloc(sizeof(double) * m);
    double  *cn   = malloc(sizeof(double) * mmax);
    double  *G    = malloc(sizeof(double) * TQ * TC);
    double  *bd   = malloc(sizeof(double) * m * K);
    int64_t *bi   = malloc(sizeof(int64_t) * m * K);

    memcpy(cur, X, sizeof(double) * m * d);
    sq_norms(X, m, d, qn);
    knn_init(m, bd, bi);

    int right = (rank + 1) % p;
    int left  = (rank - 1 + p) % p;

    /* 3. the ring: p steps */
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();

    for (int s = 0; s < p; s++) {
        int owner = (rank - s + p) % p;          /* whose points are in cur */
        int64_t cfirst = share_first(n, owner, p);
        int64_t mc     = share_size(n, owner, p);
        int comm_now = do_comm && s < p - 1;
        MPI_Request req[2];

        if (comm_now) {                          /* post early */
            int64_t mnext = share_size(n, (owner - 1 + p) % p, p);
            MPI_Irecv(next, (int)(mnext * d), MPI_DOUBLE, left,  0, MPI_COMM_WORLD, &req[0]);
            MPI_Isend(cur,  (int)(mc * d),    MPI_DOUBLE, right, 0, MPI_COMM_WORLD, &req[1]);
        }
        if (do_comp) {
            sq_norms(cur, mc, d, cn);
            knn_block(X, qn, m, first, cur, cn, mc, cfirst, d, bd, bi, G);
        }
        if (comm_now) {                          /* wait late */
            MPI_Status st[2];
            MPI_Waitall(2, req, st); 
            double *tmp = cur;
            cur = next;
            next = tmp;
        }
    }

    /* 4. all lists to process 0 */
    int *count = NULL, *displ = NULL;
    double *all_d = NULL;
    int64_t *all_i = NULL;
    if (rank == 0) {
        count = malloc(sizeof(int) * p);
        displ = malloc(sizeof(int) * p);
        for (int r = 0; r < p; r++) {
            count[r] = (int)(share_size(n, r, p) * K);
            displ[r] = (int)(share_first(n, r, p) * K);
        }
        all_d = malloc(sizeof(double) * n * K);
        all_i = malloc(sizeof(int64_t) * n * K);
    }
    MPI_Gatherv(bd, (int)(m * K), MPI_DOUBLE,  all_d, count, displ, MPI_DOUBLE,  0, MPI_COMM_WORLD);
    MPI_Gatherv(bi, (int)(m * K), MPI_INT64_T, all_i, count, displ, MPI_INT64_T, 0, MPI_COMM_WORLD);

    double mine = MPI_Wtime() - t0, total;
    MPI_Reduce(&mine, &total, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    /* 5. the times.csv line, and the output */
    if (rank == 0) {
        const char *job  = getenv("SLURM_JOB_ID");
        const char *step = getenv("SLURM_STEP_ID");
        const char *thr  = getenv("MPIR_CVAR_ASYNC_PROGRESS");
        printf("csv,%s,%s,%s,1,%d,%s,%.3f,%s,%dx%d\n", job ? job : "-", step ? step : "-",
               data, p, thr ? thr : "0", total, mode, TQ, TC);
        if (provided < MPI_THREAD_MULTIPLE)
            printf("note: MPI gave thread level %d\n", provided);
        if (out && do_comp && do_comm) {
            for (int64_t t = 0; t < n * K; t++)
                all_d[t] = sqrt(all_d[t]);
            if (write_knn(out, n, K, all_i, all_d) == 0)
                printf("wrote %s\n", out);
        }
        free(count); free(displ); free(all_d); free(all_i);
    }

    free(X); free(cur); free(next); free(qn); free(cn); free(G); free(bd); free(bi);
    MPI_Finalize();
    return 0;
}
