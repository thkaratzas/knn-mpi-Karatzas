/* part2.c -- all-kNN with symmetry, the simple way. Each block pair is
 * computed once and updates the lists of both sides; every process keeps
 * lists for all n points, only data travel, and a custom reduction merges
 * the lists at the end.
 *   srun ./bin/part2 <mnist|sift1m|gist1m|personal> [out.mat|-] [n]
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>
#include "knnio.h"
#include "knn.h"

#define AEM 10514

typedef struct {
    double  d[K];
    int64_t i[K];
} list_t;

static int64_t share_first(int64_t n, int r, int p) { return n * r / p; }
static int64_t share_size(int64_t n, int r, int p)  { return n * (r + 1) / p - n * r / p; }

/* the reduction: merge two sorted lists of K, keep the best K */
static void merge_lists(void *in, void *inout, int *len, MPI_Datatype *type)
{
    list_t *a = in, *b = inout;
    for (int t = 0; t < *len; t++) {
        list_t r;
        int x = 0, y = 0;
        for (int s = 0; s < K; s++) {
            if (a[t].d[x] <= b[t].d[y]) {
                r.d[s] = a[t].d[x];
                r.i[s] = a[t].i[x];
                x++;
            } else {
                r.d[s] = b[t].d[y];
                r.i[s] = b[t].i[y];
                y++;
            }
        }
        b[t] = r;
    }
}

int main(int argc, char **argv)
{
    int provided, rank, p;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    if (argc < 2) {
        if (rank == 0)
            fprintf(stderr, "usage: %s data [out.mat|-] [n]\n", argv[0]);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    const char *data = argv[1];
    const char *out  = (argc > 2 && strcmp(argv[2], "-") != 0) ? argv[2] : NULL;

    /* 1. read only this process's points */
    int64_t n, d, first, m;
    double *X;
    if (strcmp(data, "personal") == 0) {
        n = (argc > 3) ? atoll(argv[3]) : (1 << 19);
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

    /* 2. buffers; the lists are for all n points */
    int64_t mmax = (n + p - 1) / p;
    double  *cur  = malloc(sizeof(double) * mmax * d);
    double  *next = malloc(sizeof(double) * mmax * d);
    double  *qn   = malloc(sizeof(double) * m);
    double  *cn   = malloc(sizeof(double) * mmax);
    double  *G    = malloc(sizeof(double) * TQ * TC);
    double  *bd   = malloc(sizeof(double) * n * K);
    int64_t *bi   = malloc(sizeof(int64_t) * n * K);

    memcpy(cur, X, sizeof(double) * m * d);
    sq_norms(X, m, d, qn);
    knn_init(n, bd, bi);

    int right = (rank + 1) % p;
    int left  = (rank - 1 + p) % p;
    int S = p / 2;                               /* ring steps */

    /* 3. the ring: the own block, then S blocks */
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();

    for (int s = 0; s <= S; s++) {
        int owner = (rank - s + p) % p;          /* whose points are in cur */
        int64_t cfirst = share_first(n, owner, p);
        int64_t mc     = share_size(n, owner, p);
        int comm_now = s < S;
        MPI_Request req[2];

        if (comm_now) {                          /* post early */
            int64_t mnext = share_size(n, (owner - 1 + p) % p, p);
            MPI_Irecv(next, (int)(mnext * d), MPI_DOUBLE, left,  0, MPI_COMM_WORLD, &req[0]);
            MPI_Isend(cur,  (int)(mc * d),    MPI_DOUBLE, right, 0, MPI_COMM_WORLD, &req[1]);
        }

        if (s == 0) {
            /* own points against own points: only the own lists */
            knn_block(X, qn, m, first, X, qn, m, first, d,
                      bd + first * K, bi + first * K, G);
        } else if (!(p % 2 == 0 && s == S && rank >= S)) {
            /* for even p, the pair at distance p/2 is done by the lower rank */
            sq_norms(cur, mc, d, cn);
            knn_block_sym(X, qn, m, first, cur, cn, mc, cfirst, d,
                          bd + first * K, bi + first * K,
                          bd + cfirst * K, bi + cfirst * K, G);
        }

        if (comm_now) {                          /* wait late */
            MPI_Status st[2];
            MPI_Waitall(2, req, st);
            double *tmp = cur;
            cur = next;
            next = tmp;
        }
    }

    /* 4. merge the lists of all processes at process 0 */
    list_t *L = malloc(sizeof(list_t) * n);
    for (int64_t t = 0; t < n; t++) {
        memcpy(L[t].d, bd + t * K, sizeof(double) * K);
        memcpy(L[t].i, bi + t * K, sizeof(int64_t) * K);
    }
    free(bd);
    free(bi);

    MPI_Datatype list_type;
    MPI_Type_contiguous(sizeof(list_t), MPI_BYTE, &list_type);
    MPI_Type_commit(&list_type);
    MPI_Op merge;
    MPI_Op_create(merge_lists, 1, &merge);

    list_t *R = (rank == 0) ? malloc(sizeof(list_t) * n) : NULL;
    MPI_Reduce(L, R, (int)n, list_type, merge, 0, MPI_COMM_WORLD);

    double mine = MPI_Wtime() - t0, total;
    MPI_Reduce(&mine, &total, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    /* 5. the times.csv line, and the output */
    if (rank == 0) {
        const char *job  = getenv("SLURM_JOB_ID");
        const char *step = getenv("SLURM_STEP_ID");
        const char *thr  = getenv("MPIR_CVAR_ASYNC_PROGRESS");
        printf("csv,%s,%s,%s,2,%d,%s,%.3f,both,%dx%d\n", job ? job : "-", step ? step : "-",
               data, p, thr ? thr : "0", total, TQ, TC);
        if (out) {
            double  *all_d = malloc(sizeof(double) * n * K);
            int64_t *all_i = malloc(sizeof(int64_t) * n * K);
            for (int64_t t = 0; t < n; t++)
                for (int s = 0; s < K; s++) {
                    all_d[t * K + s] = sqrt(R[t].d[s]);
                    all_i[t * K + s] = R[t].i[s];
                }
            if (write_knn(out, n, K, all_i, all_d) == 0)
                printf("wrote %s\n", out);
            free(all_d);
            free(all_i);
        }
        free(R);
    }

    MPI_Op_free(&merge);
    MPI_Type_free(&list_type);
    free(L); free(X); free(cur); free(next); free(qn); free(cn); free(G);
    MPI_Finalize();
    return 0;
}
