/* part3.c -- all-kNN with symmetry, where the results travel with the data.
 * Each process keeps its own points and their "home" lists, plus the block
 * in transit. A block's data run one step ahead; its lists follow one step
 * behind, so both messages are hidden behind computation. At the end every
 * block's lists go back to their owner and are merged with the home lists.
 *   srun ./bin/part3 <mnist|sift1m|gist1m|personal> [out.mat|-] [n]
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>
#include "knnio.h"
#include "knn.h"

#define AEM 10514

static int64_t share_first(int64_t n, int r, int p) { return n * r / p; }
static int64_t share_size(int64_t n, int r, int p)  { return n * (r + 1) / p - n * r / p; }

/* merge the sorted lists b into a, keeping the best K, for m points */
static void merge_into(double *ad, int64_t *ai, const double *bd, const int64_t *bi,
                       int64_t m)
{
    for (int64_t t = 0; t < m; t++) {
        double  rd[K];
        int64_t ri[K];
        int u = 0, v = 0;
        for (int s = 0; s < K; s++) {
            if (ad[t * K + u] <= bd[t * K + v]) {
                rd[s] = ad[t * K + u];
                ri[s] = ai[t * K + u];
                u++;
            } else {
                rd[s] = bd[t * K + v];
                ri[s] = bi[t * K + v];
                v++;
            }
        }
        memcpy(ad + t * K, rd, sizeof rd);
        memcpy(ai + t * K, ri, sizeof ri);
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

    /* 2. buffers */
    int64_t mmax = (n + p - 1) / p;
    double  *cur  = malloc(sizeof(double) * mmax * d);   /* block in transit */
    double  *next = malloc(sizeof(double) * mmax * d);   /* next block, arriving */
    double  *qn   = malloc(sizeof(double) * m);
    double  *cn   = malloc(sizeof(double) * mmax);
    double  *G    = malloc(sizeof(double) * TQ * TC);
    double  *hd   = malloc(sizeof(double) * m * K);      /* home lists */
    int64_t *hi   = malloc(sizeof(int64_t) * m * K);
    double  *td   = malloc(sizeof(double) * mmax * K);   /* this step's lists */
    int64_t *ti   = malloc(sizeof(int64_t) * mmax * K);
    double  *ld[2];                                      /* travelling lists, */
    int64_t *li[2];                                      /* two buffers       */
    for (int b = 0; b < 2; b++) {
        ld[b] = malloc(sizeof(double) * mmax * K);
        li[b] = malloc(sizeof(int64_t) * mmax * K);
    }
    MPI_Request lsend[2][2] = {{MPI_REQUEST_NULL, MPI_REQUEST_NULL},
                               {MPI_REQUEST_NULL, MPI_REQUEST_NULL}};

    memcpy(cur, X, sizeof(double) * m * d);
    sq_norms(X, m, d, qn);
    knn_init(m, hd, hi);

    int right = (rank + 1) % p;
    int left  = (rank - 1 + p) % p;
    int S = p / 2;
    MPI_Status st[2];

    /* 3. the ring: the own block, then S blocks */
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();

    for (int s = 0; s <= S; s++) {
        int owner = (rank - s + p) % p;          /* whose points are in cur */
        int64_t cfirst = share_first(n, owner, p);
        int64_t mc     = share_size(n, owner, p);
        int b = s % 2;                           /* list buffer of this step */
        MPI_Request dreq[2], lreq[2];

        /* post early: the next block's data, and this block's lists */
        if (s < S) {
            int64_t mnext = share_size(n, (owner - 1 + p) % p, p);
            MPI_Irecv(next, (int)(mnext * d), MPI_DOUBLE, left,  0, MPI_COMM_WORLD, &dreq[0]);
            MPI_Isend(cur,  (int)(mc * d),    MPI_DOUBLE, right, 0, MPI_COMM_WORLD, &dreq[1]);
        }
        if (s >= 1)
            MPI_Waitall(2, lsend[b], st);        /* buffer b was sent 2 steps ago */
        if (s >= 2) {
            MPI_Irecv(ld[b], (int)(mc * K), MPI_DOUBLE,  left, 1, MPI_COMM_WORLD, &lreq[0]);
            MPI_Irecv(li[b], (int)(mc * K), MPI_INT64_T, left, 2, MPI_COMM_WORLD, &lreq[1]);
        }

        if (s == 0) {
            /* own points against own points */
            knn_block(X, qn, m, first, X, qn, m, first, d, hd, hi, G);
        } else {
            knn_init(mc, td, ti);
            /* for even p, the pair at distance p/2 is done by the lower rank */
            if (!(p % 2 == 0 && s == S && rank >= S)) {
                sq_norms(cur, mc, d, cn);
                knn_block_sym(X, qn, m, first, cur, cn, mc, cfirst, d,
                              hd, hi, td, ti, G);
            }

            /* this block's lists so far: from the left, or empty at step 1 */
            if (s >= 2) {
                MPI_Waitall(2, lreq, st);
                merge_into(ld[b], li[b], td, ti, mc);
            } else {
                memcpy(ld[b], td, sizeof(double) * mc * K);
                memcpy(li[b], ti, sizeof(int64_t) * mc * K);
            }

            /* pass them on; after the last step, back to their owner */
            int dest = (s < S) ? right : owner;
            int tag  = (s < S) ? 1 : 3;
            MPI_Isend(ld[b], (int)(mc * K), MPI_DOUBLE,  dest, tag,     MPI_COMM_WORLD, &lsend[b][0]);
            MPI_Isend(li[b], (int)(mc * K), MPI_INT64_T, dest, tag + 1, MPI_COMM_WORLD, &lsend[b][1]);
        }

        if (s < S) {                             /* wait late */
            MPI_Waitall(2, dreq, st);
            double *tmp = cur;
            cur = next;
            next = tmp;
        }
    }

    /* 4. my own block's travelling lists come back from rank + S */
    if (S > 0) {
        int from = (rank + S) % p;
        MPI_Recv(td, (int)(m * K), MPI_DOUBLE,  from, 3, MPI_COMM_WORLD, &st[0]);
        MPI_Recv(ti, (int)(m * K), MPI_INT64_T, from, 4, MPI_COMM_WORLD, &st[0]);
        merge_into(hd, hi, td, ti, m);
    }
    MPI_Waitall(2, lsend[0], st);
    MPI_Waitall(2, lsend[1], st);

    /* 5. all lists to process 0 */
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
    MPI_Gatherv(hd, (int)(m * K), MPI_DOUBLE,  all_d, count, displ, MPI_DOUBLE,  0, MPI_COMM_WORLD);
    MPI_Gatherv(hi, (int)(m * K), MPI_INT64_T, all_i, count, displ, MPI_INT64_T, 0, MPI_COMM_WORLD);

    double mine = MPI_Wtime() - t0, total;
    MPI_Reduce(&mine, &total, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    /* 6. the times.csv line, and the output */
    if (rank == 0) {
        const char *job  = getenv("SLURM_JOB_ID");
        const char *step = getenv("SLURM_STEP_ID");
        const char *thr  = getenv("MPIR_CVAR_ASYNC_PROGRESS");
        printf("csv,%s,%s,%s,3,%d,%s,%.3f,both,%dx%d\n", job ? job : "-", step ? step : "-",
               data, p, thr ? thr : "0", total, TQ, TC);
        if (out) {
            for (int64_t t = 0; t < n * K; t++)
                all_d[t] = sqrt(all_d[t]);
            if (write_knn(out, n, K, all_i, all_d) == 0)
                printf("wrote %s\n", out);
        }
        free(count); free(displ); free(all_d); free(all_i);
    }

    for (int b = 0; b < 2; b++) {
        free(ld[b]);
        free(li[b]);
    }
    free(X); free(cur); free(next); free(qn); free(cn); free(G);
    free(hd); free(hi); free(td); free(ti);
    MPI_Finalize();
    return 0;
}
