#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>
#include "knnio.h"
#include "knn.h"

/* best K of every point by the plain double loop, no BLAS */
static void naive(const double *X, int64_t m, int64_t d, double *bd, int64_t *bi)
{
    knn_init(m, bd, bi);
    for (int64_t i = 0; i < m; i++) {
        double *L = bd + i * K;
        int64_t *I = bi + i * K;

        for (int64_t j = 0; j < m; j++) {
            if (j == i)
                continue;
            double s = 0;
            for (int64_t t = 0; t < d; t++) {
                double e = X[i * d + t] - X[j * d + t];
                s += e * e;
            }
            if (s >= L[K - 1])
                continue;
            int p = K - 1;
            while (p > 0 && L[p - 1] > s) {
                L[p] = L[p - 1];
                I[p] = I[p - 1];
                p--;
            }
            L[p] = s;
            I[p] = j;
        }
    }
}

static void check(const char *name, const double *X, int64_t m, int64_t d)
{
    double  *bd   = malloc(sizeof(double) * m * K);
    int64_t *bi   = malloc(sizeof(int64_t) * m * K);
    double  *nd   = malloc(sizeof(double) * m * K);
    int64_t *ni   = malloc(sizeof(int64_t) * m * K);
    double  *norm = malloc(sizeof(double) * m);
    double  *G    = malloc(sizeof(double) * TQ * TC);

    /* the kernel, with the candidates in two blocks */
    int64_t cut = 1234;
    sq_norms(X, m, d, norm);
    knn_init(m, bd, bi);
    knn_block(X, norm, m, 0, X, norm, cut, 0, d, bd, bi, G);
    knn_block(X, norm, m, 0, X + cut * d, norm + cut, m - cut, cut, d, bd, bi, G);

    naive(X, m, d, nd, ni);

    double maxrel = 0;
    int64_t diff = 0;
    for (int64_t t = 0; t < m * K; t++) {
        double a = sqrt(bd[t]), b = sqrt(nd[t]);
        if (b > 0 && fabs(a - b) / b > maxrel)
            maxrel = fabs(a - b) / b;
        if (bi[t] != ni[t])
            diff++;
    }
    printf("%-8s m = %lld, d = %lld: max relative distance error %.2e, "
           "different indices %lld of %lld\n",
           name, (long long)m, (long long)d, maxrel, (long long)diff, (long long)(m * K));

    free(bd); free(bi); free(nd); free(ni); free(norm); free(G);
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int64_t n, d, first, m;
    double *X;

    /* mnist: the share of process 0 of 20, i.e. 3500 points, d = 784 */
    if (read_share("/mnt/apps/share/pds-data/mnist.mat", 0, 20, &n, &d, &first, &m, &X))
        MPI_Abort(MPI_COMM_WORLD, 1);
    check("mnist", X, m, d);
    free(X);

    /* personal: the first 3000 points, d = 64 */
    X = personal_share(10514, 1 << 19, 64, 0, 3000);
    check("personal", X, 3000, 64);
    free(X);

    MPI_Finalize();
    return 0;
}
