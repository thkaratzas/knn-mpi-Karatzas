#include <math.h>
#include <cblas.h>
#include "knn.h"

void sq_norms(const double *X, int64_t m, int64_t d, double *norm)
{
    for (int64_t i = 0; i < m; i++) {
        double s = 0;
        for (int64_t t = 0; t < d; t++)
            s += X[i * d + t] * X[i * d + t];
        norm[i] = s;
    }
}

void knn_init(int64_t m, double *bd, int64_t *bi)
{
    for (int64_t t = 0; t < m * K; t++) {
        bd[t] = INFINITY;
        bi[t] = -1;
    }
}

/* put (dist, j) into the sorted list bd/bi of length K, if it belongs there */
static void insert(double *bd, int64_t *bi, double dist, int64_t j)
{
    if (dist >= bd[K - 1])
        return;
    int s = K - 1;
    while (s > 0 && bd[s - 1] > dist) {
        bd[s] = bd[s - 1];
        bi[s] = bi[s - 1];
        s--;
    }
    bd[s] = dist;
    bi[s] = j;
}

void knn_block(const double *Q, const double *qn, int64_t mq, int64_t qfirst,
               const double *C, const double *cn, int64_t mc, int64_t cfirst,
               int64_t d, double *bd, int64_t *bi, double *G)
{
    for (int64_t a0 = 0; a0 < mq; a0 += TQ) {
        int64_t tq = (mq - a0 < TQ) ? mq - a0 : TQ;

        for (int64_t b0 = 0; b0 < mc; b0 += TC) {
            int64_t tc = (mc - b0 < TC) ? mc - b0 : TC;

            /* G (tc x tq) = C_tile^T * Q_tile: column a holds q_a . c_b for all b */
            cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans,
                        tc, tq, d, 1.0, C + b0 * d, d, Q + a0 * d, d,
                        0.0, G, tc);

            for (int64_t a = 0; a < tq; a++) {
                int64_t i = qfirst + a0 + a;
                double *g = G + a * tc;

                for (int64_t b = 0; b < tc; b++) {
                    int64_t j = cfirst + b0 + b;
                    if (j == i)
                        continue;
                    double dist = qn[a0 + a] + cn[b0 + b] - 2.0 * g[b];
                    if (dist < 0)
                        dist = 0;          /* rounding */
                    insert(bd + (a0 + a) * K, bi + (a0 + a) * K, dist, j);
                }
            }
        }
    }
}
void knn_block_sym(const double *Q, const double *qn, int64_t mq, int64_t qfirst,
                   const double *C, const double *cn, int64_t mc, int64_t cfirst,
                   int64_t d, double *qd, int64_t *qi, double *cd, int64_t *ci,
                   double *G)
{
    for (int64_t a0 = 0; a0 < mq; a0 += TQ) {
        int64_t tq = (mq - a0 < TQ) ? mq - a0 : TQ;

        for (int64_t b0 = 0; b0 < mc; b0 += TC) {
            int64_t tc = (mc - b0 < TC) ? mc - b0 : TC;

            cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans,
                        tc, tq, d, 1.0, C + b0 * d, d, Q + a0 * d, d,
                        0.0, G, tc);

            for (int64_t a = 0; a < tq; a++) {
                int64_t i = qfirst + a0 + a;
                double *g = G + a * tc;

                for (int64_t b = 0; b < tc; b++) {
                    int64_t j = cfirst + b0 + b;
                    double dist = qn[a0 + a] + cn[b0 + b] - 2.0 * g[b];
                    if (dist < 0)
                        dist = 0;
                    insert(qd + (a0 + a) * K, qi + (a0 + a) * K, dist, j);   /* j for i */
                    insert(cd + (b0 + b) * K, ci + (b0 + b) * K, dist, i);   /* i for j */
                }
            }
        }
    }
}
