#ifndef KNN_H
#define KNN_H
#include <stdint.h>

#define K  10      /* neighbors per point */
#ifndef TQ
#define TQ 256     /* tile: queries   (or -DTQ=... when compiling) */
#endif
#ifndef TC
#define TC 1024    /* tile: candidates (or -DTC=... when compiling) */
#endif

/* squared norm of each of the m points of X (d x m, point i at X[i*d]) */
void sq_norms(const double *X, int64_t m, int64_t d, double *norm);

/* empty best-k lists for m points: distance +inf, index -1 */
void knn_init(int64_t m, double *bd, int64_t *bi);

/* Update the best-k lists of the mq queries Q (global indices qfirst..)
 * with the mc candidates C (global indices cfirst..). Distances are squared.
 * G is a work array of TQ*TC doubles. */
void knn_block(const double *Q, const double *qn, int64_t mq, int64_t qfirst,
               const double *C, const double *cn, int64_t mc, int64_t cfirst,
               int64_t d, double *bd, int64_t *bi, double *G);

/* Like knn_block, for two different blocks, and each distance is used twice:
 * candidate j goes to the list of query i (qd, qi: the mq query lists), and
 * query i goes to the list of candidate j (cd, ci: the mc candidate lists). */
void knn_block_sym(const double *Q, const double *qn, int64_t mq, int64_t qfirst,
                   const double *C, const double *cn, int64_t mc, int64_t cfirst,
                   int64_t d, double *qd, int64_t *qi, double *cd, int64_t *ci,
                   double *G);

#endif
