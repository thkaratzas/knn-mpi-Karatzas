/* compare.c -- compare two kNN outputs: distances and indices.
 *   ./bin/compare a.mat b.mat
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <matio.h>

/* variable `name` of a .mat file, as doubles; *count = number of elements */
static double *read_var(const char *file, const char *name, size_t *count)
{
    mat_t *mat = Mat_Open(file, MAT_ACC_RDONLY);
    if (!mat) {
        fprintf(stderr, "cannot open %s\n", file);
        exit(1);
    }
    matvar_t *v = Mat_VarRead(mat, name);
    if (!v) {
        fprintf(stderr, "%s: no variable %s\n", file, name);
        exit(1);
    }
    size_t c = v->dims[0] * v->dims[1];
    double *x = malloc(sizeof(double) * c);
    for (size_t t = 0; t < c; t++) {
        if (v->class_type == MAT_C_DOUBLE)
            x[t] = ((double *)v->data)[t];
        else if (v->class_type == MAT_C_INT64)
            x[t] = (double)((int64_t *)v->data)[t];
        else if (v->class_type == MAT_C_INT32)
            x[t] = (double)((int32_t *)v->data)[t];
        else {
            fprintf(stderr, "%s: unexpected type of %s\n", file, name);
            exit(1);
        }
    }
    *count = c;
    Mat_VarFree(v);
    Mat_Close(mat);
    return x;
}

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "usage: %s a.mat b.mat\n", argv[0]);
        return 1;
    }
    size_t ca, cb, ia, ib;
    double *da = read_var(argv[1], "dist", &ca);
    double *db = read_var(argv[2], "dist", &cb);
    double *xa = read_var(argv[1], "idx", &ia);
    double *xb = read_var(argv[2], "idx", &ib);
    if (ca != cb || ia != ib || ca != ia) {
        fprintf(stderr, "different sizes\n");
        return 1;
    }

    double maxrel = 0;
    size_t diff = 0;
    for (size_t t = 0; t < ca; t++) {
        if (db[t] > 0 && fabs(da[t] - db[t]) / db[t] > maxrel)
            maxrel = fabs(da[t] - db[t]) / db[t];
        if (xa[t] != xb[t])
            diff++;
    }
    printf("%zu neighbors: max relative distance difference %.2e, different indices %zu\n",
           ca, maxrel, diff);
    return 0;
}
