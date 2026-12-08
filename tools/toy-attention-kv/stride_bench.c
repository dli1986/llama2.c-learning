// GEMV y = W x with Llama-3 Wk shape (out 1024, in 4096): layout vs loop order.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#define N 4096 // in
#define D 1024 // out
#define L 8    // 8 distinct matrices = 128 MiB, larger than L3, like streaming layers in decode

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

// [out, in], inner loop over in: run.c's matmul
static void dot_rows(float *y, const float *x, const float *w) {
    for (int i = 0; i < D; i++) { float v = 0.f; for (int j = 0; j < N; j++) v += w[(size_t)i * N + j] * x[j]; y[i] = v; }
}
// [in, out], same loop order: consecutive reads are D floats apart
static void strided(float *y, const float *x, const float *w) {
    for (int i = 0; i < D; i++) { float v = 0.f; for (int j = 0; j < N; j++) v += w[(size_t)j * D + i] * x[j]; y[i] = v; }
}
// [in, out], loops swapped: contiguous again, no reduction chain
static void axpy(float *y, const float *x, const float *w) {
    for (int i = 0; i < D; i++) y[i] = 0.f;
    for (int j = 0; j < N; j++) { const float xj = x[j], *r = w + (size_t)j * D; for (int i = 0; i < D; i++) y[i] += r[i] * xj; }
}

int main(void) {
    float *w = aligned_alloc(64, (size_t)L * N * D * sizeof(float)), *wt = aligned_alloc(64, (size_t)N * D * sizeof(float));
    float *x = aligned_alloc(64, N * sizeof(float)), *y = aligned_alloc(64, D * sizeof(float)), *ref = aligned_alloc(64, D * sizeof(float));
    srand(1);
    for (size_t k = 0; k < (size_t)L * N * D; k++) w[k] = (float)rand() / RAND_MAX - 0.5f;
    for (int j = 0; j < N; j++) x[j] = (float)rand() / RAND_MAX - 0.5f;

    // correctness: the [in, out] variants on W^T must reproduce the [out, in] result
    for (int i = 0; i < D; i++) for (int j = 0; j < N; j++) wt[(size_t)j * D + i] = w[(size_t)i * N + j];
    dot_rows(ref, x, w);
    float e1 = 0, e2 = 0;
    strided(y, x, wt); for (int i = 0; i < D; i++) e1 = fmaxf(e1, fabsf(y[i] - ref[i]));
    axpy(y, x, wt);    for (int i = 0; i < D; i++) e2 = fmaxf(e2, fabsf(y[i] - ref[i]));
    printf("max |diff| vs run.c layout: strided %.2e, axpy %.2e\n", e1, e2);

    struct { const char *name; void (*f)(float *, const float *, const float *); int reps; } v[] = {
        {"[out,in] dot (run.c matmul)", dot_rows, 10}, {"[in,out] same loop (strided)", strided, 2}, {"[in,out] loops swapped (axpy)", axpy, 10}};
    for (int k = 0; k < 3; k++) {
        float sink = 0; double t0 = now();
        for (int r = 0; r < v[k].reps; r++) for (int l = 0; l < L; l++) { v[k].f(y, x, w + (size_t)l * N * D); sink += y[0]; }
        double dt = (now() - t0) / (v[k].reps * L);
        printf("%-31s %7.2f ms/matmul %6.1f GB/s  (sink %.1f)\n", v[k].name, dt * 1e3, (double)N * D * 4 / dt / 1e9, sink);
    }
    return 0;
}
