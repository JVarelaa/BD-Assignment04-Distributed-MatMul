/*
 * Assignment 4: distributed matrix multiplication C = A * B with MPI (message passing).
 *
 * Partitioning (1-D row blocks):
 *   - rank 0 holds the full inputs A and B (read from the shared .bin files) and
 *     collects the full result C;
 *   - A is split into P contiguous row blocks (n / P rows each, the first n % P ranks get
 *     one row more) and sent with MPI_Scatterv; rank r receives rows [r0, r1);
 *   - B is replicated on every rank with MPI_Bcast;
 *   - every rank computes its row block C[r0:r1, :] with the tile kernel of Assignment 3
 *     (64 x 64 tiles, i-k-j inside, k blocks in increasing order), single-threaded;
 *   - the row blocks of C are collected on rank 0 with MPI_Gatherv.
 * The k order of every C[i][j] is the same as in the Assignment 3 seq/par versions,
 * so the result is bitwise identical to them for every P.
 *
 * Usage:
 *   mpiexec -n P matmul4_mpi <n> <A.bin> <B.bin> <warmup> <reps> [C_out.bin]
 *   mpiexec -n P matmul4_mpi --selftest
 *   mpiexec -n P matmul4_mpi --startup          (MPI_Init + MPI_Finalize only)
 *
 * Timed region of one multiplication (MPI_Wtime on rank 0), after an MPI_Barrier, with
 * A and B already in rank 0's memory and all processes started:
 *   distribute  MPI_Scatterv(A) + MPI_Bcast(B), then MPI_Barrier
 *   compute     local kernel on every rank (zeroing of the local C included), then MPI_Barrier
 *   collect     MPI_Gatherv(C) to rank 0
 *   total       distribute + compute + collect (the barriers make the phases sequential,
 *               so the three phases do not overlap and add up to total)
 * The compute phase on rank 0 includes waiting for the slowest rank; every rank also
 * reports its own kernel time (comp_min / comp_max over ranks).
 *
 * Output (rank 0, stdout, CSV, no header):
 *   mpi,<n>,<P>,<phase>,<rep>,<total_s>,<distribute_s>,<compute_s>,<collect_s>,<comp_min_s>,<comp_max_s>,<checksum>
 *   meta,<n>,<P>,<hwm_rank0_kb>,<hwm_worker_max_kb>,<hwm_sum_kb>,<bytes_moved_per_mult>,<cpus>
 * Memory: peak RSS (VmHWM) of each process over its whole life (inputs included).
 */
#define _GNU_SOURCE
#include <mpi.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef BS
#define BS 64
#endif

static void *xmalloc(size_t bytes)
{
    void *p = malloc(bytes ? bytes : 1);
    if (!p) { fprintf(stderr, "out of memory (%zu bytes)\n", bytes); MPI_Abort(MPI_COMM_WORLD, 3); }
    return p;
}

/* Tile kernel of Assignment 3 (c/matmul3.c), applied to a block of `rows` rows of A and C.
 * The tile C[ii..ie) x [jj..je) is zeroed, then A[i][k] * B[k][j] is added over the k blocks
 * in increasing order (i-k-j inside each block). */
static void mm_rows(const double *A, const double *B, double *C, int rows, int n)
{
    for (int ii = 0; ii < rows; ii += BS) {
        const int ie = ii + BS < rows ? ii + BS : rows;
        for (int jj = 0; jj < n; jj += BS) {
            const int je = jj + BS < n ? jj + BS : n;
            for (int i = ii; i < ie; i++)
                memset(C + (size_t)i * n + jj, 0, (size_t)(je - jj) * sizeof(double));
            for (int kk = 0; kk < n; kk += BS) {
                const int ke = kk + BS < n ? kk + BS : n;
                for (int i = ii; i < ie; i++) {
                    double *c = C + (size_t)i * n;
                    for (int k = kk; k < ke; k++) {
                        const double a = A[(size_t)i * n + k];
                        const double *b = B + (size_t)k * n;
                        for (int j = jj; j < je; j++)
                            c[j] += a * b[j];
                    }
                }
            }
        }
    }
}

typedef struct {
    int rank, size, n, rows;
    int *counts, *displs;        /* in elements (rows * n), for Scatterv / Gatherv */
    double *Aloc, *Cloc, *Bw;    /* local row blocks; Bw = B on workers (rank 0 uses its own B) */
} Dist;

static void dist_init(Dist *d, int n)
{
    MPI_Comm_rank(MPI_COMM_WORLD, &d->rank);
    MPI_Comm_size(MPI_COMM_WORLD, &d->size);
    d->n = n;
    d->counts = xmalloc(sizeof(int) * d->size);
    d->displs = xmalloc(sizeof(int) * d->size);
    for (int r = 0, off = 0; r < d->size; r++) {
        const int rows = n / d->size + (r < n % d->size);
        d->counts[r] = rows * n;
        d->displs[r] = off;
        off += rows * n;
    }
    d->rows = d->counts[d->rank] / n;
    d->Aloc = xmalloc((size_t)d->rows * n * sizeof(double));
    d->Cloc = xmalloc((size_t)d->rows * n * sizeof(double));
    d->Bw = d->rank ? xmalloc((size_t)n * n * sizeof(double)) : NULL;
    memset(d->Aloc, 0, (size_t)d->rows * n * sizeof(double));     /* touch pages before timing */
    memset(d->Cloc, 0, (size_t)d->rows * n * sizeof(double));
    if (d->Bw) memset(d->Bw, 0, (size_t)n * n * sizeof(double));
}

static void dist_free(Dist *d)
{
    free(d->counts); free(d->displs); free(d->Aloc); free(d->Cloc); free(d->Bw);
}

/* One distributed multiplication. A, B, C are only used on rank 0. t[] = {distribute,
 * compute, collect, total} on rank 0; *tloc = this rank's own kernel time. */
static void multiply(Dist *d, const double *A, double *B, double *C, double t[4], double *tloc)
{
    const int n = d->n;
    double *Bl = d->rank ? d->Bw : B;
    MPI_Barrier(MPI_COMM_WORLD);
    const double t0 = MPI_Wtime();
    MPI_Scatterv(A, d->counts, d->displs, MPI_DOUBLE, d->Aloc, d->counts[d->rank], MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(Bl, n * n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);
    const double t1 = MPI_Wtime();
    mm_rows(d->Aloc, Bl, d->Cloc, d->rows, n);
    *tloc = MPI_Wtime() - t1;
    MPI_Barrier(MPI_COMM_WORLD);
    const double t2 = MPI_Wtime();
    MPI_Gatherv(d->Cloc, d->counts[d->rank], MPI_DOUBLE, C, d->counts, d->displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    const double t3 = MPI_Wtime();
    t[0] = t1 - t0; t[1] = t2 - t1; t[2] = t3 - t2; t[3] = t3 - t0;
}

/* ------------------------------ helpers / I/O ------------------------------ */

static double checksum(const double *C, int n)
{
    double s = 0.0;
    for (size_t i = 0; i < (size_t)n * n; i++) s += C[i];
    return s;
}

static double *read_matrix(const char *path, int n)
{
    double *m = xmalloc((size_t)n * n * sizeof(double));
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); MPI_Abort(MPI_COMM_WORLD, 2); }
    size_t count = (size_t)n * n;
    if (fread(m, sizeof(double), count, f) != count) {
        fprintf(stderr, "%s: expected %zu doubles\n", path, count);
        MPI_Abort(MPI_COMM_WORLD, 2);
    }
    fclose(f);
    return m;
}

static long read_hwm_kb(void)
{
    FILE *f = fopen("/proc/self/status", "r");
    char line[256];
    long kb = -1;
    while (f && fgets(line, sizeof line, f))
        if (sscanf(line, "VmHWM: %ld kB", &kb) == 1) break;
    if (f) fclose(f);
    return kb;
}

/* -------------------------------- self tests -------------------------------- */

/* Run one product on all ranks; rank 0 compares with the expected result (bitwise). */
static int check(const char *name, const double *A, double *B, const double *want, int n)
{
    Dist d;
    double t[4], tl;
    dist_init(&d, n);
    double *C = d.rank ? NULL : xmalloc((size_t)n * n * sizeof(double));
    if (C) for (int i = 0; i < n * n; i++) C[i] = 1e300;     /* stale values must be overwritten */
    multiply(&d, A, B, C, t, &tl);
    int fail = 0;
    if (d.rank == 0) {
        for (int i = 0; i < n * n && !fail; i++)
            if (C[i] != want[i]) {
                printf("FAIL P=%-2d %s: element %d got %.17g want %.17g\n", d.size, name, i, C[i], want[i]);
                fail = 1;
            }
        if (!fail) printf("PASS P=%-2d %s\n", d.size, name);
    }
    free(C);
    dist_free(&d);
    return fail;
}

static int selftest(void)
{
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    double A2[] = {1, 2, 3, 4}, B2[] = {5, 6, 7, 8}, R2[] = {19, 22, 43, 50};
    double A3[] = {1, -2, 0.5, 0, 3, -1, 4, 1, 2};
    double B3[] = {2, 0, 1, -1, 1, 0, 0.5, 2, -3};
    double R3[] = {4.25, -1, -0.5, -3.5, 1, 3, 8, 5, -2};
    double I3[] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, Z3[9] = {0};

    /* random 200 x 200 (not a multiple of BS or of P): reference = plain i-j-k loop, same k order */
    const int nr = 200;
    double *Ar = xmalloc(sizeof(double) * nr * nr), *Br = xmalloc(sizeof(double) * nr * nr);
    double *Rr = xmalloc(sizeof(double) * nr * nr);
    srand(12345);
    for (int i = 0; i < nr * nr; i++) {
        Ar[i] = 2.0 * rand() / RAND_MAX - 1.0;
        Br[i] = 2.0 * rand() / RAND_MAX - 1.0;
    }
    for (int i = 0; i < nr; i++)
        for (int j = 0; j < nr; j++) {
            double s = 0.0;
            for (int k = 0; k < nr; k++) s += Ar[i * nr + k] * Br[k * nr + j];
            Rr[i * nr + j] = s;
        }
    int fails = 0;
    fails += check("2x2 known product", A2, B2, R2, 2);
    fails += check("3x3 known product", A3, B3, R3, 3);
    fails += check("A * I = A", A3, I3, A3, 3);
    fails += check("I * A = A", I3, A3, A3, 3);
    fails += check("A * 0 = 0", A3, Z3, Z3, 3);
    fails += check("0 * B = 0", Z3, B3, Z3, 3);
    fails += check("200x200 random == ijk (bitwise)", Ar, Br, Rr, nr);
    free(Ar); free(Br); free(Rr);
    if (rank == 0) printf(fails ? "SELFTEST FAILED (%d)\n" : "SELFTEST OK\n", fails);
    return fails ? 1 : 0;
}

/* ----------------------------------- main ----------------------------------- */

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (argc == 2 && strcmp(argv[1], "--startup") == 0) { MPI_Finalize(); return 0; }
    if (argc == 2 && strcmp(argv[1], "--selftest") == 0) {
        int fails = selftest();
        MPI_Finalize();
        return fails;
    }
    if (argc < 6) {
        if (rank == 0)
            fprintf(stderr, "usage: mpiexec -n P %s <n> <A.bin> <B.bin> <warmup> <reps> [C_out.bin]\n"
                            "       mpiexec -n P %s --selftest | --startup\n", argv[0], argv[0]);
        MPI_Finalize();
        return 1;
    }
    const int n = atoi(argv[1]), warmup = atoi(argv[4]), reps = atoi(argv[5]);
    const char *out = argc >= 7 ? argv[6] : NULL;

    double *A = NULL, *B = NULL, *C = NULL;
    if (rank == 0) {
        A = read_matrix(argv[2], n);
        B = read_matrix(argv[3], n);
        C = xmalloc((size_t)n * n * sizeof(double));
        memset(C, 0, (size_t)n * n * sizeof(double));          /* touch pages before timing */
    }
    Dist d;
    dist_init(&d, n);
    double *tl_all = rank == 0 ? xmalloc(sizeof(double) * size) : NULL;
    for (int r = 0; r < warmup + reps; r++) {
        double t[4], tl;
        multiply(&d, A, B, C, t, &tl);
        MPI_Gather(&tl, 1, MPI_DOUBLE, tl_all, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);   /* outside the timer */
        if (rank == 0) {
            double mn = tl_all[0], mx = tl_all[0];
            for (int i = 1; i < size; i++) {
                if (tl_all[i] < mn) mn = tl_all[i];
                if (tl_all[i] > mx) mx = tl_all[i];
            }
            const int measured = r >= warmup;
            printf("mpi,%d,%d,%s,%d,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.17g\n", n, size,
                   measured ? "measured" : "warmup", measured ? r - warmup : r,
                   t[3], t[0], t[1], t[2], mn, mx, checksum(C, n));
            fflush(stdout);
        }
    }
    /* memory and placement of every rank, collected after the timed runs */
    long hwm = read_hwm_kb(), *hwm_all = rank == 0 ? xmalloc(sizeof(long) * size) : NULL;
    int cpu = sched_getcpu(), *cpu_all = rank == 0 ? xmalloc(sizeof(int) * size) : NULL;
    MPI_Gather(&hwm, 1, MPI_LONG, hwm_all, 1, MPI_LONG, 0, MPI_COMM_WORLD);
    MPI_Gather(&cpu, 1, MPI_INT, cpu_all, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        long wmax = 0, sum = 0;
        for (int i = 0; i < size; i++) {
            sum += hwm_all[i];
            if (i && hwm_all[i] > wmax) wmax = hwm_all[i];
        }
        /* bytes sent per multiplication: A rows to ranks 1..P-1, B to ranks 1..P-1, C rows back */
        const long long moved = 8LL * ((long long)(n * (long long)n - d.counts[0]) * 2
                                       + (long long)(size - 1) * n * (long long)n);
        printf("meta,%d,%d,%ld,%ld,%ld,%lld,", n, size, hwm_all[0], wmax, sum, moved);
        for (int i = 0; i < size; i++) printf("%d%s", cpu_all[i], i + 1 < size ? " " : "\n");
        if (out) {
            FILE *f = fopen(out, "wb");
            if (!f) { perror(out); MPI_Abort(MPI_COMM_WORLD, 2); }
            fwrite(C, sizeof(double), (size_t)n * n, f);
            fclose(f);
        }
    }
    free(A); free(B); free(C); free(tl_all); free(hwm_all); free(cpu_all);
    dist_free(&d);
    MPI_Finalize();
    return 0;
}
