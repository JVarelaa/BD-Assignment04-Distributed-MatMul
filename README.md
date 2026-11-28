# Assignment 4 — Distributed Matrix Multiplication (MPI)

Big Data, Grado en Ciencia e Ingeniería de Datos, ULPGC — academic year 2026-2027.

**Author:** Jesus Varela Vasquez

**Research question.** How does a distributed (MPI, message-passing) matrix multiplication scale
with the number of worker processes, how much of its time goes to computation, data distribution,
result collection and framework start-up, and how does it compare with the sequential and
shared-memory parallel versions of Assignment 3?

The report is in [`report/Assignment04_Report.pdf`](report/Assignment04_Report.pdf).

**Environment label:** all runs are **local**: P MPI processes on **one physical machine**
(one node). Messages use MPICH's intra-node shared-memory transport, so the study measures
framework, process and data-copy overhead, **not** inter-machine network performance.

## Reused from Assignment 3

* `c/matmul3.c` is the Assignment 3 program, unchanged (seq = sequential baseline, par = OpenMP).
* The MPI version uses the same 64 x 64 tile kernel (i-k-j inside, k blocks in increasing order),
  so its result is bitwise identical to seq.
* Inputs: the Assignment 1-3 files `A_n.bin`, `B_n.bin` for n = 1024, 2048 (same generator and
  seeds) plus n = 3072 generated with the same script; SHA-256 in `data/MANIFEST.csv`.
* Same machine, compiler, flags, CPU order, timer and statistics.

## Layout

```
c/matmul3.c                 Assignment 3 seq / par (unchanged)
c/matmul4_mpi.c             distributed version (MPI)
scripts/generate_inputs.py  regenerates the inputs (stdlib only, seeded)
scripts/verify.py           correctness vs NumPy + bitwise mpi == seq for every P
scripts/run_benchmarks.py   benchmark harness (stdlib only): binding, budgets, raw CSV
scripts/analyze.py          summary tables and figure
scripts/make_report.py      builds the PDF report
scripts/env_info.sh         records the environment
results/raw/                timings_shm.csv (seq/par samples), timings_mpi.csv (mpi samples with phases),
                            runs.csv (one row per process/job: status, memory, bytes, CPUs),
                            startup.csv (mpiexec launch + MPI_Init + MPI_Finalize), correctness.csv
results/summary/            summary.csv, startup_summary.csv
results/figures/            figure used in the report
results/environment.txt     environment of the benchmark session
```

## Distributed design (c/matmul4_mpi.c)

* 1-D row-block partitioning: rank 0 reads A and B; A is split into P contiguous row blocks
  (`MPI_Scatterv`, n/P rows each, the first n mod P ranks get one more), B is replicated
  (`MPI_Bcast`), every rank computes its row block of C single-threaded, and the blocks are
  collected on rank 0 (`MPI_Gatherv`). The result is stored by rank 0 (`[C_out.bin]`).
* Timed per multiplication with `MPI_Wtime` on rank 0, after a barrier, inputs already in memory:
  `distribute` (Scatterv + Bcast) | barrier | `compute` (slowest rank) | barrier | `collect` (Gatherv).
  The barriers make the phases sequential, so they add up to `total`. Each rank also reports
  its own kernel time (min / max over ranks = load imbalance).
* Memory: peak RSS (VmHWM) of every rank over its whole life, gathered on rank 0.
* Data moved per multiplication (from the message sizes): A and C rows of ranks 1..P-1 plus
  (P-1) copies of B.

```
mpiexec -n P build/matmul4_mpi <n> <A.bin> <B.bin> <warmup> <reps> [C_out.bin]
mpiexec -n P build/matmul4_mpi --selftest | --startup
stdout CSV: mpi,n,P,phase,rep,total_s,distribute_s,compute_s,collect_s,comp_min_s,comp_max_s,checksum
            meta,n,P,hwm_rank0_kb,hwm_worker_max_kb,hwm_sum_kb,bytes_per_mult,cpu_of_each_rank
```

## Requirements (versions used)

| Component | Version |
|---|---|
| OS | Fedora Linux 44, kernel 7.1.7, glibc 2.43 |
| CPU | Intel Core i5-1335U: 2 P-cores x 2 HT (CPUs 0-3) + 8 E-cores (CPUs 4-11); 10 cores, 12 logical |
| RAM | 7.4 GiB, one node |
| C compiler | GCC 16.2.1, `-O2 -std=c17 -Wall -Wextra -ffp-contract=off`, `BS=64` (+ `-fopenmp` for matmul3) |
| MPI | MPICH 5.0.2 (PyPI wheel `mpich`, ch4 device, Hydra launcher) |
| Python | CPython 3.14.6 (inputs and harness: standard library only) |
| Analysis | numpy 2.5.4, matplotlib 3.11.2, reportlab 5.0.1 (`requirements.txt`) |

## Reproducing everything

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # includes MPICH
make test                                        # self-tests: seq/par, and mpi with P = 1,2,3,4,5,8,12
python3 scripts/generate_inputs.py 1024 2048 3072
.venv/bin/python scripts/verify.py               # NumPy reference + bitwise checks
bash scripts/env_info.sh > results/environment.txt
rm -f results/raw/timings_*.csv results/raw/runs.csv results/raw/startup.csv
python3 scripts/run_benchmarks.py                # needs AC power
.venv/bin/python scripts/analyze.py
.venv/bin/python scripts/make_report.py "Jesus Varela Vasquez" "https://github.com/JVarelaa/BD-Assignment04-Distributed-MatMul"
```

## Worker configurations

* **Workers:** P = 1, 2, 4, 6, 8, 10, 12 MPI processes (= OpenMP threads for par). No
  oversubscription: 12 logical CPUs. Workers = processes; physical machines = 1.
* **Binding:** rank r on the r-th CPU of `0,2,4,5,6,7,8,9,10,11,1,3`
  (`mpiexec -bind-to user:<list>`): P = 1-2 on the P-cores, 3-10 add E-cores, 11-12 add the
  hyper-thread siblings. par uses the same order through `OMP_PLACES`; seq runs on CPU 0.
* Each MPI process is single-threaded; no numerical library is linked.

## Fixed experimental settings

* **Numeric type:** float64, no FMA contraction; mpi and par are bitwise identical to seq.
* **Sizes:** n = 1024, 2048, 3072.
* **Repetitions:** 1 warm-up (excluded) + 5 measured runs per configuration; start-up: 1 + 5.
* **Statistics:** median and IQR; S = median T_seq / median T, E = S / P.
* **Budgets:** 300 s per configuration; 2 GB peak RSS summed over the processes of a job.

## Use of generative AI

Claude Code (Anthropic) was used to help write the code, scripts and the first draft of
the report. All measurements come from actual runs on the machine described in
`results/environment.txt`. The author is responsible for checking and defending the code,
the results and the conclusions.
