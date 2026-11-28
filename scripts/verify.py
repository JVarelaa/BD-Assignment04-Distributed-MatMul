#!/usr/bin/env python3
"""Correctness check of the distributed version against NumPy and the Assignment 3 baseline.

For n in SIZES and every benchmarked P, the C written by rank 0 of `mpiexec -n P matmul4_mpi`
must (1) satisfy the forward error bound of a length-n dot product against NumPy's A @ B
(as in Assignments 1-3):  |C_ij - Cref_ij| <= 2 * gamma_n * (|A||B|)_ij,
gamma_n = n u / (1 - n u), u = 2^-53, and (2) be bitwise identical to the Assignment 3
sequential result (same tile code and k order, no FMA). The OpenMP version is checked the same
way for completeness. Writes results/raw/correctness.csv. Usage: .venv/bin/python scripts/verify.py
"""
import csv
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generate_inputs import DATA, ROOT, dense_name  # noqa: E402
from run_benchmarks import PLACES, SHM_BIN, SIZES, WORKERS, mpi_cmd  # noqa: E402

U = 2.0 ** -53
ENV = dict(os.environ, OMP_DYNAMIC="false", OMP_PROC_BIND="close", OMP_PLACES=PLACES)


def main():
    rows, ok = [], True
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "C.bin")
        for n in SIZES:
            fa, fb = os.path.join(DATA, dense_name("A", n)), os.path.join(DATA, dense_name("B", n))
            A = np.fromfile(fa, dtype="<f8").reshape(n, n)
            B = np.fromfile(fb, dtype="<f8").reshape(n, n)
            ref = A @ B
            bound = 2 * (n * U / (1 - n * U)) * (np.abs(A) @ np.abs(B))
            seq = None
            for method, P in [("seq", 1)] + [("par", p) for p in WORKERS] + [("mpi", p) for p in WORKERS]:
                if method == "mpi":
                    cmd = mpi_cmd(P, n, fa, fb, 0, 1, out)
                else:
                    cmd = [SHM_BIN, method, n, fa, fb, P, 0, 1, out]
                subprocess.run(list(map(str, cmd)), check=True, capture_output=True, env=ENV)
                C = np.fromfile(out, dtype="<f8").reshape(n, n)
                err = np.abs(C - ref)
                within = bool(np.all(err <= bound))
                if seq is None:
                    seq = C
                same = bool(np.array_equal(C.view(np.uint64), seq.view(np.uint64)))
                ok &= within and same
                rows.append([n, method, P, f"{err.max():.3e}", f"{(err / bound).max():.3e}", within, same])
            print(f"n={n}: {'OK' if ok else 'FAIL'}", flush=True)
    with open(os.path.join(ROOT, "results", "raw", "correctness.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "method", "workers", "max_abs_err_vs_numpy", "max_err_over_bound", "within_bound",
                    "bitwise_equal_to_seq"])
        w.writerows(rows)
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
