#!/usr/bin/env python3
"""Benchmark harness for Assignment 4 (standard library only).

Every configuration runs as a separate process (or MPI job) on the same machine:
  seq        Assignment 3 sequential baseline, pinned to logical CPU 0 (a P-core) with taskset
  par, p     Assignment 3 OpenMP version with p threads, OMP_PROC_BIND=close, OMP_PLACES=PLACES
  mpi, P     distributed version, `mpiexec -n P` (MPICH, Hydra), rank r bound to the r-th CPU of
             CPU_ORDER. The order is the one of Assignment 3: P-cores 0 and 2, E-cores 4-11, then
             the hyper-thread siblings 1 and 3, so p threads and P processes use the same CPUs.
Startup:   `mpiexec -n P matmul4_mpi --startup` (launch + MPI_Init + MPI_Finalize), timed from
           this script, 1 warm-up + STARTUP_REPS runs per P.
Raw files: results/raw/timings_shm.csv (seq/par samples), timings_mpi.csv (mpi samples with
phases), runs.csv (one row per process/job), startup.csv. Budgets: 300 s per configuration,
2 GB peak RSS summed over all processes of a job. Measurement is refused while the CPU
frequency is capped (on battery).
Usage: python3 scripts/run_benchmarks.py      (resumable: done configurations are skipped)
"""
import csv
import datetime
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generate_inputs import DATA, ROOT, dense_name  # noqa: E402

RAW = os.path.join(ROOT, "results", "raw")
SHM_BIN = os.path.join(ROOT, "build", "matmul3")
MPI_BIN = os.path.join(ROOT, "build", "matmul4_mpi")
MPIEXEC = os.path.join(ROOT, ".venv", "bin", "mpiexec")
CPU_ORDER = [0, 2, 4, 5, 6, 7, 8, 9, 10, 11, 1, 3]
PLACES = ",".join("{%d}" % c for c in CPU_ORDER)
SIZES = [1024, 2048, 3072]
WORKERS = [1, 2, 4, 6, 8, 10, 12]
WARMUP, REPS, STARTUP_REPS = 1, 5, 5
CONFIG_TIMEOUT_S = 300
MEMORY_BUDGET_KB = 2_000_000

SHM_HEADER = ["method", "n", "workers", "phase", "rep", "time_s", "checksum"]
MPI_HEADER = ["method", "n", "workers", "phase", "rep", "total_s", "distribute_s", "compute_s", "collect_s",
              "comp_min_s", "comp_max_s", "checksum"]
RUNS_HEADER = ["method", "n", "workers", "warmup", "reps", "status", "exit_code", "wall_s", "hwm_rank0_kb",
               "hwm_worker_max_kb", "hwm_sum_kb", "bytes_per_mult", "cpus", "loadavg_1m", "started"]
STARTUP_HEADER = ["workers", "phase", "rep", "wall_s"]


def mpi_cmd(P, *args):
    cpus = ",".join(map(str, CPU_ORDER[:P]))
    return [MPIEXEC, "-n", str(P), "-bind-to", f"user:{cpus}", MPI_BIN, *map(str, args)]


def append(name, header, rows):
    path = os.path.join(RAW, name)
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerows(rows)


def read_sys(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return ""


def check_power():
    cpufreq = "/sys/devices/system/cpu/cpu0/cpufreq/"
    state = dict(ac=read_sys("/sys/class/power_supply/ADP1/online"),
                 profile=read_sys("/sys/firmware/acpi/platform_profile"),
                 no_turbo=read_sys("/sys/devices/system/cpu/intel_pstate/no_turbo"),
                 max_khz=read_sys(cpufreq + "scaling_max_freq"),
                 hw_max_khz=read_sys(cpufreq + "cpuinfo_max_freq"))
    if state["ac"] != "1" or state["no_turbo"] == "1" or state["max_khz"] != state["hw_max_khz"] \
            or state["profile"] == "low-power":
        sys.exit(f"ABORT: CPU frequency is capped {state}; plug in the charger and rerun.")


def done(name, key):
    path = os.path.join(RAW, name)
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {tuple(r[k] for k in key) for r in csv.DictReader(f)}


def run(method, n, P):
    check_power()
    a, b = os.path.join(DATA, dense_name("A", n)), os.path.join(DATA, dense_name("B", n))
    env = dict(os.environ, OMP_DYNAMIC="false")
    if method == "seq":                       # no parallel region: taskset pins the process
        cmd = ["taskset", "-c", str(CPU_ORDER[0]), SHM_BIN, "seq", n, a, b, 1, WARMUP, REPS]
    elif method == "par":
        env.update(OMP_PROC_BIND="close", OMP_PLACES=PLACES)
        cmd = [SHM_BIN, "par", n, a, b, P, WARMUP, REPS]
    else:
        cmd = mpi_cmd(P, n, a, b, WARMUP, REPS)
    started = datetime.datetime.now().isoformat(timespec="seconds")
    load1 = os.getloadavg()[0]
    time.sleep(2)                             # short pause between processes
    t0 = time.monotonic()
    proc = subprocess.Popen(list(map(str, cmd)), stdout=subprocess.PIPE, text=True, env=env)
    try:
        stdout, _ = proc.communicate(timeout=CONFIG_TIMEOUT_S)
        status = "ok" if proc.returncode == 0 else "error"
    except subprocess.TimeoutExpired:
        proc.kill()
        stdout, _ = proc.communicate()
        status = "timeout"
    wall = time.monotonic() - t0
    samples, meta = [], None
    for line in stdout.splitlines():
        f = line.split(",")
        if f[0] == "meta":
            meta = f
        elif f[0] in ("seq", "par", "mpi"):
            samples.append([f[0], f[1], P] + f[3:])
    if method == "mpi":                       # meta,n,P,hwm0,hwm_wmax,hwm_sum,bytes,cpus
        mem = meta[3:8] if meta else ["", "", "", "", ""]
    else:                                     # meta,n,p,omp_max,hwm_process,hwm_kernel
        mem = [meta[4], "", meta[4], 0, ""] if meta else ["", "", "", "", ""]
    if mem[2] and int(mem[2]) > MEMORY_BUDGET_KB:
        status = "over_memory_budget"
    append("timings_mpi.csv" if method == "mpi" else "timings_shm.csv",
           MPI_HEADER if method == "mpi" else SHM_HEADER, samples)
    append("runs.csv", RUNS_HEADER, [[method, n, P, WARMUP, REPS, status, proc.returncode, f"{wall:.3f}"]
                                     + mem + [f"{load1:.2f}", started]])
    print(f"{method} n={n:5d} P={P:2d} {status} wall={wall:6.1f}s", flush=True)


def startup(P):
    check_power()
    rows = []
    for r in range(1 + STARTUP_REPS):
        time.sleep(0.5)
        t0 = time.monotonic()
        subprocess.run(mpi_cmd(P, "--startup"), check=True)
        rows.append([P, "warmup" if r == 0 else "measured", max(r - 1, 0) if r else 0,
                     f"{time.monotonic() - t0:.6f}"])
    append("startup.csv", STARTUP_HEADER, rows)
    print(f"startup P={P:2d} median={sorted(float(x[3]) for x in rows[1:])[STARTUP_REPS // 2]:.3f}s", flush=True)


def main():
    os.makedirs(RAW, exist_ok=True)
    subprocess.run(["make", "-C", ROOT, "-s", "all"], check=True)
    finished = done("runs.csv", ["method", "n", "workers"])
    for n in SIZES:
        if not os.path.exists(os.path.join(DATA, dense_name("B", n))):
            subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "generate_inputs.py"), str(n)], check=True)
        for method, P in [("seq", 1)] + [("par", p) for p in WORKERS] + [("mpi", p) for p in WORKERS]:
            if (method, str(n), str(P)) not in finished:
                run(method, n, P)
    started = {w for (w,) in done("startup.csv", ["workers"])}
    for P in WORKERS:
        if str(P) not in started:
            startup(P)


if __name__ == "__main__":
    main()
