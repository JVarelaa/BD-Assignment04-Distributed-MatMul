#!/usr/bin/env python3
"""Summary tables and figure from the raw CSV files (requires numpy, matplotlib).

Inputs:  results/raw/timings_shm.csv, timings_mpi.csv, runs.csv, startup.csv
Outputs: results/summary/summary.csv, results/summary/startup_summary.csv,
         results/figures/fig1_scaling.png
Statistics: median and interquartile range (numpy percentile, linear interpolation) of the
measured samples only (warm-up excluded). For mpi the median of every phase is taken
separately, so the phase medians need not add up exactly to the median total.
Speedup S = median T_seq(n) / median T(n); efficiency E = S / workers.
Usage: .venv/bin/python scripts/analyze.py
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generate_inputs import ROOT  # noqa: E402

RAW, SUM, FIG = (os.path.join(ROOT, "results", d) for d in ("raw", "summary", "figures"))
INK, MUTED, GRID = "#1f1e1c", "#6b6a66", "#e4e2dc"
COLORS = {1024: "#2a78d6", 2048: "#eb6834", 3072: "#1baf7a"}
MARKERS = {1024: "o", 2048: "s", 3072: "^"}


def read(name):
    with open(os.path.join(RAW, name)) as f:
        return list(csv.DictReader(f))


def stats(v):
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    return dict(reps=len(v), median=med, q1=q1, q3=q3, iqr=q3 - q1, min=v.min(), max=v.max())


def style_axes(ax):
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED, labelcolor=INK)


def main():
    shm, mpi, runs, st = read("timings_shm.csv"), read("timings_mpi.csv"), read("runs.csv"), read("startup.csv")
    os.makedirs(SUM, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    for n in {int(r["n"]) for r in runs}:                         # every run gave the same C
        sums = {t["checksum"] for t in shm + mpi if int(t["n"]) == n}
        assert len(sums) == 1, f"checksums differ for n={n}"
    rows = []
    for r in runs:
        n, P, m = int(r["n"]), int(r["workers"]), r["method"]
        sel = lambda T: [t for t in T if t["method"] == m and int(t["n"]) == n and int(t["workers"]) == P
                         and t["phase"] == "measured"]
        row = dict(method=m, n=n, workers=P, status=r["status"])
        if m == "mpi":
            T = sel(mpi)
            row.update(stats(np.array([float(t["total_s"]) for t in T])))
            for ph in ("distribute", "compute", "collect", "comp_min", "comp_max"):
                row[ph + "_s"] = float(np.median([float(t[ph + "_s"]) for t in T]))
            row["imbalance"] = float(np.median([float(t["comp_max_s"]) / float(t["comp_min_s"]) for t in T]))
            row["comm_fraction"] = float(np.median([(float(t["distribute_s"]) + float(t["collect_s"]))
                                                    / float(t["total_s"]) for t in T]))
            row["bytes_per_mult"] = int(r["bytes_per_mult"])
            row["transfer_GBps"] = row["bytes_per_mult"] / (row["distribute_s"] + row["collect_s"]) / 1e9
        else:
            row.update(stats(np.array([float(t["time_s"]) for t in sel(shm)])))
        for k in ("hwm_rank0_kb", "hwm_worker_max_kb", "hwm_sum_kb"):
            row[k] = int(r[k]) if r[k] else ""
        row["gflops"] = 2 * n ** 3 / row["median"] / 1e9
        rows.append(row)
    for row in rows:
        tseq = next(x["median"] for x in rows if x["method"] == "seq" and x["n"] == row["n"])
        row["speedup"] = tseq / row["median"]
        row["efficiency"] = row["speedup"] / row["workers"]
    cols = ["method", "n", "workers", "status", "reps", "median", "q1", "q3", "iqr", "min", "max", "gflops",
            "speedup", "efficiency", "distribute_s", "compute_s", "collect_s", "comp_min_s", "comp_max_s",
            "imbalance", "comm_fraction", "bytes_per_mult", "transfer_GBps", "hwm_rank0_kb", "hwm_worker_max_kb",
            "hwm_sum_kb"]
    with open(os.path.join(SUM, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for row in rows:
            w.writerow([f"{row[c]:.6f}" if isinstance(row.get(c), float) else row.get(c, "") for c in cols])
    with open(os.path.join(SUM, "startup_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["workers", "reps", "median_s", "q1_s", "q3_s"])
        for P in sorted({int(r["workers"]) for r in st}):
            s = stats(np.array([float(r["wall_s"]) for r in st if int(r["workers"]) == P and r["phase"] == "measured"]))
            w.writerow([P, s["reps"], f"{s['median']:.4f}", f"{s['q1']:.4f}", f"{s['q3']:.4f}"])

    # ---------------------------------------------------------------- figure
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.9))
    ws = sorted({r["workers"] for r in rows if r["method"] == "mpi"})
    for n in sorted({r["n"] for r in rows}):
        get = lambda m: sorted((r for r in rows if r["method"] == m and r["n"] == n), key=lambda r: r["workers"])
        M, Pa = get("mpi"), get("par")
        tseq = next(r["median"] for r in rows if r["method"] == "seq" and r["n"] == n)
        s = [r["speedup"] for r in M]
        err = [np.subtract(s, [tseq / r["q3"] for r in M]), np.subtract([tseq / r["q1"] for r in M], s)]
        a.errorbar(ws, s, yerr=err, capsize=2, color=COLORS[n], marker=MARKERS[n], linewidth=2, markersize=6,
                   label=f"MPI, n = {n}")
        a.plot(ws, [r["speedup"] for r in Pa], "--", color=COLORS[n], marker=MARKERS[n], markerfacecolor="white",
               linewidth=1.3, markersize=6, label=f"OpenMP, n = {n}")
        b.plot(ws, [r["comm_fraction"] * 100 for r in M], color=COLORS[n], marker=MARKERS[n], linewidth=2,
               markersize=6, label=f"n = {n}")
    a.plot(ws, ws, ":", color=MUTED, linewidth=1, label="ideal S = P")
    for ax in (a, b):
        ax.axvspan(10.5, 12.5, color=GRID, alpha=0.6, linewidth=0)
        ax.set_xticks(ws)
        style_axes(ax)
    a.set_xlabel("workers P (MPI processes / OpenMP threads)")
    b.set_xlabel("MPI processes P")
    a.set_ylabel("speedup S = T_seq / T")
    a.set_title("(a) Speedup vs sequential (median; bars: IQR)", fontsize=10, color=INK)
    a.legend(frameon=False, fontsize=7, ncol=2, loc="upper left")
    b.set_ylabel("distribute + collect, % of MPI total")
    b.set_ylim(bottom=0)
    b.set_title("(b) MPI communication share of the total time", fontsize=10, color=INK)
    b.legend(frameon=False, fontsize=8, loc="upper left")
    for ax in (a, b):
        ax.text(11.5, ax.get_ylim()[1] * 0.97, "+ HT", fontsize=7, color=MUTED, ha="center", va="top")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig1_scaling.png"), dpi=200)
    for r in rows:
        extra = (f" dist={r['distribute_s']:.4f} comp={r['compute_s']:.4f} coll={r['collect_s']:.4f} "
                 f"imb={r['imbalance']:.2f} comm={r['comm_fraction'] * 100:.1f}%") if r["method"] == "mpi" else ""
        print(f"{r['method']} n={r['n']} P={r['workers']:2d} med={r['median']:.4f} iqr={r['iqr'] / r['median'] * 100:4.1f}% "
              f"S={r['speedup']:.2f} E={r['efficiency']:.2f} rss_sum={r['hwm_sum_kb']}" + extra)


if __name__ == "__main__":
    main()
