#!/usr/bin/env python3
"""Build report/Assignment04_Report.pdf from the summary CSV files and the figure.

Numbers quoted in the text are read from results/summary/summary.csv,
results/summary/startup_summary.csv and results/raw/correctness.csv.
Usage: .venv/bin/python scripts/make_report.py ["Author Name"] ["repository URL"]
"""
import csv
import os
import sys
from datetime import date

from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUM, FIG, RAW = (os.path.join(ROOT, "results", d) for d in ("summary", "figures", "raw"))
OUT = os.path.join(ROOT, "report", "Assignment04_Report.pdf")
AUTHOR = sys.argv[1] if len(sys.argv) > 1 else "[Student name]"
REPO = sys.argv[2] if len(sys.argv) > 2 else ""


def load(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


S = load(os.path.join(SUM, "summary.csv"))
ST = {int(r["workers"]): float(r["median_s"]) for r in load(os.path.join(SUM, "startup_summary.csv"))}
CK = load(os.path.join(RAW, "correctness.csv"))


def v(method, n, p, col="median"):
    return float(next(r[col] for r in S if r["method"] == method and int(r["n"]) == n and int(r["workers"]) == p))


SIZES = sorted({int(r["n"]) for r in S})
WS = sorted({int(r["workers"]) for r in S if r["method"] == "mpi"})
NMAX, PMAX = max(SIZES), max(WS)
sp = lambda m, n, p: v(m, n, p, "speedup")
iqr_pct = lambda m, n, p: v(m, n, p, "iqr") / v(m, n, p) * 100
MiB = lambda kb: float(kb) / 1024
rng = lambda vals, f="{:.2f}": f"{f.format(min(vals))}-{f.format(max(vals))}"

# ------------------------------------------------------------------ styles (as Assignments 2-3)
ss = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=ss["BodyText"], fontName="Helvetica", fontSize=9.6, leading=13.2,
                      alignment=TA_JUSTIFY, spaceAfter=5)
H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=13, spaceBefore=10,
                    spaceAfter=5)
H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=10.5, spaceBefore=6,
                    spaceAfter=3)
CAP = ParagraphStyle("cap", parent=BODY, fontSize=8.4, leading=11, textColor=colors.HexColor("#52514e"),
                     spaceAfter=9)
TITLE = ParagraphStyle("title", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=16, leading=20,
                       spaceAfter=4)
META = ParagraphStyle("meta", parent=BODY, alignment=1, fontSize=9.5, textColor=colors.HexColor("#52514e"))
HDR = ParagraphStyle("hdr", parent=ss["BodyText"], fontName="Helvetica-Bold", fontSize=7.6, leading=9,
                     alignment=2)
ABS = ParagraphStyle("abs", parent=BODY, leftIndent=0.8 * cm, rightIndent=0.8 * cm, fontSize=9.2, leading=12.6)

story = []
P = lambda text, style=BODY: story.append(Paragraph(text, style))
code = lambda t: f"<font face='Courier'>{t}</font>"


def table(data, widths, caption):
    data = [[Paragraph(str(c), HDR) for c in data[0]]] + data[1:]
    t = Table(data, colWidths=widths, repeatRows=1, hAlign="CENTER")
    t.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8),
        ("FONT", (0, 1), (-1, -1), "Helvetica", 8),
        ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 1.6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f4f3f0")]),
    ]))
    story.append(KeepTogether([t, Spacer(1, 3), Paragraph(caption, CAP)]))


def figure(name, width_cm, caption):
    path = os.path.join(FIG, name)
    iw, ih = ImageReader(path).getSize()
    w = width_cm * cm
    story.append(KeepTogether([Image(path, width=w, height=w * ih / iw), Paragraph(caption, CAP)]))


# ------------------------------------------------------------------ numbers used in the text
max_bound = max(float(r["max_err_over_bound"]) for r in CK)
n_mpi_checks = sum(r["method"] == "mpi" for r in CK)
mpi1 = [sp("mpi", n, 1) for n in SIZES]
comm = lambda n, p: v("mpi", n, p, "comm_fraction") * 100
imb = lambda n, p: v("mpi", n, p, "imbalance")
mid = [p for p in WS if 4 <= p <= 10]                                   # P-cores + E-cores, no HT
ratio_mpi_par = lambda n, p: sp("mpi", n, p) / sp("par", n, p)
gbps = [v("mpi", n, p, "transfer_GBps") for n in SIZES for p in WS if p > 1]
moved = lambda n, p: v("mpi", n, p, "bytes_per_mult") / 1e6
rss_sum = lambda m, n, p: MiB(v(m, n, p, "hwm_sum_kb"))
best_mpi = {n: max(WS, key=lambda p: sp("mpi", n, p)) for n in SIZES}


def balanced_speedup(n, p):
    """Speedup if the measured per-rank speeds of the 2 P-core ranks (comp_min) and the
    p-2 E-core ranks (comp_max) were used with a perfectly balanced split (only for 4 <= p <= 10)."""
    tmin, tmax = v("mpi", n, p, "comp_min_s"), v("mpi", n, p, "comp_max_s")
    t_bal = p / (2 / tmin + (p - 2) / tmax)
    return v("seq", n, 1) / (v("mpi", n, p) - v("mpi", n, p, "compute_s") + t_bal)


bal10 = {n: balanced_speedup(n, 10) for n in SIZES}

# ------------------------------------------------------------------ title + abstract
P("Strong scaling of a distributed (MPI) matrix multiplication on one hybrid laptop node: computation, "
  "communication and start-up costs", TITLE)
P(f"{AUTHOR} &nbsp;·&nbsp; Big Data, Individual Assignment 4 &nbsp;·&nbsp; Grado en Ciencia e Ingeniería de "
  f"Datos, ULPGC &nbsp;·&nbsp; {date.today().strftime('%B %Y')}", META)
if REPO:
    P(f"Code and data: <link href='{REPO}' color='#2a5db0'>{REPO}</link>", META)
story.append(Spacer(1, 6))
P("<b>Abstract.</b> We ask how a distributed matrix multiplication scales with the number of worker processes "
  "and how its time splits into computation, data distribution, result collection and framework start-up. "
  "The tile kernel of Assignment 3 was distributed with MPI (MPICH) using 1-D row blocks: A is scattered, B "
  "is broadcast to every process and the row blocks of C are gathered on rank 0. It was compared with the "
  f"Assignment 3 sequential and OpenMP versions for n = {', '.join(map(str, SIZES))} and "
  f"P = {', '.join(map(str, WS))} workers. <b>All runs were local: P processes on one physical machine</b> "
  "(Intel Core i5-1335U, 2 P-cores + 8 E-cores), so messages went through shared memory, not a network. "
  "Results were bitwise identical to the sequential baseline. The best MPI speedup was "
  f"{rng([sp('mpi', n, best_mpi[n]) for n in SIZES])}, close to OpenMP up to 10 workers but below it at 12 "
  f"(OpenMP {rng([sp('par', n, PMAX) for n in SIZES])}). Communication took at most {comm(1024, PMAX):.1f} % "
  f"of the time (n = 1024, P = {PMAX}) and {comm(NMAX, PMAX):.1f} % at n = {NMAX}. The main loss came from "
  f"the static split on cores of different speed (slowest/fastest rank up to {max(imb(n, p) for n in SIZES for p in mid):.2f}×). "
  f"Memory grew linearly with P because B is replicated ({rss_sum('mpi', NMAX, PMAX):.0f} MiB in total for "
  f"n = {NMAX}, P = {PMAX}, against {rss_sum('par', NMAX, PMAX):.0f} MiB for OpenMP). The conclusions do not "
  "cover inter-machine networks.", ABS)

# ------------------------------------------------------------------ 1 introduction
P("1. Introduction and objective", H1)
P("Assignment 3 parallelised the blocked kernel with threads that share one memory. A distributed version "
  "instead runs separate processes, each with its own memory, that exchange the data as messages; this is "
  "how the work can later be spread over several machines. The question is: <b>how does the run time of a "
  "distributed (MPI) matrix multiplication change with the number of worker processes P, and how much of it "
  "is computation, data distribution, result collection and framework overhead, compared with the "
  "sequential and shared-memory versions of Assignment 3?</b> The factor changed is P (n as a secondary "
  "factor); the outcomes are time per multiplication and its phases, speedup, efficiency, data moved, "
  "memory per process and start-up time. Only strong scaling (fixed n) is studied.")
P("<b>Hypotheses</b> (stated before measuring). H1: with P = 1 the MPI version will be as fast as seq, "
  "because the only extra work is local copies. H2: the communication share will grow with P and shrink with "
  "n, since the data moved grows like P·n² while the work per process falls like n³/P. H3: an equal row "
  "split will leave the P-core processes waiting for the E-core processes, so MPI will scale worse than the "
  "dynamically scheduled OpenMP version once E-cores are used. H4: total memory will grow linearly with P, "
  "because every process holds a full copy of B.")

# ------------------------------------------------------------------ 2 background
P("2. Background", H1)
P("<b>MPI</b> (Message Passing Interface) is the standard library for distributed-memory programs: P "
  "processes (ranks) run the same program, each with private memory, and exchange data through messages. "
  f"Collective operations move data among all ranks: {code('MPI_Scatterv')} sends a different block to each "
  f"rank, {code('MPI_Bcast')} sends the same data to all, and {code('MPI_Gatherv')} collects blocks on one "
  "rank. On one machine the MPI library copies messages through shared memory; across machines it uses the "
  "network. For C = AB, a <b>1-D row-block</b> distribution gives each rank some rows of A and all of B and "
  "produces the same rows of C without further communication. It is simple, but B must be sent to every rank "
  "(P·n² values), so memory and traffic grow with P. 2-D distributions such as SUMMA or Cannon's algorithm "
  "avoid the full copy of B at the cost of more messages. <b>Strong scaling</b> keeps n fixed and increases P; "
  "speedup S = T<sub>seq</sub>(n) / T<sub>P</sub>(n) and efficiency E = S / P are used as in Assignment 3.")

# ------------------------------------------------------------------ 3 methodology
P("3. Methodology", H1)
P("3.1 Implementations and partitioning", H2)
P(f"<b>mpi</b> ({code('c/matmul4_mpi.c')}): rank 0 reads A and B from the shared input files. A is split "
  f"into P contiguous row blocks of n/P rows (the first n mod P ranks get one more row) and sent with "
  f"{code('MPI_Scatterv')}; B is sent to all ranks with {code('MPI_Bcast')}. Each rank computes its rows of C "
  "single-threaded with the Assignment 3 tile kernel (64 × 64 tiles, i-k-j order inside, k blocks in "
  f"increasing order), and rank 0 collects the blocks of C with {code('MPI_Gatherv')} and keeps the result "
  "(it can write it to a file). Each rank computes a fixed share of the rows: there is no dynamic load "
  f"balancing. <b>seq</b> and <b>par</b> are the Assignment 3 program {code('c/matmul3.c')}, unchanged "
  "(sequential tile loop, and OpenMP over the same tiles with dynamic scheduling). All three use the same "
  "kernel code, float64 and GCC 16.2.1 with " + code("-O2 -std=c17 -ffp-contract=off") + " (plus "
  f"{code('-fopenmp')} for par). MPI is MPICH 5.0.2 (ch4 device, Hydra launcher), installed from the PyPI "
  f"wheel {code('mpich')}.")
P("3.2 Inputs, environment and worker configurations", H2)
P("Inputs: the Assignment 1-3 files for n = 1024 and 2048 and new files for n = 3072 from the same "
  "generator (float64, uniform in [−1, 1), Mersenne Twister, seeds 20261012 + n for A and 20261013 + n "
  "for B; SHA-256 in data/MANIFEST.csv). <b>Environment: local execution on one physical machine</b>, an "
  "Intel Core i5-1335U laptop with 2 P-cores × 2 hardware threads (logical CPUs 0-3) and 8 E-cores (CPUs "
  "4-11), 10 cores and 12 logical processors, 7.4 GiB RAM, Fedora 44, on AC power with the performance "
  "profile. Only one machine was available, so this study shows framework and process overhead and "
  "intra-node data copies, not network performance or multi-machine memory capacity.")
P(f"Workers: P = {', '.join(map(str, WS))} MPI processes, one single-threaded process per worker, on 1 "
  "machine; no oversubscription (12 logical CPUs). Rank r is bound to the r-th CPU of the list "
  f"0, 2, 4, 5, ..., 11, 1, 3 ({code('mpiexec -bind-to user:...')}), the same order as the OpenMP threads of "
  "Assignment 3: P ≤ 2 uses the P-cores, P = 3-10 adds E-cores and P = 11-12 adds the hyper-thread "
  "siblings. The CPU of every rank was recorded (results/raw/runs.csv). par uses the same CPUs through "
  f"{code('OMP_PLACES')}; seq runs on CPU 0. No numerical library is linked.")
P("3.3 Timing boundaries and protocol", H2)
P("<b>MPI multiplication time</b> (MPI_Wtime on rank 0): after a barrier, with A and B already in rank 0's "
  "memory and all processes started, until the full C is on rank 0. It has three phases separated by "
  "barriers: <i>distribute</i> (Scatterv of A + Bcast of B), <i>compute</i> (until the slowest rank finishes "
  "its kernel, zeroing of its C rows included) and <i>collect</i> (Gatherv of C). Because of the barriers "
  "the phases do not overlap and add up to the total; the barriers themselves cost a few microseconds. "
  "Every rank also timed its own kernel; the ratio slowest/fastest rank measures load imbalance. "
  "<b>seq/par</b> are timed as in Assignment 3 (kernel only, zeroing of C included). The mpi total therefore "
  "includes the data movement that a shared-memory program does not need, which is the cost being studied. "
  "<b>Framework start-up</b> (process launch + MPI_Init + MPI_Finalize) was timed separately from the "
  f"harness ({code('mpiexec -n P matmul4_mpi --startup')}, 1 warm-up + 5 runs). File reading is excluded "
  "everywhere.")
P("Each configuration ran as a separate process or MPI job with 1 warm-up (excluded) and 5 measured "
  "multiplications. We report median and IQR; S and E use medians. <b>Data moved</b> per multiplication is "
  "computed from the message sizes (rows of A and C for ranks 1..P−1, plus P−1 copies of B); no network "
  "counters exist for intra-node copies. <b>Memory:</b> peak RSS (VmHWM) of every process over its whole "
  "life, gathered on rank 0 (rank 0, largest worker, and sum over the job). For seq/par it is the process "
  "peak RSS. <b>Budgets:</b> 300 s per configuration and 2 GB peak RSS summed over a job. Every "
  f"configuration finished within both, so the largest tested and attempted size is n = {NMAX} for all P.")
P("3.4 Correctness", H2)
P(f"A self-test ({code('make test')}) runs the MPI version with P = 1, 2, 3, 4, 5, 8 and 12 on "
  "hand-computed 2 × 2 and 3 × 3 products, A·I = A, I·A = A, A·0 = 0, 0·B = 0, and a random 200 × 200 "
  "product that must equal a plain triple loop bitwise (with P = 5 some ranks receive no rows of the 3 × 3 "
  "case, and 200 is not a multiple of 64 or of P). The verification script compares C from every "
  "benchmarked P with NumPy's A @ B for all sizes, using the bound |C − C<sub>ref</sub>| ≤ "
  "2γ<sub>n</sub>(|A||B|), γ<sub>n</sub> = nu/(1 − nu), u = 2<super>−53</super>, as in earlier "
  f"assignments. All {n_mpi_checks} MPI checks passed (maximum error {max_bound:.1e} of the bound), and every "
  "MPI result was bitwise identical to seq, as expected since each element is summed in the same k order. "
  "The checksums of all benchmark runs for a given n were also identical.")

# ------------------------------------------------------------------ 4 results
P("4. Results", H1)
hdr = ["config"]
for n in SIZES:
    hdr += [f"n = {n}: median s (IQR %)", "S", "E"]
rows = [hdr]
for m, p in [("seq", 1)] + [("par", p) for p in WS] + [("mpi", p) for p in WS]:
    row = ["seq" if m == "seq" else f"{m} P = {p}"]
    for n in SIZES:
        row += [f"{v(m, n, p):.4g} ({iqr_pct(m, n, p):.1f})", f"{sp(m, n, p):.2f}",
                f"{v(m, n, p, 'efficiency'):.2f}"]
    rows.append(row)
table(rows, [1.9 * cm] + [2.6 * cm, 0.95 * cm, 0.95 * cm] * 3,
      "<b>Table 1.</b> Time per multiplication: median in seconds and IQR as a percentage of the median (5 runs "
      "after 1 warm-up). seq/par: kernel time; mpi: distribute + compute + collect. S = median T<sub>seq</sub> / "
      "median T; E = S / P (P = threads for par, processes for mpi).")
figure("fig1_scaling.png", 16.5, "<b>Figure 1.</b> (a) Speedup against the number of workers: MPI processes "
       "(solid) and OpenMP threads (dashed, Assignment 3 program re-run in the same session). Error bars use "
       "the IQR of the MPI time. (b) Share of the MPI time spent in distribute + collect. The shaded band "
       "(P = 11-12) adds the hyper-thread siblings of the P-cores.")
rows = [["n", "P", "distr. ms", "comp. s", "collect ms", "comm %", "slowest / fastest", "moved MB",
         "RSS rank 0 MiB", "RSS worker MiB", "RSS sum MiB"]]
for n in SIZES:
    for p in WS:
        rows.append([n, p, f"{v('mpi', n, p, 'distribute_s') * 1e3:.1f}", f"{v('mpi', n, p, 'compute_s'):.3f}",
                     f"{v('mpi', n, p, 'collect_s') * 1e3:.1f}", f"{comm(n, p):.1f}", f"{imb(n, p):.2f}",
                     f"{moved(n, p):.0f}", f"{MiB(v('mpi', n, p, 'hwm_rank0_kb')):.0f}",
                     f"{MiB(v('mpi', n, p, 'hwm_worker_max_kb')):.0f}" if p > 1 else "-",
                     f"{rss_sum('mpi', n, p):.0f}"])
table(rows, [1.0 * cm, 0.7 * cm, 1.4 * cm, 1.3 * cm, 1.4 * cm, 1.4 * cm, 1.7 * cm, 1.4 * cm, 1.7 * cm, 1.7 * cm,
             1.6 * cm],
      "<b>Table 2.</b> MPI time breakdown (medians of each phase), load imbalance (median ratio of the slowest "
      "to the fastest rank's kernel time), data moved per multiplication (from message sizes) and peak RSS (worker = largest rank ≥ 1). For "
      f"comparison, the OpenMP process used {rss_sum('par', 1024, PMAX):.0f}, {rss_sum('par', 2048, PMAX):.0f} "
      f"and {rss_sum('par', NMAX, PMAX):.0f} MiB for the three sizes at any thread count.")
P(f"With one process MPI matched seq (S = {rng(mpi1)}) and spent ≤ {max(comm(n, 1) for n in SIZES):.1f} % "
  f"of the time in its local copies. With two processes on the two P-cores S = "
  f"{rng([sp('mpi', n, 2) for n in SIZES])}, similar to OpenMP ({rng([sp('par', n, 2) for n in SIZES])}). "
  f"From P = 4 to 10 the MPI speedup stayed within {rng([ratio_mpi_par(n, p) * 100 for n in SIZES for p in mid], '{:.0f}')} % "
  f"of OpenMP's and reached {rng([sp('mpi', n, 10) for n in SIZES])} at P = 10. At P = 12 OpenMP improved "
  f"again ({rng([sp('par', n, PMAX) for n in SIZES])}), while MPI gained little or lost "
  f"({rng([sp('mpi', n, PMAX) for n in SIZES])}). The compute phase was always ≥ "
  f"{100 - max(comm(n, p) for n in SIZES for p in WS):.0f} % of the MPI time. The distribute phase, dominated "
  f"by the broadcast of B, grew with P (for n = {NMAX}: {v('mpi', NMAX, 2, 'distribute_s') * 1e3:.0f} ms at "
  f"P = 2, {v('mpi', NMAX, PMAX, 'distribute_s') * 1e3:.0f} ms at P = {PMAX}), with a step between P = 6 and 8; "
  f"the effective copy rate was {rng(gbps, '{:.1f}')} GB/s. The collect phase stayed at "
  f"{rng([v('mpi', n, p, 'collect_s') * 1e3 for n in SIZES for p in WS if p > 1], '{:.0f}')} ms. With E-cores "
  f"in use (P = 4-10) the slowest rank needed {rng([imb(n, p) for n in SIZES for p in mid])}× the time of the "
  f"fastest; at P = 2 the ratio was {rng([imb(n, 2) for n in SIZES])}. The framework start-up took "
  f"{ST[1] * 1e3:.0f} ms with 1 process and {ST[PMAX] * 1e3:.0f} ms with {PMAX}. Total memory grew linearly "
  f"with P (Table 2). The IQR was below 2 % of the median except mpi at n = 2048, P = 12 "
  f"({iqr_pct('mpi', 2048, PMAX):.1f} %).")

# ------------------------------------------------------------------ 5 discussion
P("5. Discussion", H1)
P(f"<b>Overhead (H1, H2).</b> H1 holds: with P = 1 the distribution is a local copy and costs < 0.5 % "
  "of the time. H2 holds for the direction of both effects: the communication share rose with P and fell "
  f"with n (at P = {PMAX}: {comm(1024, PMAX):.1f} %, {comm(2048, PMAX):.1f} % and {comm(NMAX, PMAX):.1f} % "
  "for the three sizes), because the data moved grows like P·n² while the work grows like n³. Its absolute "
  f"size, however, was small: on one machine a message is a memory copy ({rng(gbps, '{:.0f}')} GB/s here), so communication "
  "was never the main limit here. Over a real network (around 0.1-1 GB/s for 1-10 Gbit Ethernet) the same "
  f"{moved(NMAX, PMAX):.0f} MB per multiplication at n = {NMAX}, P = {PMAX} would take roughly 1-10 s, "
  f"comparable to or longer than the {v('mpi', NMAX, PMAX, 'compute_s'):.1f} s of computation. This is an "
  "estimate, not a measurement. The step in the distribute time between P = 6 and 8 coincides with the "
  "first ranks on the second group of four E-cores (CPUs 8-11), which have their own L2 cache; we did not "
  f"investigate it further. Start-up ({ST[1] * 1e3:.0f}-{ST[PMAX] * 1e3:.0f} ms) is negligible for n ≥ 2048 "
  f"but, for n = 1024 with {PMAX} processes, it is about as long as the multiplication itself "
  f"({v('mpi', 1024, PMAX) * 1e3:.0f} ms), so for small problems a distributed run is dominated by framework "
  "overhead.")
P(f"<b>Load imbalance (H3).</b> The equal row split is the main source of lost efficiency. With E-cores in "
  f"use the slowest rank took up to {max(imb(n, p) for n in SIZES for p in mid):.2f}× as long as the fastest, "
  "so the two P-core ranks were idle for a large part of the compute phase. Using the measured per-rank "
  "kernel times, a perfectly balanced split at P = 10 would give a speedup of about "
  f"{rng(list(bal10.values()), '{:.1f}')} instead of {rng([sp('mpi', n, 10) for n in SIZES])}. This is an "
  "estimate under the assumption that per-rank speeds would not change. H3 is only partly confirmed: up "
  "to P = 10 MPI was about as fast as OpenMP, whose dynamic scheduling avoids idle cores. A plausible "
  "reason is that the OpenMP threads were also limited by shared resources (power budget, L3 and memory "
  "bandwidth; Assignment 3), and with idle P-cores those resources are shared by fewer active cores. At "
  "P = 12 the difference is clear: two ranks share each P-core with a hyper-thread sibling, all ranks get "
  f"the same number of rows, and the ratio slowest/fastest fell to {rng([imb(n, PMAX) for n in SIZES])} "
  "because the P-core ranks became as slow as the E-core ranks. OpenMP, in contrast, gives the hyper-threads "
  "only the tiles left over and still gained. We did not measure frequencies or memory traffic, so these "
  "explanations are not confirmed.")
P(f"<b>Memory (H4)</b> was confirmed. Each worker holds a full copy of B ({8 * NMAX ** 2 / 2 ** 20:.0f} MiB at "
  f"n = {NMAX}) plus its rows of A and C and about 20-25 MiB of MPI library memory, so the job used "
  f"{rss_sum('mpi', NMAX, PMAX):.0f} MiB at n = {NMAX}, P = {PMAX}, "
  f"{rss_sum('mpi', NMAX, PMAX) / rss_sum('par', NMAX, PMAX):.1f}× the OpenMP process. Rank 0 needs the most "
  "memory (full A, B and C). On separate machines this replication would limit the largest n per node to "
  "what fits one full copy of B; a 2-D partitioning would remove that limit.")
P("<b>Limitations.</b> (1) All processes ran on one machine: the results describe MPI process and copy "
  "overhead, not network transfer or the memory capacity of several machines; the network figures above are "
  "estimates. The course requires instructor permission for local execution; the environment is labelled "
  "accordingly. (2) One kernel, one 1-D partitioning, three sizes, strong scaling only; weak scaling was "
  "not studied. (3) The phases are separated by barriers, which add a small synchronisation cost and prevent "
  "communication from overlapping with computation. (4) Data moved is computed from message sizes, not "
  "measured. (5) The desktop session was running during the measurements (1-minute load average 1.6-7.8, "
  "including the benchmark itself); the IQRs were mostly below 2 %.")

# ------------------------------------------------------------------ 6 conclusions
P("6. Conclusions", H1)
P("A 1-D row-block MPI version of the Assignment 3 kernel gave results bitwise identical to the sequential "
  f"version and a speedup of up to {rng([sp('mpi', n, best_mpi[n]) for n in SIZES])} on one node with "
  "12 logical processors. On this machine communication was a small part of the time (≤ "
  f"{comm(1024, PMAX):.0f} %, falling with n), and the start-up cost of {ST[1] * 1e3:.0f}-{ST[PMAX] * 1e3:.0f} ms "
  "matters only for small problems. The main limit was the static split of work over cores of different "
  "speed; it made MPI slower than OpenMP when hyper-threads were added. The price of separate memories was "
  "a full copy of B per process, so memory grew linearly with P. What remains unresolved is the behaviour "
  "across real machines, where the broadcast of B would likely dominate, and whether dynamic work "
  "distribution or a 2-D partitioning would remove the imbalance and the memory growth.")

# ------------------------------------------------------------------ AI disclosure (required by the course policy)
P("Use of generative AI", H1)
P("Claude Code (Anthropic) was used to help write the code, the benchmark and analysis scripts and a first "
  "draft of this report. Every measurement comes from runs on the machine described above. The author "
  "checked the code and the results and is responsible for the conclusions.")


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor("#52514e"))
    canvas.drawString(2 * cm, 1.2 * cm, f"Big Data · Assignment 4 · {AUTHOR}")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, str(doc.page))
    canvas.restoreState()


os.makedirs(os.path.dirname(OUT), exist_ok=True)
SimpleDocTemplate(OUT, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                  bottomMargin=1.8 * cm, title="Assignment 4 - Distributed Matrix Multiplication",
                  author=AUTHOR).build(story, onFirstPage=footer, onLaterPages=footer)
print("wrote", OUT)
