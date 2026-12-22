#!/usr/bin/env python3
"""Master benchmark plate for the PARALLAX v0.13.0 README (2 x 2 panels).

Every plotted or printed number is read at run time from
  1. the release metrics file (default mode and the fast CPU mode),
  2. benchmarks/scorecard.json in the repository (other tools, matched 32-thread CPU runs).
Nothing is typed by hand.

    python make_master_benchmarks_v0130.py --bench metrics.json \
        [--scorecard ../benchmarks/scorecard.json] [--out fig_master_benchmarks_v0130.png]
"""
import argparse
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from scipy.stats import chi2

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--bench", required=True, help="release metrics file")
ap.add_argument("--scorecard", default=os.path.join(HERE, "..", "benchmarks", "scorecard.json"))
ap.add_argument("--out", default=os.path.join(HERE, "fig_master_benchmarks_v0130.png"),
                help="PNG path; a PDF twin is saved beside it")
ARGS = ap.parse_args()

B = json.load(open(ARGS.bench))
CARD = json.load(open(ARGS.scorecard))
VER = B["version"]
MET = {m["name"]: m["head"] for m in B["metrics"]}
FAST = CARD[f"v{VER}_fast_cpu"]
REF = CARD["v0110_open_benchmarks"]          # other tools on the open remote-homology tasks
THREADS = CARD["hardware"]["cpu_threads"]
N_SPROT = CARD["v0110_open_benchmarks"]["sprot_558k_index"]["n_targets"]

# ------------------------------------------------------------------ style
C_DEF, C_FAST = "#0B1F5C", "#1D4ED8"
C_FS, C_DU, C_DS, C_MM = "#475569", "#94A3B8", "#CBD5E1", "#E9EEF4"
INK, SUB, RULE, EDGE = "#0F172A", "#475569", "#E2E8F0", "#94A3B8"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "mathtext.fontset": "dejavusans",
    "font.size": 10.5, "axes.edgecolor": EDGE, "axes.linewidth": 0.8,
    "axes.labelcolor": SUB, "xtick.color": SUB, "ytick.color": SUB,
    "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "axes.labelsize": 10,
    "xtick.major.size": 3, "ytick.major.size": 3, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "hatch.linewidth": 0.6,
    "pdf.fonttype": 42,
})
NAME = {"def": "PARALLAX default (ProstT5, 1 GPU)", "fast": f"PARALLAX --fast ({THREADS}-thread CPU)",
        "fs": "Foldseek-ProstT5 (GPU)", "du": "DIAMOND --ultra -F 15", "ds": "DIAMOND --sensitive",
        "mm": "MMseqs2 -s 7.5", "dia": "DIAMOND ultra-sensitive"}
STY = {"def": dict(color=C_DEF), "fast": dict(color=C_FAST), "fs": dict(color=C_FS),
       "du": dict(color=C_DU), "dia": dict(color=C_DU),
       "ds": dict(color=C_DS, edgecolor=EDGE, linewidth=0.6),
       "mm": dict(color=C_MM, edgecolor=EDGE, linewidth=0.6, hatch="////")}

fig = plt.figure(figsize=(14.5, 9.5), dpi=300, facecolor="white")
LX, RX = 0.052, 0.560          # left edges of the two columns
PW = 0.415                     # panel width
TOP_T, TOP_B = 0.968, 0.452    # y of the panel-title lines (top row, bottom row)
NOTE_T = 0.554                 # top of the notes under the top row


def panel_title(x, y, letter, title, sub):
    lines = title.split("\n")
    fig.text(x, y, letter, fontsize=15, fontweight="bold", color=INK, va="baseline")
    for i, line in enumerate(lines):
        fig.text(x + 0.017, y - 0.0225 * i, line, fontsize=12.6, color=INK, va="baseline")
    fig.text(x + 0.017, y - 0.0225 * (len(lines) - 1) - 0.024, sub, fontsize=9.4, color=SUB, va="baseline")


def legend(ax, keys, **kw):
    hs = [Patch(label=NAME[k], **{("facecolor" if a == "color" else a): v for a, v in STY[k].items()}) for k in keys]
    return ax.legend(handles=hs, frameon=False, fontsize=9.0, handlelength=1.3, handleheight=0.9,
                     borderaxespad=0, labelcolor=INK, **kw)


# ================================================================== data: real coding sequences
CDS = FAST["cds_32t_3x"]
TASKS = ["sulfolobus", "syn_300bp", "syn_fs5", "mpneum_c4"]
OPEN = {"sulfolobus": "sulfolobus_cds_vs_sprot", "syn_300bp": "synechocystis_300bp_vs_sprot",
        "syn_fs5": "synechocystis_fs5_vs_sprot", "mpneum_c4": "mpneumoniae_code4_vs_sprot"}
CPU = {"fast": "parallax_fast", "dfast": "diamond_fast", "ds": "diamond_sensitive", "dsF": "diamond_sensitive_F15",
       "mm": "mmseqs2_s7.5", "dultra": "diamond_ultra", "du": "diamond_ultra_F15"}
assert set(CPU.values()) == set(CDS)          # every CPU search in the matched run is plotted


def mean(v):
    return float(np.mean(v))


def cpu_mean(tool, field):
    return mean([CDS[CPU[tool]][t][field] for t in TASKS])


PT = {k: dict(wall=cpu_mean(k, "wall_s_med"), disc=cpu_mean(k, "disc_1e5"), ram=cpu_mean(k, "vmhwm_mb_med") / 1000)
      for k in CPU}
# the release metrics file and the matched-run table must agree on the fast mode
assert abs(PT["fast"]["wall"] - MET["fast_cpu.cds_32t.mean_wall_s"]) < 0.02
assert abs(PT["fast"]["disc"] - MET["fast_cpu.cds_32t.mean_disc_1e5"]) < 1e-3
GPU = dict(wall=MET["matched_cds_32t.four_task_mean.wall_s"], disc=MET["open.real_cds_4task.mean_disc_1e5"],
           ram=MET["matched_cds_32t.four_task_mean.vmhwm_mb"] / 1000)

# ================================================================== A  speed against discovery
F, DSF = PT["fast"], PT["dsF"]


def run_range(tool):
    """Four-task mean wall time using each task's fastest and slowest repeat."""
    runs = [CDS[CPU[tool]][t]["wall_runs"] for t in TASKS]
    return mean([min(r) for r in runs]), mean([max(r) for r in runs])


# the title's claims: same speed as --sensitive -F 15 within the repeats, higher mean yield than two tools
(f_lo, f_hi), (d_lo, d_hi) = run_range("fast"), run_range("dsF")
assert abs(F["wall"] / DSF["wall"] - 1) < 0.02 and f_lo < DSF["wall"] < f_hi and d_lo < F["wall"] < d_hi
assert F["disc"] > PT["ds"]["disc"] and F["disc"] > PT["mm"]["disc"]
# the note's claims
above = sorted((k for k in CPU if PT[k]["disc"] > F["disc"]), key=lambda k: PT[k]["wall"])
assert above == ["dsF", "du"]
slow = PT["du"]["wall"] / F["wall"]
NOFS = [t for t in TASKS if t != "syn_fs5"]
for k in ("ds", "mm"):          # without the frameshifted reads the three tools are level
    assert abs(mean([CDS[CPU["fast"]][t]["disc_1e5"] - CDS[CPU[k]][t]["disc_1e5"] for t in NOFS])) < 0.01

panel_title(LX - 0.035, TOP_T, "a",
            "No GPU: on average --fast matches DIAMOND --sensitive -F 15 speed\n"
            "and beats --sensitive and MMseqs2 on yield",
            f"Mean of {len(TASKS)} real coding-sequence searches against {N_SPROT // 1000}k Swiss-Prot proteins, {THREADS} CPU threads each")
axA = fig.add_axes([LX, 0.607, PW, 0.283])
axA.set_xscale("log")
axA.set_xlim(2.0, 190)
axA.set_ylim(0.295, 0.625)
axA.set_xticks([2, 5, 10, 20, 50, 100], ["2", "5", "10", "20", "50", "100"])
axA.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
axA.set_yticks(np.arange(0.30, 0.61, 0.05))
axA.grid(color=RULE, lw=0.7, zorder=0)
axA.set_axisbelow(True)
axA.set_xlabel("Mean wall time per search (s, log scale)   \u2190 faster")
axA.set_ylabel("Queries with a hit at E \u2264 1e-5  (\u2191 better)")
# best CPU yield within each time budget
front, best = [], -1.0
for k in sorted(CPU, key=lambda k: PT[k]["wall"]):
    if PT[k]["disc"] > best:
        front.append(k)
        best = PT[k]["disc"]
assert front == ["dfast", "ds", "mm", "fast", "dsF", "du"]
axA.step([PT[k]["wall"] for k in front], [PT[k]["disc"] for k in front], where="post",
         color=C_FAST, lw=1.0, ls=(0, (4, 3)), alpha=0.55, zorder=2)
# tool: label, x offset of the text, y offset of its first baseline (points), alignment
LBL = {"dfast": ("DIAMOND --fast", -2, 21, "left"), "ds": ("DIAMOND --sensitive", -10, -13, "right"),
       "mm": ("MMseqs2 -s 7.5", 6, -17.9, "left"), "dsF": ("DIAMOND --sensitive -F 15", 34, 40, "right"),
       "dultra": ("DIAMOND --ultra", 9, 2.5, "left"), "du": ("DIAMOND --ultra -F 15", 9, 2.5, "left")}


def numbers(p):
    return f"{p['wall']:.1f} s \u00b7 {p['disc']:.3f} \u00b7 {p['ram']:.1f} GB"


def two_lines(p, lab, dx, dy, ha, color):
    for text, y in ((lab, dy), (numbers(p), dy - 11.3)):
        axA.annotate(text, (p["wall"], p["disc"]), xytext=(dx, y), textcoords="offset points", ha=ha, va="baseline",
                     fontsize=8.8, color=color, zorder=7)


for k, (lab, dx, dy, ha) in LBL.items():
    axA.scatter(PT[k]["wall"], PT[k]["disc"], s=56, color=C_FS, edgecolor="white", lw=0.8, zorder=6 if k == "dsF" else 4)
    two_lines(PT[k], lab, dx, dy, ha, SUB)
# the two level points overlap: the DIAMOND dot is drawn on top, and a leader ties it to its label
axA.annotate("", (DSF["wall"], DSF["disc"]), xytext=(0, 26), textcoords="offset points",
             arrowprops=dict(arrowstyle="-", color=C_FS, lw=0.8, shrinkA=0, shrinkB=4), zorder=6)
axA.scatter(F["wall"], F["disc"], s=190, color=C_FAST, edgecolor="white", lw=1.2, zorder=5)
axA.annotate("PARALLAX --fast", (F["wall"], F["disc"]), xytext=(-12, 3), textcoords="offset points",
             ha="right", va="bottom", fontsize=11, fontweight="bold", color=C_FAST)
axA.annotate(numbers(F), (F["wall"], F["disc"]),
             xytext=(-12, 1), textcoords="offset points", ha="right", va="top", fontsize=9, color=C_FAST)
axA.scatter(GPU["wall"], GPU["disc"], s=90, marker="D", facecolor="white", edgecolor=C_DEF, lw=1.6, zorder=5)
two_lines(GPU, "PARALLAX default (ProstT5, 1 GPU)", 11, 2.5, "left", C_DEF)
fig.text(LX, NOTE_T,
         f"Filled dots ran on one matched {THREADS}-thread CPU-only host; open diamond (ProstT5, 1 GPU) ran on a\n"
         f"separate 1\u00d7 H100 + {THREADS}-thread host. Labels: time \u00b7 yield \u00b7 peak RAM. Dashed: best CPU yield per time budget.\n"
         f"DIAMOND finds slightly more with -F 15: --sensitive {DSF['disc']:.3f} in the same time, --ultra {PT['du']['disc']:.3f} in "
         f"{slow:.1f}\u00d7 the time.\n"
         "The mean lead over --sensitive and MMseqs2 comes from the frameshifted reads (panel b).",
         fontsize=8.6, color=SUB, linespacing=1.4, va="top")

# ================================================================== B  per-task discovery
TLAB = [("sulfolobus", r"$\mathit{Sulfolobus}$" + "\nfull-length genes"),
        ("syn_300bp", r"$\mathit{Synechocystis}$" + "\n300 bp reads"),
        ("syn_fs5", r"$\mathit{Synechocystis}$" + "\n5% frameshifts"),
        ("mpneum_c4", r"$\mathit{M.\,pneumoniae}$" + "\ngenetic code 4")]
TOOLS_B = ["def", "fast", "du", "ds", "mm"]


def disc(task, tool):
    if tool == "def":
        return MET[f"open.{OPEN[task]}.disc_rate_1e5"]
    return CDS[CPU[tool]][task]["disc_1e5"]


assert all(disc(t, "def") > max(disc(t, k) for k in CPU) for t in TASKS)          # against every CPU search
assert disc("syn_fs5", "fast") - max(disc("syn_fs5", "ds"), disc("syn_fs5", "mm")) > 0.10
assert disc("syn_fs5", "fast") > disc("syn_fs5", "dsF")
NQ = {t: REF["cds_incumbents"][OPEN[t]]["diamond_ultra"]["n_queries"] for t in TASKS}
assert NQ["syn_300bp"] == NQ["syn_fs5"]
panel_title(RX - 0.035, TOP_T, "b",
            "Default mode finds the most on all 4; --fast withstands frameshifts",
            f"Fraction of queries with a hit at E \u2264 1e-5 against {N_SPROT // 1000}k Swiss-Prot proteins, higher is better")
axB = fig.add_axes([RX, 0.607, PW, 0.283])
bw = 0.16
for gi, (t, _) in enumerate(TLAB):
    x0 = gi - bw * (len(TOOLS_B) - 1) / 2
    for bi, k in enumerate(TOOLS_B):
        v = disc(t, k)
        axB.bar(x0 + bi * bw, v, bw * 0.92, zorder=3, **STY[k])
        if k in ("def", "fast"):
            axB.text(x0 + bi * bw, v - 0.015, f"{v:.3f}", ha="center", va="top", fontsize=8.6, rotation=90,
                     fontweight="bold", color="white", zorder=4)
axB.set_xticks(range(len(TLAB)), [l for _, l in TLAB], fontsize=9, color=INK)
axB.tick_params(axis="x", length=0, pad=5)
axB.set_ylim(0, 0.92)
axB.set_yticks(np.arange(0, 0.71, 0.1))
axB.set_ylabel("Queries with a hit at E \u2264 1e-5")
axB.grid(axis="y", color=RULE, lw=0.7, zorder=0)
axB.set_axisbelow(True)
axB.set_xlim(-0.55, len(TLAB) - 0.45)
legend(axB, TOOLS_B, loc="upper left", ncol=3, columnspacing=1.4, bbox_to_anchor=(0.0, 1.0))
fig.text(RX, NOTE_T,
         f"With 5% frameshifts --fast keeps {disc('syn_fs5', 'fast'):.3f}, level with DIAMOND --sensitive -F 15 ({disc('syn_fs5', 'dsF'):.3f}, not drawn);\n"
         f"DIAMOND --sensitive and MMseqs2 drop to {disc('syn_fs5', 'ds'):.3f} and {disc('syn_fs5', 'mm'):.3f}.\n"
         f"Queries: {NQ['sulfolobus']:,} $\\mathit{{Sulfolobus}}$, {NQ['syn_fs5']:,} per $\\mathit{{Synechocystis}}$ set, "
         f"{NQ['mpneum_c4']:,} $\\mathit{{M.\\,pneumoniae}}$.",
         fontsize=8.6, color=SUB, linespacing=1.4, va="top")

# ================================================================== C  remote homology
RH = [("scope40_208", "scope_bp", "SCOPe40 2.08\nproteins"), ("cath40_blastp", "cath_bp", "CATH40\nproteins"),
      ("cath40_blastx_full", "cath_bx", "CATH40\nfull-length DNA"), ("cath40_blastx_300bp", "cath_300", "CATH40\n300 bp reads"),
      ("cath40_blastx_ont_fs5", "cath_fs5", "CATH40 long reads,\n5% frameshifts"),
      ("cath40_blastx_150bp", "cath_150", "CATH40\n150 bp reads")]
CI, SI = REF["cath40_incumbents"], REF["scope40_208_incumbents"]


def auc(task, fkey, tool):
    if tool == "def":
        return MET[f"open.{task}.auc1_superfamily"]
    if tool == "fast":
        return FAST["structural"][fkey]["sf"]
    if task == "scope40_208":
        return SI[{"fs": "foldseek_prostt5_gpu", "dia": "diamond_2_2_9_ultra"}[tool]]["auc1_superfamily"]
    row = CI[task]
    if tool == "fs":
        return row["foldseek_prostt5_gpu"]["auc1_superfamily"] if "foldseek_prostt5_gpu" in row else None
    return row.get("diamond_ultra_F15", row["diamond_ultra"])["auc1_superfamily"]   # -F 15 exists for DNA queries only


TOOLS_C = ["def", "fs", "dia", "fast"]
for t, f, _ in RH:
    assert auc(t, f, "def") > max(v for v in (auc(t, f, k) for k in TOOLS_C[1:]) if v is not None), t
panel_title(LX - 0.035, TOP_B, "c", f"Remote homology: default mode leads every tool on all {len(RH)} tasks",
            "Superfamily sensitivity up to the first false positive (AUC1) \u00b7 --fast trades this reach for speed")
axC = fig.add_axes([LX, 0.165, PW, 0.225])
bw = 0.19
for gi, (t, f, _) in enumerate(RH):
    x0 = gi - bw * (len(TOOLS_C) - 1) / 2
    for bi, k in enumerate(TOOLS_C):
        v = auc(t, f, k)
        if v is None:
            continue
        axC.bar(x0 + bi * bw, v, bw * 0.92, zorder=3, **STY[k])
        if k == "def":
            axC.text(x0 + bi * bw + bw * 0.1, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=9.2,
                     fontweight="bold", color=C_DEF)
axC.set_xticks(range(len(RH)), [l for *_, l in RH], fontsize=8.4, color=INK)
axC.tick_params(axis="x", length=0, pad=5)
axC.set_ylim(0, 0.70)
axC.set_yticks(np.arange(0, 0.71, 0.1))
axC.set_ylabel("Superfamily AUC1")
axC.grid(axis="y", color=RULE, lw=0.7, zorder=0)
axC.set_axisbelow(True)
axC.set_xlim(-0.55, len(RH) - 0.45)
legend(axC, TOOLS_C, loc="upper right", ncol=1)
B2 = CARD["blind_holdout"]["blind2_chr3_rare_event_eves"]["diamond_ultra_fs15"]
EF = FAST["eve"]["blind2_pure_eve"]
fig.text(LX, 0.062,
         f"Viral fossils on a held-out chromosome ({B2['n_eve_pos']} in {B2['n_contigs']} contigs), recall at E \u2264 1e-5 / AUPRC / false positives per Mb:\n"
         f"     default {MET['blind2_eve.recall_1e5']:.3f} / {MET['blind2_eve.auprc']:.3f} / {MET['blind2_eve.fp_per_mb_1e5']:.2f}"
         f"   \u00b7   --fast on CPU {EF['rec_1e5']:.3f} / {EF['auprc']:.3f} / {EF['fp_mb']:.2f}\n"
         f"Decoy hits at E \u2264 1e-3, default vs Foldseek-ProstT5: CATH40 {MET['open.cath40_blastp.decoys_at_1e3']} vs "
         f"{CI['cath40_blastp']['foldseek_prostt5_gpu']['decoys_at_1e-3']}; SCOPe40 {MET['open.scope40_208.decoys_at_1e3']} vs "
         f"{SI['foldseek_prostt5_gpu']['decoys_at_1e-3']}.\n"
         "Foldseek-ProstT5 searches proteins only. DIAMOND runs with -F 15 on DNA queries.",
         fontsize=8.6, color=SUB, linespacing=1.4, va="center")

# ================================================================== D  null calibration
N_RS = CARD["v0111_open_benchmarks"]["pack_nulls"]["role_swap_bp"]["N"]
EXPECT = N_RS * (1 - math.exp(-0.1))          # queries expected to show a chance hit at E <= 0.1
FN = FAST["nulls"]
RS = [("Default, protein", MET["null.role_swap_cath40_bp_fp_0.1"], C_DEF),
      ("Default, DNA", MET["null.role_swap_cath40_bx_fp_0.1"], C_DEF),
      ("--fast, protein", FN["RS_bp"]["k_0.1"], C_FAST),
      ("--fast, DNA", FN["RS_bx"]["k_0.1"], C_FAST)]
LO, HI = 0.5, 1.5
assert all(LO < k / EXPECT < HI for _, k, _ in RS)

# structureless queries (dinucleotide-shuffled) at growing database size
SIZES = [("5k", "5k", "struct_5k"), ("15k", None, "struct_15k"),
         ("558k \u00b7 204M aa", "558k_204M", "struct_558k"), ("1.1M \u00b7 408M aa", "1.1M_408M_2block", "struct_1.1M_2b")]


def default_fp(tag):
    if tag is None:
        return None, None
    e3 = MET[f"null.struct_{tag}_dinuc_fp_1e3"]
    assert e3 == 0
    return e3, 0                                          # zero at 1e-3 is zero at 1e-5


ROWS = [(lab, default_fp(d), (FN[f]["k_1e3"], FN[f]["k_1e5"])) for lab, d, f in SIZES]
assert all(r[1][1] in (0, None) and r[2][1] == 0 for r in ROWS)          # the title's claim
n_def = sum(r[1][1] is not None for r in ROWS)
# queries per database size: the same number in both modes and at every size
NMET = {m["name"]: m.get("n") for m in B["metrics"]}
N_ST = {NMET[f"fast_cpu.null.{f}.fp_1e3"] for *_, f in SIZES} | {
    CARD["v0111_open_benchmarks"]["structureless_3sizes"][f"{d}_dinuc_2k"]["N"] for _, d, _ in SIZES if d}
assert len(N_ST) == 1
N_ST = N_ST.pop()
panel_title(RX - 0.035, TOP_B, "d", "Calibrated E-values; zero structureless queries hit at E \u2264 1e-5",
            "Left: real proteins against reversed sequences. Right: structureless queries, growing databases")
axD = fig.add_axes([RX + 0.085, 0.215, 0.125, 0.170])
axD.axvspan(LO, HI, color="#EFF6FF", zorder=0)
axD.axvline(1.0, color=EDGE, lw=1.0, zorder=1)
for i, (lab, k, c) in enumerate(RS):
    y = len(RS) - 1 - i
    r = k / EXPECT
    lo, hi = chi2.ppf(0.025, 2 * k) / 2 / EXPECT, chi2.ppf(0.975, 2 * k + 2) / 2 / EXPECT
    axD.plot([lo, hi], [y, y], color=c, lw=1.6, zorder=3, solid_capstyle="round")
    axD.scatter(r, y, s=58, color=c, edgecolor="white", lw=0.8, zorder=4)
    axD.text(hi + 0.06, y, f"{r:.2f}\u00d7", va="center", ha="left", fontsize=9.4, fontweight="bold", color=c)
axD.set_yticks(range(len(RS)), [r[0] for r in RS][::-1], fontsize=9, color=INK)
axD.tick_params(axis="y", length=0, pad=6)
axD.set_ylim(-0.6, len(RS) - 0.4)
axD.set_xlim(0, 2.0)
axD.set_xticks([0, 0.5, 1.0, 1.5, 2.0], ["0", "0.5", "1", "1.5", "2"])
axD.set_xlabel("Observed / expected\nchance hits at E \u2264 0.1")
axD.spines["left"].set_visible(False)
fig.text(RX, 0.062, f"Left: {N_RS:,} queries per test (95% Poisson intervals). Shaded band: {LO}\u00d7 to {HI}\u00d7 of the expected count.\n"
         f"Right: {N_ST:,} dinucleotide-shuffled queries per database size; 1.1M database searched as 2 blocks.\n"
         + ("\u2013: not measured at this size in default mode." if n_def < len(ROWS) else ""),
         fontsize=8.6, color=SUB, linespacing=1.4, va="center")

# table
TX = RX + 0.240
TW = RX + PW - TX
axT = fig.add_axes([TX, 0.160, TW, 0.240])
axT.axis("off")
axT.set_xlim(0, 1)
axT.set_ylim(0, 1)
COLX = [0.47, 0.63, 0.80, 0.96]
axT.text(0.0, 1.0, "Structureless queries: hits at\nE \u2264 1e-3 and E \u2264 1e-5", fontsize=9.6, color=INK, va="top", linespacing=1.3)
axT.text((COLX[0] + COLX[1]) / 2, 0.78, "Default", ha="center", fontsize=9.4, fontweight="bold", color=C_DEF)
axT.text((COLX[2] + COLX[3]) / 2, 0.78, "--fast", ha="center", fontsize=9.4, fontweight="bold", color=C_FAST)
for x, h in zip(COLX, ["1e-3", "1e-5"] * 2):
    axT.text(x, 0.70, h, ha="center", fontsize=8.2, color=SUB)
axT.text(0.0, 0.70, "Database size", ha="left", fontsize=8.2, color=SUB)
axT.plot([0, 1], [0.655, 0.655], color=EDGE, lw=0.8)
for i, (lab, d, f) in enumerate(ROWS):
    y = 0.57 - i * 0.135
    axT.text(0.0, y, lab, ha="left", va="center", fontsize=9, color=INK)
    for x, v, strong in zip(COLX, [d[0], d[1], f[0], f[1]], [False, True, False, True]):
        axT.text(x, y, "\u2013" if v is None else f"{v}", ha="center", va="center", fontsize=10.5,
                 fontweight="bold" if strong and v is not None else "normal",
                 color=SUB if v is None else (INK if strong else SUB))
    if i < len(ROWS) - 1:
        axT.plot([0, 1], [y - 0.0675, y - 0.0675], color=RULE, lw=0.7)

fig.savefig(ARGS.out, dpi=300, facecolor="white")
fig.savefig(os.path.splitext(ARGS.out)[0] + ".pdf", facecolor="white")
print("saved", ARGS.out)
