#!/usr/bin/env python3
"""Master benchmark plate for the PARALLAX v0.16.0 README (2 x 2 panels).

Every plotted or printed number is read at run time from
  1. the release metrics file (this release beside the previous one),
  2. benchmarks/scorecard.json in the repository (default mode, --fast CPU runs, other tools).
Nothing is typed by hand, and every claim in a title or note is asserted against the data.

    python make_master_benchmarks_v0160.py --bench metrics.json \\
        [--scorecard ../benchmarks/scorecard.json] [--out fig_master_benchmarks_v0160.png]
"""
import argparse
import json
import math
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle
from scipy.stats import chi2

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--bench", required=True, help="release metrics file")
ap.add_argument("--scorecard", default=os.path.join(HERE, "..", "benchmarks", "scorecard.json"))
ap.add_argument("--out", default=os.path.join(HERE, "fig_master_benchmarks_v0160.png"),
                help="PNG path; a PDF twin is saved beside it")
ARGS = ap.parse_args()

B = json.load(open(ARGS.bench))
CARD = json.load(open(ARGS.scorecard))
MET = {m["name"]: m["head"] for m in B["metrics"]}
BASE = {m["name"]: m["base"] for m in B["metrics"]}
NMET = {m["name"]: m.get("n") for m in B["metrics"]}
REL, PREV = B["head_version"], B["base_version"]          # this release and the one before it
NEW = CARD[f"v{REL}_default_structural"]     # default mode of this release
assert NEW["version"] == REL
# --fast did not change in this release: its newest measured block is the previous version's, declared bit-exact
FASTVER = max((m.group(1) for m in (re.fullmatch(r"v([\d.]+)_fast_cpu", k) for k in CARD) if m),
              key=lambda v: [int(x) for x in v.split(".")])
FAST = CARD[f"v{FASTVER}_fast_cpu"]
assert FASTVER == PREV == FAST["version"]
assert "100% SHA-256 bit-exact" in NEW[f"fast_cpu_parity_vs_v{PREV.replace('.', '')}"]
assert all(MET[n] == BASE[n] for n in MET if n.startswith("fast_cpu."))
REF = CARD["v0110_open_benchmarks"]          # other tools on the open remote-homology tasks
THREADS = CARD["hardware"]["cpu_threads"]
N_SPROT = REF["sprot_558k_index"]["n_targets"]
DIA = FAST["comparator_versions"]["diamond"].split()[-1]          # one DIAMOND version in panels a, b and c
assert DIA == CARD["incumbents_versions"]["diamond"]
assert "diamond_" + DIA.replace(".", "_") + "_ultra" in REF["scope40_208_incumbents"]

# ------------------------------------------------------------------ style
C_DEF, C_FAST, C_GHOST = "#0B1F5C", "#1D4ED8", "#9DB8F2"
C_OLD = "#A7B4D6"                           # default mode of the previous release
C_DOT, C_FS = "#475569", "#B0894A"
C_DSF, C_DU, C_DS, C_MM = "#64748B", "#94A3B8", "#CBD5E1", "#F1F5F9"
INK, SUB, RULE, EDGE, SHADE = "#0F172A", "#475569", "#E2E8F0", "#94A3B8", "#EFF4FF"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "mathtext.fontset": "dejavusans",
    "font.size": 10.5, "axes.edgecolor": EDGE, "axes.linewidth": 0.8,
    "axes.labelcolor": SUB, "xtick.color": SUB, "ytick.color": SUB,
    "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "axes.labelsize": 10,
    "xtick.major.size": 3, "ytick.major.size": 3, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
})
NAME = {"def": "PARALLAX default (1 GPU)", "old": f"PARALLAX v{PREV} default", "new": f"PARALLAX v{REL} default (1 GPU)", "fast": f"PARALLAX --fast ({THREADS}-thread CPU)",
        "fs": "Foldseek-ProstT5 (GPU)", "dsF": "DIAMOND --sensitive -F 15", "du": "DIAMOND --ultra -F 15",
        "ds": "DIAMOND --sensitive", "mm": "MMseqs2 -s 7.5", "dia": "DIAMOND ultra-sensitive"}
OUTLINE = dict(edgecolor=EDGE, linewidth=0.7)
STY = {"def": dict(color=C_DEF), "new": dict(color=C_DEF),
       "old": dict(color="white", edgecolor=C_DEF, linewidth=0.9), "fast": dict(color=C_FAST), "fs": dict(color=C_FS), "dsF": dict(color=C_DSF),
       "du": dict(color=C_DU), "dia": dict(color=C_DU), "ds": dict(color=C_DS, **OUTLINE),
       "mm": dict(color=C_MM, **OUTLINE)}
MINUS, TIMES, DOT, LE, DAG = "\u2212", "\u00d7", "\u00b7", "\u2264", "\u2020"

W, H = 14.5, 12.80                       # inches; vertical positions below are inches from the top
fig = plt.figure(figsize=(W, H), dpi=300, facecolor="white")
LX, RX, PW = 0.052, 0.560, 0.415        # left edges of the two columns, panel width


def yy(inches):
    return 1 - inches / H


def axes(x, top, bottom, w):
    return fig.add_axes([x, yy(bottom), w, (bottom - top) / H])


def panel_title(x, top, letter, title, sub):
    lines = title.split("\n")
    fig.text(x, yy(top), letter, fontsize=15, fontweight="bold", color=INK, va="baseline")
    for i, line in enumerate(lines):
        fig.text(x + 0.017, yy(top + 0.235 * i), line, fontsize=12.6, color=INK, va="baseline")
    fig.text(x + 0.017, yy(top + 0.235 * (len(lines) - 1) + 0.25), sub, fontsize=9.5, color=SUB, va="baseline")


def note(x, top, lines):
    t = fig.text(x, yy(top), "\n".join(lines), fontsize=8.9, color=SUB, linespacing=1.42, va="top")
    right = t.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted()).x1
    if right > x + PW + 0.004:                # a note stays within its panel's width
        for s in lines:
            w = fig.text(x, 0, s, fontsize=8.9).get_window_extent(fig.canvas.get_renderer()).width / fig.bbox.width
            print(f"{w - PW - 0.004:+.4f}  {s}")
        raise SystemExit("note too wide")


def legend(ax, keys, **kw):
    hs = [Patch(label=NAME[k], **{("facecolor" if a == "color" else a): v for a, v in STY[k].items()}) for k in keys]
    return ax.legend(handles=hs, facecolor="white", edgecolor="none", framealpha=1, fontsize=9.0, handlelength=1.3, handleheight=0.9,
                     borderaxespad=0, labelcolor=INK, **kw)


def mean(v):
    return float(np.mean(v))


def close(a, b, tol):
    assert abs(a - b) <= tol, (a, b)


# ================================================================== data: real coding sequences
CDS = FAST["cds_32t_3x"]
TASKS = ["sulfolobus", "syn_300bp", "syn_fs5", "mpneum_c4"]
OPEN = {"sulfolobus": "sulfolobus_cds_vs_sprot", "syn_300bp": "synechocystis_300bp_vs_sprot",
        "syn_fs5": "synechocystis_fs5_vs_sprot", "mpneum_c4": "mpneumoniae_code4_vs_sprot"}
tag = "parallax_v" + "{}" + "_fast"
CPU = {"fast": tag.format(FASTVER.replace(".", "")),
       "dfast": "diamond_fast", "ds": "diamond_sensitive", "dsF": "diamond_sensitive_F15",
       "mm": "mmseqs2_s75", "dultra": "diamond_ultra", "du": "diamond_ultra_F15"}
OTHERS = ["dfast", "ds", "dsF", "mm", "dultra", "du"]
# every search in the matched run is plotted, except the --fast release before the current code
(OLDFAST,) = set(CDS) - set(CPU.values())
assert re.fullmatch(r"parallax_v\d+_fast", OLDFAST)


def cpu_mean(tool, field, tasks=TASKS):
    return mean([CDS[CPU[tool]][t][field] for t in tasks])


def runs(tool, task):
    return CDS[CPU[tool]][task]["wall_repeats_s"]


def repeat_means(tool):
    """Four-task mean wall time of each repeat."""
    return [mean(r) for r in zip(*(runs(tool, t) for t in TASKS))]


PT = {k: dict(wall=CDS[CPU[k]]["_summary"]["mean_wall_s"], disc=cpu_mean(k, "disc_1e5"),
              ram=CDS[CPU[k]]["_summary"]["mean_hwm_mb"]) for k in CPU}
for k in CPU:                                 # the summary rows are the means and medians of the runs they summarise
    close(PT[k]["wall"], cpu_mean(k, "wall_med_s"), 0.006)
    close(PT[k]["disc"], CDS[CPU[k]]["_summary"]["mean_disc_1e5"], 1e-4)
    close(PT[k]["ram"], float(np.median(CDS[CPU[k]]["_summary"]["mean_hwm_repeats_mb"])), 0.06)
    for t in TASKS:
        close(CDS[CPU[k]][t]["wall_med_s"], float(np.median(runs(k, t))), 0.006)
# the release metrics file must carry this release's numbers
close(PT["fast"]["wall"], MET["fast_cpu.cds_32t.mean_wall_s"], 0.006)
close(PT["fast"]["ram"], MET["fast_cpu.cds_32t.mean_vmhwm_mb"], 0.06)
close(PT["fast"]["disc"], MET["fast_cpu.cds_32t.mean_disc_1e5"], 1e-4)
for t in TASKS:
    close(CDS[CPU["fast"]][t]["wall_med_s"], MET[f"fast_cpu.cds_32t.{t}.wall_s"], 0.006)
    close(CDS[CPU["fast"]][t]["disc_1e5"], MET[f"fast_cpu.cds_32t.{t}.disc_1e5"], 1e-4)
# default mode: this release and the previous one, matched runs in one GPU container
M3, NCDS, NOPEN = NEW["matched_3x_h100"], NEW["open_cds_4task"], NEW["open_structural"]
MKEY = "matched_cds_32t.four_task_mean."
GPU = dict(wall=M3["four_task_mean_wall_s"], disc=mean([NCDS[t]["disc_1e5"] for t in TASKS]), ram=M3["four_task_mean_vmhwm_mb"])
OLD = dict(wall=M3["four_task_mean_wall_base_s"], disc=BASE["open.real_cds_4task.mean_disc_1e5"], ram=BASE[MKEY + "vmhwm_mb"])
close(GPU["wall"], MET[MKEY + "wall_s"], 5e-3)
close(GPU["ram"], MET[MKEY + "vmhwm_mb"], 5e-2)
close(GPU["disc"], MET["open.real_cds_4task.mean_disc_1e5"], 1e-4)
close(GPU["disc"], NEW["open_cds_mean_disc_1e5"], 1e-4)
close(OLD["wall"], BASE[MKEY + "wall_s"], 5e-3)
for t in TASKS:
    close(NCDS[t]["disc_1e5"], MET[f"open.{OPEN[t]}.disc_rate_1e5"], 5e-5)
GRUN = {(who, f): next(m for m in B["metrics"] if m["name"] == MKEY + f)[f"{who}_runs"]
        for who in ("base", "head") for f in ("wall_s", "vmhwm_mb")}
(N_GPU,) = {len(v) for v in GRUN.values()}
VRAM, VRAM_OLD = M3["four_task_mean_vram_mb"], BASE[MKEY + "peak_vram_mb"]
close(VRAM, MET[MKEY + "peak_vram_mb"], 5e-3)
F = PT["fast"]
N_OURS, N_OTHER = ({len(runs(k, t)) for k in ks for t in TASKS} for ks in (("fast",), OTHERS))
assert len(N_OURS) == len(N_OTHER) == 1
N_OURS, N_OTHER = N_OURS.pop(), N_OTHER.pop()
assert re.search(rf"\b{N_OURS}x interleaved v{re.escape(FASTVER)}\b", FAST["host_note"])
assert f"{N_OTHER}x interleaved DIAMOND {DIA}" in FAST["host_note"]

# ================================================================== a  speed against discovery
SENS = ["mm", "ds", "dsF", "dultra", "du"]    # every search except DIAMOND --fast, which is quicker and finds far less
assert set(OTHERS) - set(SENS) == {"dfast"}
for k in SENS:                                # the title: quicker and lighter than each of them, on every task and in every run
    for t in TASKS:
        assert max(runs("fast", t)) < min(runs(k, t)), (k, t)
        assert max(CDS[CPU["fast"]][t]["hwm_repeats_mb"]) < min(CDS[CPU[k]][t]["hwm_repeats_mb"]), (k, t)
assert sorted(k for k in OTHERS if PT[k]["disc"] > F["disc"]) == ["dsF", "du"]          # the title: only -F 15 finds more
assert PT["dfast"]["wall"] < F["wall"] and PT["dfast"]["disc"] < F["disc"] - 0.1
# the note: the lead in yield over the other searches comes from the frameshifted reads
BEATEN = ["mm", "ds", "dultra"]
NOFS = [t for t in TASKS if t != "syn_fs5"]
D3 = {k: cpu_mean(k, "disc_1e5", NOFS) for k in ["fast"] + BEATEN}
assert D3["ds"] < D3["fast"] < D3["mm"] < D3["dultra"] and D3["dultra"] - D3["fast"] < 0.01
# the note: the narrowest lead over each of them is on the full-length genes
SW = {k: CDS[CPU[k]]["sulfolobus"]["wall_med_s"] for k in ["fast"] + SENS}
LEAD = {(k, t): CDS[CPU[k]][t]["wall_med_s"] / CDS[CPU["fast"]][t]["wall_med_s"] for k in SENS for t in TASKS}
assert all(min(TASKS, key=lambda t: LEAD[k, t]) == "sulfolobus" for k in SENS)
CLOSEST = sorted(SENS, key=SW.get)[:3]         # the three searches the note names, nearest first
assert min(LEAD, key=LEAD.get) == ("ds", "sulfolobus") and CLOSEST[0] == "ds" and set(CLOSEST) == {"ds", "dsF", "mm"}
# the note: that lead also holds at 8 threads, in every one of the matched runs
R8 = {k: FAST["cds_8t"][CPU[k]]["sulfolobus"]["wall_repeats_s"] for k in ("fast", "ds")}
T8 = {k: FAST["cds_8t"][CPU[k]]["sulfolobus"]["wall_s"] for k in R8}
for k in R8:
    close(T8[k], float(np.median(R8[k])), 5e-4)
close(T8["fast"], MET["fast_cpu.laptop_8t.sulfolobus.wall_s"], 5e-4)
N_8T = {len(v) for v in R8.values()}
assert len(N_8T) == 1 and max(R8["fast"]) < min(R8["ds"])
N_8T = N_8T.pop()
# the inset: what this release costs in default mode, slower and heavier than the previous one in every run
assert min(GRUN["head", "wall_s"]) > max(GRUN["base", "wall_s"]) and min(GRUN["head", "vmhwm_mb"]) > max(GRUN["base", "vmhwm_mb"])
for who, p in (("base", OLD), ("head", GPU)):
    close(p["wall"], float(np.median(GRUN[who, "wall_s"])), 6e-3)
    close(p["ram"], float(np.median(GRUN[who, "vmhwm_mb"])), 6e-2)
UP_T, UP_M, UP_D = GPU["wall"] / OLD["wall"] - 1, GPU["ram"] / OLD["ram"] - 1, 100 * (GPU["disc"] - OLD["disc"])
DROP = [100 * (BASE[f"open.{OPEN[t]}.disc_rate_1e5"] - NCDS[t]["disc_1e5"]) for t in TASKS]      # per task, in points
assert UP_T > 0 and UP_M > 0 and UP_D < 0 and min(DROP) > 0
# the dagger: peak RAM depends on an allocator setting and on the E-value cut-off
assert FAST["cds_command"] == f"blastx --fast -e 1e-3 -k 500 --threads {THREADS} (MALLOC_ARENA_MAX=4)"
XM = FAST["extra_memory_checks"]
V = "v" + FASTVER.replace(".", "")[1:]            # key of this release in that block
UNSET = {"mean": XM["e1e3_default_glibc"][f"{V}_hwm_med"], "sulfo": XM["sulfo_default_glibc"][f"{V}_hwm_med"],
         "e10": XM["e10_default_glibc"][f"{V}_hwm_med"]}
for k, n in (("mean", "mean_vmhwm_e1e3_default_glibc_mb"), ("sulfo", "sulfolobus.default_glibc_vmhwm_mb"),
             ("e10", "mean_vmhwm_e10_default_glibc_mb")):
    close(UNSET[k], MET[f"fast_cpu.cds_32t.{n}"], 0.06)
# index building
MK = FAST["makedb_558k"]
close(MK["wall_s"], MET["fast_cpu.makedb_558k.wall_s"], 0.006)
close(MK["vmhwm_mb"], MET["fast_cpu.makedb_558k.vmhwm_mb"], 0.06)
assert "x86-64 AVX2" in FAST["host_note"]


def secs(v):
    return f"{v:.2f} s"


def ram(mb):
    return f"{mb:.1f} MB" if mb < 1000 else f"{mb / 1000:.2f} GB"


def numbers(p):
    return f"{secs(p['wall'])} {DOT} {p['disc']:.3f} {DOT} {ram(p['ram'])}"


panel_title(LX - 0.035, 0.33, "a",
            f"No GPU: on all {len(TASKS)} tasks --fast is faster and uses less RAM{DAG} than every\n"
            "sensitive DIAMOND or MMseqs2 search; only -F 15 finds more on average",
            f"Mean of {len(TASKS)} real coding-sequence searches against {N_SPROT // 1000}k Swiss-Prot proteins, "
            f"{THREADS} CPU threads each")
axA = axes(LX, 1.02, 4.12, PW)
XL, YL = (1.6, 160), (0.275, 0.640)
axA.set_xscale("log")
axA.set_xlim(*XL)
axA.set_ylim(*YL)
axA.set_xticks([2, 5, 10, 20, 50, 100], ["2", "5", "10", "20", "50", "100"])
axA.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
axA.set_yticks(np.arange(0.30, 0.61, 0.05))
axA.grid(color=RULE, lw=0.7, zorder=0)
axA.set_axisbelow(True)
axA.set_xlabel("Mean wall time per search (s, log scale)   \u2190 faster")
axA.set_ylabel("Queries with a hit at E \u2264 1e-5   (\u2191 better)")
# everything slower than --fast that also finds fewer hits
axA.add_patch(Rectangle((F["wall"], YL[0]), XL[1] - F["wall"], F["disc"] - YL[0], facecolor=SHADE, edgecolor="none",
                        zorder=0.5))
inside = [k for k in OTHERS if PT[k]["wall"] > F["wall"] and PT[k]["disc"] < F["disc"]]
assert sorted(inside) == sorted(BEATEN)
axA.text(XL[1] * 0.965, F["disc"] - 0.0065, "Shaded: slower than --fast, with lower yield", ha="right", va="top",
         fontsize=9.0, color=C_FAST, zorder=3, bbox=dict(facecolor=SHADE, edgecolor="none", pad=0.8))


def label(p, name, dx, dy, ha, color, leader=None, big=False):
    """Two lines of text at an offset in points from the mark; dy is the first baseline, leader the offset of its line's end."""
    lines = [(name, dy, 11 if big else 8.9, big), (numbers(p), dy - (12.6 if big else 11.6), 9.3 if big else 8.9, False)]
    back = SHADE if p in [PT[k] for k in ("ds", "dultra")] else "white"      # hides grid lines behind the text
    if p is PT["mm"]:
        back = "none"                         # this label crosses the edge of the shaded area
    for text, y, size, bold in lines:
        t = axA.annotate(text, (p["wall"], p["disc"]), xytext=(dx, y), textcoords="offset points", ha=ha, va="baseline",
                         fontsize=size, fontweight="bold" if bold else "normal", color=color, zorder=7,
                         bbox=dict(facecolor=back, edgecolor="none", pad=0.6))
        if back == "none":                    # hide the grid lines behind its unshaded and its shaded part
            box = t.get_window_extent(fig.canvas.get_renderer()).transformed(axA.transData.inverted())
            for x0, x1, c in ((box.x0, F["wall"], "white"), (F["wall"], box.x1, SHADE)):
                axA.add_patch(Rectangle((x0, box.y0), x1 - x0, box.height, facecolor=c, edgecolor="none", zorder=0.6))
    if leader:
        axA.annotate("", (p["wall"], p["disc"]), xytext=leader, textcoords="offset points",
                     arrowprops=dict(arrowstyle="-", color=C_DOT, lw=0.8, shrinkA=0, shrinkB=3.2), zorder=4)


LBL = {"dfast": ("DIAMOND --fast", -28, 20, "left", None),
       "mm": ("MMseqs2 -s 7.5", -43, -4.5, "right", (-41, -1.5)),
       "ds": ("DIAMOND --sensitive", 4, -14, "left", None),
       "dultra": ("DIAMOND --ultra", 8, 1, "left", None),
       "dsF": ("DIAMOND --sensitive -F 15", -26, 19.5, "left", None),
       "du": ("DIAMOND --ultra -F 15", -42, 19.5, "left", None)}
assert set(LBL) == set(OTHERS)
for k, (lab, dx, dy, ha, lead) in LBL.items():
    axA.scatter(PT[k]["wall"], PT[k]["disc"], s=36, color=C_DOT, edgecolor="white", lw=0.7, zorder=5)
    label(PT[k], lab, dx, dy, ha, SUB, lead)
axA.scatter(F["wall"], F["disc"], s=150, color=C_FAST, edgecolor="white", lw=1.1, zorder=6)
label(F, "PARALLAX --fast", 17, 26, "right", C_FAST, big=True)
axA.scatter(OLD["wall"], OLD["disc"], s=52, marker="D", facecolor="white", edgecolor=C_OLD, lw=1.4, zorder=7.5)
axA.scatter(GPU["wall"], GPU["disc"], s=80, marker="D", facecolor="white", edgecolor=C_DEF, lw=1.6, zorder=7.6)
label(GPU, NAME["new"], 0, 22, "center", C_DEF)

# inset: every matched default-mode run of the two releases, as time against memory
BX, BY, BW, BH = 0.325, 0.022, 0.655, 0.405          # the box, in fractions of the panel
axA.add_patch(Rectangle((BX, BY), BW, BH, transform=axA.transAxes, facecolor="white", edgecolor=C_OLD, lw=0.9, zorder=8))
axA.text(BX + 0.015, BY + BH - 0.022, f"What the gains in c cost: default mode, {N_GPU} runs per version", transform=axA.transAxes,
         ha="left", va="top", fontsize=8.9, color=C_DEF, zorder=9)
axZ = axA.inset_axes([BX + 0.092, BY + 0.062, 0.335, BH - 0.146], zorder=9)
axZ.set_facecolor("none")
ZX, ZY = (27.3, 33.3), (5850, 6320)
axZ.set_xlim(*ZX)
axZ.set_ylim(*ZY)
axZ.set_xticks([28, 30, 32], ["28 s", "30 s", "32 s"])
axZ.set_yticks([5900, 6100, 6300], ["5.9 GB", "6.1 GB", "6.3 GB"])
axZ.tick_params(labelsize=8.2, pad=2, length=2.5)
for who, p, c, size in (("base", OLD, C_OLD, 46), ("head", GPU, C_DEF, 60)):
    xs, ys = GRUN[who, "wall_s"], GRUN[who, "vmhwm_mb"]
    assert all(ZX[0] < x < ZX[1] and ZY[0] < y < ZY[1] for x, y in zip(xs, ys))
    axZ.scatter(xs, ys, s=13, color=c, linewidth=0, zorder=3)
    axZ.scatter(p["wall"], p["ram"], s=size, marker="D", facecolor="white", edgecolor=c, lw=1.4, zorder=5)
axZ.annotate("", (GPU["wall"], GPU["ram"]), xytext=(OLD["wall"], OLD["ram"]), zorder=4,
             arrowprops=dict(arrowstyle="-|>,head_width=0.2,head_length=0.4", color=C_OLD, lw=1.6, shrinkA=9, shrinkB=10))
for p, v, x, y, ha, va, c in ((GPU, REL, 1.0, 1.02, "right", "top", C_DEF), (OLD, PREV, 1.0, 0.03, "right", "bottom", SUB)):
    axZ.text(x, y, f"v{v}: {secs(p['wall'])} {DOT} {ram(p['ram'])}", transform=axZ.transAxes, ha=ha, va=va, fontsize=8.2,
             color=c, zorder=7)
for i, t in enumerate([f"+{100 * UP_T:.2g}% time", f"+{100 * UP_M:.2g}% RAM", f"{MINUS}{abs(UP_D):.1f} pp yield"]):
    axA.text(BX + 0.450, BY + BH - 0.128 - 0.078 * i, t, transform=axA.transAxes, ha="left", va="center", fontsize=9.4,
             fontweight="bold", color=C_DEF, zorder=9)
SULFO = "$\\mathit{Sulfolobus}$"
note(LX, 4.72, [
    f"Labels: time {DOT} yield {DOT} peak RAM{DAG}. Medians on one x86-64 AVX2 host: {N_OURS} runs of --fast, {N_OTHER} per",
    f"other tool. DIAMOND {DIA}. --fast blastx timed on v{FASTVER} (unchanged; PR #27 edits tblastn/x).",
    f"Diamonds: default mode, other host, 1 GPU, using {VRAM / 1000:.1f} GB of GPU memory (pale: v{PREV}, {VRAM_OLD / 1000:.1f} GB).",
    f"The --fast lead in time is smallest on {SULFO}: {SW['fast']:.1f} s vs {SW['ds']:.1f} (--sensitive), {SW['dsF']:.1f} (same, -F 15)",
    f"and {SW['mm']:.1f} s (MMseqs2). At 8 threads: {T8['fast']:.1f} vs {T8['ds']:.1f} s (--sensitive), {N_8T} runs each.",
    f"--sensitive -F 15 finds {PT['dsF']['disc']:.4f} vs {F['disc']:.4f}. makedb --fast, {N_SPROT // 1000}k proteins: {secs(MK['wall_s'])}, {ram(MK['vmhwm_mb'])}.",
    f"{DAG} CPU runs use -e 1e-3 -k 500, MALLOC_ARENA_MAX=4. Without that setting --fast averages",
    f"{ram(UNSET['mean'])} ({SULFO}: {ram(UNSET['sulfo'])}), and {ram(UNSET['e10'])} at the default -e 10.",
])

# ================================================================== b  per-task discovery
TLAB = [("sulfolobus", r"$\mathit{Sulfolobus}$" + "\nfull-length genes"),
        ("syn_300bp", r"$\mathit{Synechocystis}$" + "\n300 bp reads"),
        ("syn_fs5", r"$\mathit{Synechocystis}$" + "\n5% frameshifts"),
        ("mpneum_c4", r"$\mathit{M.\,pneumoniae}$" + "\ngenetic code 4")]
TOOLS_B = ["def", "fast", "dsF", "du", "ds", "mm"]


def disc(task, tool):
    if tool == "def":
        return NCDS[task]["disc_1e5"]
    return CDS[CPU[tool]][task]["disc_1e5"]


assert all(disc(t, "def") > max(disc(t, k) for k in CPU) for t in TASKS)          # against every CPU search
NO_F15 = ["ds", "dultra", "mm"]
assert disc("syn_fs5", "fast") - max(disc("syn_fs5", k) for k in NO_F15) > 0.10
assert disc("syn_fs5", "du") > disc("syn_fs5", "fast") > disc("syn_fs5", "dsF")
NQ = {t: REF["cds_incumbents"][OPEN[t]]["diamond_ultra"]["n_queries"] for t in TASKS}
assert NQ["syn_300bp"] == NQ["syn_fs5"]
panel_title(RX - 0.035, 0.33, "b", "Default mode finds the most on all 4; --fast withstands frameshifts",
            f"Fraction of queries with a hit at E {LE} 1e-5 against {N_SPROT // 1000}k Swiss-Prot proteins, higher is better")
axB = axes(RX, 1.02, 4.12, PW)
bw = 0.142
for gi, (t, _) in enumerate(TLAB):
    x0 = gi - bw * (len(TOOLS_B) - 1) / 2
    for bi, k in enumerate(TOOLS_B):
        v = disc(t, k)
        axB.bar(x0 + bi * bw, v, bw * 0.92, zorder=3, **STY[k])
        ours = k in ("def", "fast")
        axB.text(x0 + bi * bw + 0.003, v - 0.013, f"{v:.3f}", ha="center", va="top", fontsize=8.6, rotation=90,
                 fontweight="bold" if ours else "normal", color="white" if ours or k == "dsF" else INK, zorder=4)
axB.set_xticks(range(len(TLAB)), [l for _, l in TLAB], fontsize=9.3, color=INK)
axB.tick_params(axis="x", length=0, pad=5)
axB.set_ylim(0, 0.86)
axB.set_yticks(np.arange(0, 0.71, 0.1))
axB.set_ylabel(f"Queries with a hit at E {LE} 1e-5")
axB.grid(axis="y", color=RULE, lw=0.7, zorder=0)
axB.set_axisbelow(True)
axB.set_xlim(-0.52, len(TLAB) - 0.48)
legend(axB, TOOLS_B, frameon=False, loc="upper left", ncol=3, columnspacing=0.8, handletextpad=0.6, bbox_to_anchor=(0.0, 1.0))
note(RX, 4.72, [
    f"Default mode averages {GPU['disc']:.3f}, against {OLD['disc']:.3f} in v{PREV}: {min(DROP):.1f} to {max(DROP):.1f} pp lower on each set.",
    "With 5% frameshifts --fast stays between the two DIAMOND searches that handle them (-F 15).",
    f"The others drop to {min(disc('syn_fs5', k) for k in NO_F15):.2f}\u2013"
    f"{max(disc('syn_fs5', k) for k in NO_F15):.2f} (DIAMOND --ultra without -F 15, not drawn: {disc('syn_fs5', 'dultra'):.3f}).",
    f"Without that set, --ultra ({D3['dultra']:.3f}) and MMseqs2 ({D3['mm']:.3f}) edge out --fast ({D3['fast']:.3f}); "
    f"--sensitive: {D3['ds']:.3f}.",
    f"Queries: {NQ['sulfolobus']:,} $\\mathit{{Sulfolobus}}$, {NQ['syn_fs5']:,} per $\\mathit{{Synechocystis}}$ set, "
    f"{NQ['mpneum_c4']:,} $\\mathit{{M.\\,pneumoniae}}$. DIAMOND {DIA}.",
])

# ================================================================== c  remote homology
TOP2 = 6.50
RH = [("scope40_208", "scope40_208", "SCOPe40 2.08\nproteins"), ("cath40_blastp", "cath40_blastp", "CATH40\nproteins"),
      ("cath40_blastx_full", "cath40_blastx", "CATH40\nfull-length DNA"), ("cath40_blastx_300bp", "cath40_300bp", "CATH40\n300 bp reads"),
      ("cath40_blastx_ont_fs5", "cath40_fs5", "CATH40 reads,\n5% frameshifts"),
      ("cath40_blastx_150bp", "cath40_150bp", "CATH40\n150 bp reads")]
CI, SI = REF["cath40_incumbents"], REF["scope40_208_incumbents"]


def auc(task, fkey, tool):
    if tool == "new":
        v = NOPEN[task]["auc1_superfamily"]
        close(v, MET[f"open.{task}.auc1_superfamily"], 5e-7)
        return v
    if tool == "old":
        return BASE[f"open.{task}.auc1_superfamily"]
    if tool == "fast":
        v = (FAST[fkey] if fkey == "scope40_208" else FAST["cath40"][fkey])["auc1_sf"]
        close(v, MET[f"fast_cpu.{fkey}.auc1_sf"], 5e-5)
        return v
    if task == "scope40_208":
        key = {"fs": "foldseek_prostt5_gpu", "dia": "diamond_" + DIA.replace(".", "_") + "_ultra"}[tool]
        return SI[key]["auc1_superfamily"]
    row = CI[task]
    if tool == "fs":
        return row["foldseek_prostt5_gpu"]["auc1_superfamily"] if "foldseek_prostt5_gpu" in row else None
    return row.get("diamond_ultra_F15", row["diamond_ultra"])["auc1_superfamily"]   # -F 15 exists for DNA queries only


TOOLS_C = ["new", "old", "fs", "dia", "fast"]
GAIN, LEADC, BEST = {}, {}, {}
for t, f, _ in RH:                            # the title, against every tool measured on these tasks
    rivals = {n: r["auc1_superfamily"] for n, r in (SI if t == "scope40_208" else CI[t]).items() if not n.startswith("parallax")}
    BEST[t] = max(rivals, key=rivals.get)
    assert auc(t, f, "new") > max(rivals[BEST[t]], auc(t, f, "fast")), t
    GAIN[t] = 100 * (auc(t, f, "new") - auc(t, f, "old"))
    LEADC[t] = 100 * (auc(t, f, "new") - rivals[BEST[t]])
PROT = ["scope40_208", "cath40_blastp"]
assert all(BEST[t] == ("foldseek_prostt5_gpu" if t in PROT else "diamond_ultra_F15") for t, *_ in RH)
UP = [t for t in GAIN if GAIN[t] >= 0.5]
FLAT = [t for t in GAIN if abs(GAIN[t]) < 0.1]
assert len(UP) + len(FLAT) == len(RH) and len(FLAT) == 1
panel_title(LX - 0.035, TOP2, "c",
            f"Remote homology: v{REL} improves default mode on {len(UP)} of {len(RH)} tasks\n"
            f"(one is level) and leads every other tool on all {len(RH)}",
            f"Superfamily sensitivity up to the first false positive (AUC1) {DOT} --fast trades this reach for speed")
AX1 = TOP2 + 3.02
axC = axes(LX, TOP2 + 0.76, AX1, PW)
bw = 0.15
for gi, (t, f, _) in enumerate(RH):
    x0 = gi - bw * (len(TOOLS_C) - 1) / 2
    for bi, k in enumerate(TOOLS_C):
        v = auc(t, f, k)
        if v is None:
            continue
        axC.bar(x0 + bi * bw, v, bw * 0.90, zorder=3, **STY[k])
        if k == "new":
            axC.text(x0 + bi * bw + bw * 0.1, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=9.4,
                     fontweight="bold", color=C_DEF, zorder=4)
        if k == "fast":                       # starts at the bar's left edge, clear of the taller bar beside it
            axC.text(x0 + bi * bw - bw * 0.42, v + 0.010, f"{v:.3f}", ha="left", va="bottom", fontsize=8.2, color=C_FAST,
                     zorder=4)
axC.set_xticks(range(len(RH)), [l for *_, l in RH], fontsize=8.6, color=INK)
axC.tick_params(axis="x", length=0, pad=5)
axC.set_ylim(0, 0.70)
axC.set_yticks(np.arange(0, 0.61, 0.1))
axC.set_ylabel("Superfamily AUC1")
axC.grid(axis="y", color=RULE, lw=0.7, zorder=0)
axC.set_axisbelow(True)
XC = (-0.55, len(RH) - 0.45)
axC.set_xlim(*XC)
legend(axC, TOOLS_C, loc="upper right", ncol=1)

# the change against the previous release and the lead over the best other tool, under each group
S0 = AX1 + 0.62
fig.add_artist(plt.Line2D([LX - 0.040, LX + PW], [yy(S0 - 0.17)] * 2, color=RULE, lw=0.8))
fig.text(LX - 0.040, yy(S0), f"Default mode of v{REL}, difference in AUC1 (percentage points)", fontsize=8.8, color=SUB, va="baseline")
for i, (lab, vals, c) in enumerate(((f"vs v{PREV}", GAIN, C_DEF), ("vs best other", LEADC, SUB))):
    y = yy(S0 + 0.20 + 0.185 * i)
    fig.text(LX - 0.040, y, lab, fontsize=8.8, color=c, va="baseline", fontweight="bold" if vals is GAIN else "normal")
    for gi, (t, *_) in enumerate(RH):
        v = vals[t]
        s = f"{'+' if v > 0 else MINUS}{abs(v):.2f}"
        fig.text(LX + PW * (gi - XC[0]) / (XC[1] - XC[0]), y, s, fontsize=9.2, ha="center", va="baseline",
                 color=SUB if t in FLAT or vals is LEADC else C_DEF,
                 fontweight="bold" if vals is GAIN and t in UP else "normal")

# viral fossils on a held-out chromosome
B2 = CARD["blind_holdout"]["blind2_chr3_rare_event_eves"]["diamond_ultra_fs15"]
EF, EN = FAST["blind2_pure_eve"], NEW["dev_and_blind"]["blind2_eve"]
for f_ in ("auprc", "rec_1e5", "fp_mb"):
    close(EF[f_], MET[f"fast_cpu.blind2_pure_eve.{f_}"], 5e-5)
for f_, m_ in (("auprc", "auprc"), ("rec_1e5", "recall_1e5"), ("fp_per_mb", "fp_per_mb_1e5")):
    close(EN[f_], MET[f"blind2_eve.{m_}"], 5e-5)
N_EVE = B2["n_eve_pos"]
EVE = [(f"PARALLAX v{REL} default", EN["rec_1e5"], EN["auprc"], EN["fp_per_mb"], C_DEF),
       (NAME["old"], *(BASE[f"blind2_eve.{m_}"] for m_ in ("recall_1e5", "auprc", "fp_per_mb_1e5")), SUB),
       ("PARALLAX --fast (CPU)", EF["rec_1e5"], EF["auprc"], EF["fp_mb"], C_FAST),
       ("DIAMOND ultra-sensitive -F 15", B2["eve_recall_at_1e5"], B2["auprc"], B2["fp_per_mb_at_1e5"], SUB)]
T0 = S0 + 0.73
CX = [LX + 0.228, LX + 0.311, LX + 0.384]


def rule(x, y, c=EDGE, lw=0.8):
    fig.add_artist(plt.Line2D([x, x + PW], [yy(y)] * 2, color=c, lw=lw))


fig.text(LX, yy(T0), "Viral fossils, held-out chromosome", fontsize=9.2, fontweight="bold", color=INK, va="baseline")
for x, h in zip(CX, [f"Found at E {LE} 1e-5", "AUPRC", "False hits / Mb"]):
    fig.text(x, yy(T0), h, fontsize=8.8, color=SUB, ha="center", va="baseline")
rule(LX, T0 + 0.065)
for i, (lab, rec, ap_, fp, c) in enumerate(EVE):
    y = yy(T0 + 0.225 + 0.18 * i)
    found = rec * N_EVE
    assert abs(found - round(found)) < 1e-6
    fig.text(LX, y, lab, fontsize=9.0, color=c, va="baseline", fontweight="bold" if c != SUB else "normal")
    for x, s in zip(CX, [f"{rec:.3f}  ({round(found)} of {N_EVE})", f"{ap_:.4f}", f"{fp:.2f}"]):
        fig.text(x, y, s, fontsize=9.0, color=INK, ha="center", va="baseline")
N0 = T0 + 0.225 + 0.18 * len(EVE) + 0.02      # top of the notes under c and d
DEC_FAST = max([FAST["scope40_208"]["dec_1e3"]] + [r["dec_1e3"] for r in FAST["cath40"].values()])
DEC = {t: NOPEN[t]["decoys_at_1e3"] for t in PROT}
for t in PROT:
    assert DEC[t] == MET[f"open.{t}.decoys_at_1e3"]
RATIO = {t: auc(t, f, "new") / auc(t, f, "dia") for t, f, _ in RH}
# long genes: synthetic proteins, each searched against its own copy; the length is in the metric's name
LONG = sorted((int(re.search(r"_(\d+)_single_hsp_cov", n).group(1)), BASE[n], MET[n]) for n in MET if n.endswith("_single_hsp_cov"))
assert len(LONG) == 2 and all(h == 1 for *_, h in LONG) and all(v == 1 for v in NEW[next(k for k in NEW if k.startswith("long_genes"))]["cov"].values())
SPAN_NT = int(re.search(r"same_gene_span=([\d_]+)", B["notes"]).group(1).replace("_", ""))
note(LX, N0, [
    f"Best other: Foldseek-ProstT5 (proteins only); on DNA, DIAMOND {DIA} -F 15, which default mode",
    f"outscores {RATIO['cath40_blastx_full']:.2f}{TIMES} at full length and {RATIO['cath40_blastx_300bp']:.2f}{TIMES} at 300 bp. Decoy hits at E {LE} 1e-3, default vs Foldseek:",
    f"SCOPe40 {DEC['scope40_208']} vs {SI['foldseek_prostt5_gpu']['decoys_at_1e-3']}, CATH40 proteins {DEC['cath40_blastp']} vs "
    f"{CI['cath40_blastp']['foldseek_prostt5_gpu']['decoys_at_1e-3']} (v{PREV}: {BASE['open.scope40_208.decoys_at_1e3']} and "
    f"{BASE['open.cath40_blastp.decoys_at_1e3']}); --fast: at most {DEC_FAST}.",
    f"The fixed {SPAN_NT // 1000} kb gene-span limit is gone: synthetic {LONG[0][0]:,} and {LONG[1][0]:,} aa proteins now align",
    f"in one piece over {LONG[0][2]:.0%} of their length (v{PREV}: {LONG[0][1]:.0%} and {LONG[1][1]:.0%}).",
])

# ================================================================== d  null calibration
NN, FN = NEW["nulls"], FAST["nulls"]
for n_, row in FN.items():                   # every null count agrees with the release metrics file
    assert all(MET[f"fast_cpu.null.{n_}.{f_}"] == v for f_, v in row.items()), n_
CUTS = ("0.1", "1e3", "1e5")
for key, m_ in (("rs_bp", "role_swap_cath40_bp"), ("rs_bx", "role_swap_cath40_bx"), ("long_q_ge1000_400q", "long_query_ge1000_400q")):
    assert NN[key] == [MET[f"null.{m_}_fp_{c}"] for c in CUTS], key
N_RS = {NMET[n] for n in ("null.role_swap_cath40_bp_fp_0.1", "null.role_swap_cath40_bx_fp_0.1",
                          "fast_cpu.null.rs_bp.fp_0.1", "fast_cpu.null.rs_bx.fp_0.1")}
assert len(N_RS) == 1
N_RS = N_RS.pop()
LQ = next(k for k in NN if k.startswith("long_q_ge"))         # its name carries the length and the number of queries
LONG_AA, N_LONG = map(int, re.search(r"ge(\d+)_(\d+)q", LQ).groups())
P01 = 1 - math.exp(-0.1)                      # chance that a query shows a chance hit at E <= 0.1
RS = [("Default, protein", NN["rs_bp"][0], N_RS, C_DEF),
      ("Default, DNA", NN["rs_bx"][0], N_RS, C_DEF),
      (f"Default, \u2265{LONG_AA:,} aa", NN[LQ][0], N_LONG, C_DEF),
      ("--fast, protein", FN["rs_bp"]["fp_0.1"], N_RS, C_FAST),
      ("--fast, DNA", FN["rs_bx"]["fp_0.1"], N_RS, C_FAST)]
LO, HI = 0.5, 1.5
assert all(LO < k / (n * P01) < HI for _, k, n, _ in RS)

# dinucleotide-shuffled queries at growing database size: label, default-mode key, --fast key, name in the metrics file
SIZES = [("100 proteins", "s4_tiny_nt100_dinuc", None, "s4_tiny_nt100"), ("5k", "struct_5k", "struct_5k", "struct_5k"),
         ("15k", "struct_15k", "struct_15k", None), (f"558k {DOT} 204M aa", "struct_558k", "struct_558k", "struct_558k_204M"),
         (f"1.1M {DOT} 408M aa", "struct_1.1M_2b", "struct_1.1M_2b", "struct_1.1M_408M_2block")]
ROWS = []
for lab, kd, kf, m_ in SIZES:
    if m_:                                    # default counts agree with the release metrics file
        n_ = f"null.{m_}_fp_" if m_.startswith("s4") else f"null.{m_}_dinuc_fp_"
        n_ = n_ if n_ + "0.1" in MET else f"null.{m_}_dinuc_fp_"
        assert NN[kd][:2] == [MET[n_ + "0.1"], MET[n_ + "1e3"]], kd
    ROWS.append((lab, NN[kd][1:], [FN[kf]["fp_1e3"], FN[kf]["fp_1e5"]] if kf else [None, None]))
assert all(v in (0, None) for r in ROWS for v in r[1] + r[2])
# the title's claim, over every shuffled-sequence test in the metrics file, short reads included
SHUF = [n for n in MET if n.startswith(("null.", "fast_cpu.null.")) and n.endswith("1e5")
        and any(s in n for s in ("shuf_", "dinuc", "struct_", "short_read"))]
assert len(SHUF) >= 10 and all(MET[n] == 0 for n in SHUF)
# queries per database size: one shuffled set, the same in both modes and at every size
N_ST = {NMET[f"fast_cpu.null.{kf}.fp_1e3"] for _, _, kf, _ in SIZES if kf} | {
    v["N"] for k, v in CARD["v0111_open_benchmarks"]["structureless_3sizes"].items() if "dinuc" in k}
assert len(N_ST) == 1
N_ST = N_ST.pop()
LOOSE = [NN[kd][0] for _, kd, *_ in SIZES] + [FN[kf]["fp_0.1"] for _, _, kf, _ in SIZES if kf]
assert max(LOOSE) < 0.5 * N_ST * P01
# null short reads against the 558k database: none at 1e-5, but one length runs above the expected count at 0.1
SR = {int(re.search(r"(\d+)nt", n).group(1)): (MET[n] / (NMET[n] * P01), MET[n[:-3] + "1e5"])
      for n in MET if re.fullmatch(r"fast_cpu\.null\.short_read_\d+nt_\w+\.fp_0\.1", n)}
assert len(SR) == 4 and all(v[1] == 0 for v in SR.values())
SR_OVER = {nt: v[0] for nt, v in SR.items() if v[0] >= HI}
assert len(SR_OVER) == 1
(SR_NT, SR_X), = SR_OVER.items()
panel_title(RX - 0.035, TOP2, "d", f"Real proteins: chance hits match expectation at E {LE} 0.1;\n"
            f"shuffled queries give none at E {LE} 1e-5 at any size tested",
            "Left: real queries against reversed proteins. Right: shuffled queries, growing databases")
AX2 = AX1 + 0.36
axD = axes(RX + 0.090, TOP2 + 1.20, AX2, 0.122)
fig.text(RX, yy(TOP2 + 0.92), f"Queries with a chance hit at E {LE} 0.1", fontsize=9.6, color=INK, va="baseline")
axD.axvspan(LO, HI, color=SHADE, zorder=0)
axD.axvline(1.0, color=EDGE, lw=1.0, zorder=1)
for i, (lab, k, n, c) in enumerate(RS):
    y = len(RS) - 1 - i
    exp_ = n * P01
    r = k / exp_
    lo, hi = chi2.ppf(0.025, 2 * k) / 2 / exp_, chi2.ppf(0.975, 2 * k + 2) / 2 / exp_
    assert lo < 1 < hi                        # the title: every row's interval includes the expected count
    axD.plot([lo, hi], [y, y], color=c, lw=1.6, zorder=3, solid_capstyle="round")
    axD.scatter(r, y, s=58, color=c, edgecolor="white", lw=0.8, zorder=4)
    axD.text(1.56, y, f"{r:.2f}{TIMES}", va="center", ha="left", fontsize=9.6, fontweight="bold", color=c)
axD.set_yticks(range(len(RS)), [r[0] for r in RS][::-1], fontsize=9.2, color=INK)
axD.tick_params(axis="y", length=0, pad=6)
axD.set_ylim(-0.6, len(RS) - 0.4)
axD.set_xlim(0, 2.0)
axD.set_xticks([0, 0.5, 1.0, 1.5, 2.0], ["0", "0.5", "1", "1.5", "2"])
axD.set_xlabel("Observed / expected")
axD.spines["left"].set_visible(False)

# table
TX = RX + 0.240
TW = RX + PW - TX
axT = axes(TX, TOP2 + 0.76, AX2 + 0.1, TW)
axT.axis("off")
axT.set_xlim(0, 1)
axT.set_ylim(AX2 + 0.1, TOP2 + 0.76)                            # inches from the top, as above
COLX = [0.49, 0.64, 0.80, 0.95]
fig.text(TX, yy(TOP2 + 0.92), f"Shuffled queries with a hit, of {N_ST:,}", fontsize=9.6, color=INK, va="baseline")
yh = TOP2 + 1.19
axT.text((COLX[0] + COLX[1]) / 2, yh, "Default", ha="center", fontsize=9.6, fontweight="bold", color=C_DEF, va="baseline")
axT.text((COLX[2] + COLX[3]) / 2, yh, "--fast", ha="center", fontsize=9.6, fontweight="bold", color=C_FAST, va="baseline")
axT.text(0.0, yh + 0.2, "Database", fontsize=8.6, color=SUB, va="baseline")
axT.text(COLX[0] - 0.075, yh + 0.2, f"E {LE}", ha="right", fontsize=8.6, color=SUB, va="baseline")
for x, h in zip(COLX, ["1e-3", "1e-5"] * 2):
    axT.text(x, yh + 0.2, h, ha="center", fontsize=8.6, color=SUB, va="baseline")
yr0, step = yh + 0.29, 0.355
axT.plot([0, 1], [yr0, yr0], color=EDGE, lw=0.8)
for i, (lab, dv, fv) in enumerate(ROWS):
    y = yr0 + step * (i + 0.5)
    axT.text(0.0, y, lab, ha="left", va="center", fontsize=9.2, color=INK)
    for x, v in zip(COLX, [*dv, *fv]):
        axT.text(x, y, "\u2013" if v is None else f"{v}", ha="center", va="center", fontsize=11,
                 fontweight="normal" if v is None else "bold", color=SUB if v is None else INK)
    if i < len(ROWS) - 1:
        axT.plot([0, 1], [yr0 + step * (i + 1)] * 2, color=RULE, lw=0.7)

# order and hardware checks
IV = NEW["invariance"]
CPUKEY = next(k for k in IV if k.startswith("cpu_vs_cuda_dp_"))
N_CPU = int(re.search(r"_(\d+)q_", CPUKEY).group(1))
CHECKS = [("the database is split into 4 blocks, in order or shuffled", IV["multi_block_1b_vs_4b_vs_4b_shuf_flips"]),
          ("the database order is shuffled", IV["target_shuffle_5000_flips"]),
          ("the query order is shuffled, or DNA is reverse-complemented",
           IV["query_shuffle_cath40_bp_flips"] + IV["revcomp_cath40_bx_flips"]),
          (f"alignment runs on the CPU instead of the GPU ({N_CPU} queries)", IV[CPUKEY])]
assert IV["target_shuffle_5000_flips"] == MET["null.target_shuffle_5000_flips"]
fig.text(RX, yy(T0), "Default-mode hits that change when\u2026", fontsize=9.2, fontweight="bold", color=INK, va="baseline")
fig.text(RX + PW, yy(T0), "Changed", fontsize=8.8, color=SUB, ha="right", va="baseline")
rule(RX, T0 + 0.065)
for i, (lab, v) in enumerate(CHECKS):
    y = yy(T0 + 0.225 + 0.18 * i)
    fig.text(RX, y, "\u2026 " + lab, fontsize=9.0, color=INK, va="baseline")
    fig.text(RX + PW - 0.021, y, f"{v}", fontsize=9.6, fontweight="bold", color=INK, ha="center", va="baseline")
note(RX, N0, [
    f"Left: {N_RS:,} queries per row ({N_LONG} of \u2265{LONG_AA:,} aa), 95% Poisson intervals. At E {LE} 1e-3 the default",
    f"runs high: {NN['rs_bp'][1]} (protein) and {NN['rs_bx'][1]} (DNA) where {N_RS * 1e-3:.0f} is expected; --fast: "
    f"{FN['rs_bp']['fp_1e3']} and {FN['rs_bx']['fp_1e3']}. Band: {LO}{TIMES} to {HI}{TIMES}.",
    f"Right: 1.1M is searched as 2 blocks; \u2013: not measured. At E {LE} 0.1, at most {max(LOOSE)} hit ({N_ST * P01:.0f} expected).",
    f"Null short reads ({min(SR)}\u2013{max(SR)} nt, --fast, 558k): none at E {LE} 1e-5, but {SR_NT} nt reads give",
    f"{SR_X:.1f}{TIMES} the expected count at E {LE} 0.1 (other lengths at most {max(v[0] for n, v in SR.items() if n != SR_NT):.1f}{TIMES}).",
])

fig.savefig(ARGS.out, dpi=300, facecolor="white")
fig.savefig(os.path.splitext(ARGS.out)[0] + ".pdf", facecolor="white", metadata={"CreationDate": None})
print("saved", os.path.basename(ARGS.out))
