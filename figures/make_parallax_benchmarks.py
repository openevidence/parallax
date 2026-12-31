#!/usr/bin/env python3
"""Draw the README benchmark figure for PARALLAX.

Every plotted value and every number in a label is read from
``benchmarks/v140_figure_data.json``; nothing is typed in by hand except the names of
datasets, thresholds and command-line settings ("CATH40", "E <= 1e-5", "-s 9.5").

    python figures/make_parallax_benchmarks.py                    # writes the PNG and PDF
    python figures/make_parallax_benchmarks.py --font-dir DIR     # also load .ttf files from DIR

The published version is set in Inter (https://rsms.me/inter, SIL Open Font License).
Without it, the first installed sans-serif in ``FONT_STACK`` is used.
"""
from __future__ import annotations

import argparse
import json
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, DrawingArea, HPacker, TextArea, VPacker
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.transforms import ScaledTranslation

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "benchmarks" / "v140_figure_data.json"
STEM = HERE / "fig_parallax_benchmarks"

FONT_STACK = ["Inter", "Helvetica Neue", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"]

W, H = 14.0, 11.35  # inches

# One colour per tool, the same in every panel; the *_TEXT shades are for numbers on white.
TEAL, TEAL_LIGHT, TEAL_TEXT = "#0B5563", "#6FB3BD", "#0B5563"
AMBER, AMBER_TEXT = "#E8A93A", "#8A5B00"
CORAL, CORAL_LIGHT, CORAL_TEXT = "#C8553D", "#E3A594", "#A83F29"
GREY, SILVER = "#7F8B97", "#C3CBD3"
INK, MUTED, RULE, GRID = "#17212B", "#55616D", "#C9D1D8", "#E8ECEF"
WASH = "#EFF5F6"

BIG, TITLE, BODY, SMALL = 22, 16.5, 13, 12  # point sizes
LIFT = 1.4  # points that centre digits on a line or bar (baseline-centred text sits slightly low)

# White patch behind a value label: hides the gridline, never a bar (zorder below the bars).
HALO = dict(zorder=0.8, bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="none"))

FOLDSEEK, FOLDSEEK_SETTING = "foldseek_prostt5_s95", "-s 9.5"  # Foldseek's default sensitivity


# ---------------------------------------------------------------- numbers and names
def num(value, places: int = 0) -> str:
    """Round half up, as a reader would from the JSON (2.05 -> 2.1), with thousands commas."""
    exact = Decimal(str(round(value, 9)))
    return f"{exact.quantize(Decimal(1).scaleb(-places), ROUND_HALF_UP):,}"


def span(values, places: int = 1) -> str:
    """'+8.7 to +9.6' for a set of leads."""
    return f"+{num(min(values), places)} to +{num(max(values), places)}"


def pretty(task: str) -> str:
    """Task name from the JSON, in sentence case."""
    for old, new in (("Protein", "protein"), ("Full DNA", "full length"), ("Frameshift", "frameshift")):
        task = task.replace(old, new)
    return task


# ---------------------------------------------------------------- small helpers
def setup_fonts(font_dir: str | None) -> None:
    if font_dir:
        for path in sorted(Path(font_dir).glob("*.ttf")):
            font_manager.fontManager.addfont(str(path))
    installed = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [f for f in FONT_STACK if f in installed],
        "font.size": BODY,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": RULE,
        "axes.linewidth": 1.0,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "mathtext.fontset": "custom",
        "mathtext.it": "sans:italic",
        "mathtext.cal": "sans",
        "mathtext.bfit": "sans",
        "pdf.fonttype": 42,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def axes_in(fig, left, bottom, width, height):
    """Add axes at a position given in inches from the bottom-left corner."""
    ax = fig.add_axes([left / W, bottom / H, width / W, height / H])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.set_axisbelow(True)
    return ax


def text_in(fig, x, y, s, **kw):
    """Write text at a position given in inches."""
    return fig.text(x / W, y / H, s, **kw)


def two_line_ticks(ax, xs, labels, size=None):
    """Two-line category labels whose baselines line up across the whole axis."""
    ax.set_xticks(xs, [""] * len(xs))
    size = size or BODY
    for x, label in zip(xs, labels):
        for k, line in enumerate(label.split("\n")):
            ax.annotate(line, (x, 0), xycoords=("data", "axes fraction"),
                        xytext=(0, -(1.35 + 1.3 * k) * size), textcoords="offset points",
                        ha="center", va="baseline", fontsize=size, color=INK)


def query_split(ax, x):
    """Mark where protein queries end and DNA queries begin."""
    ax.plot([x, x], [0, 1.03], transform=ax.get_xaxis_transform(), color=RULE, linewidth=1,
            linestyle=(0, (3, 3)), clip_on=False, zorder=0)
    for dx, ha, label in ((-7, "right", "Protein queries"),
                          (7, "left", "DNA queries (Foldseek takes proteins only)")):
        ax.annotate(label, (x, 1.0), xycoords=("data", "axes fraction"), xytext=(dx, 0),
                    textcoords="offset points", ha=ha, va="center_baseline", fontsize=SMALL, color=MUTED)


def callout(ax, xy, align, lines):
    """A tinted box of text lines, each (text, style) or (text, style, swatch patch style)."""
    rows = []
    for text, style, *swatch in lines:
        parts = []
        if swatch:
            area = DrawingArea(10, 10, 0, 0)
            area.add_artist(Rectangle((0.7, 0.2), 8.6, 8.6, **swatch[0]))
            parts.append(area)
        parts.append(TextArea(text, textprops=dict(fontsize=SMALL, **style)))
        rows.append(HPacker(children=parts, align="baseline", pad=0, sep=5))
    box = AnnotationBbox(VPacker(children=rows, align="left", pad=0, sep=4.5), xy, xycoords=ax.transAxes,
                         box_alignment=align, pad=0, frameon=True, zorder=6,
                         bboxprops=dict(boxstyle="round,pad=0.4,rounding_size=0.25", fc=WASH, ec="none"))
    ax.add_artist(box)
    return box


def nudge_ticks(ax, axis="y", points=LIFT):
    """Lift tick labels so digits sit exactly on their gridline or bar centre."""
    shift = ScaledTranslation(0, points / 72, ax.figure.dpi_scale_trans)
    for label in getattr(ax, f"get_{axis}ticklabels")():
        label.set_transform(label.get_transform() + shift)


def fit_width(text, inches):
    """Shrink a one-line text until it fits (only needed when a wider fallback font is used)."""
    renderer = text.figure.canvas.get_renderer()
    while (width := text.get_window_extent(renderer).width / text.figure.dpi) > inches:
        text.set_fontsize(text.get_fontsize() * 0.998 * inches / width)


def panel_heading(fig, x, y, end, letter, title, subtitle):
    """Letter, title and subtitle, kept between x and end (inches)."""
    text_in(fig, x, y, letter, fontsize=TITLE + 2, fontweight="bold", va="baseline")
    x += 0.34
    fit_width(text_in(fig, x, y, title, fontsize=TITLE, fontweight="semibold", va="baseline"), end - x)
    fit_width(text_in(fig, x, y - 0.27, subtitle, fontsize=BODY, color=MUTED, va="baseline"), end - x)


# ---------------------------------------------------------------- panels
ONE_PASS = dict(fc="white", ec=TEAL, linewidth=1.6)  # PARALLAX with -n 1: outlined bar


def panel_a(ax, rows):
    """Superfamily AUC1 on six open tasks, grouped bars. One bar is one unit wide."""
    tools = [("parallax_gpu", TEAL, TEAL_TEXT), ("parallax_gpu_n1", None, TEAL_TEXT),
             (FOLDSEEK, AMBER, AMBER_TEXT), ("diamond_best", CORAL, CORAL_TEXT),
             ("ncbi_blast", GREY, INK), ("mmseqs2", SILVER, INK)]
    rivals = [k for k, _, _ in tools if not k.startswith("parallax")]
    is_protein = [r[FOLDSEEK] is not None for r in rows]
    gap, split_gap, fill = 1.9, 2.7, 0.9

    centres, edge = [], 0.0
    for i, row in enumerate(rows):
        shown = [t for t in tools if row.get(t[0]) is not None]
        if i:
            edge += gap if is_protein[i] == is_protein[i - 1] else split_gap
            edge += 0.55 if i == len(rows) - 1 else 0  # room for the last name
            if is_protein[i] != is_protein[i - 1]:
                split = edge - split_gap / 2
        best = max((k for k in rivals if row[k] is not None), key=lambda k: row[k])
        for j, (key, colour, ink) in enumerate(shown):
            x, y = edge + j, row[key]
            if key == "parallax_gpu_n1":
                inset = 0.045  # keeps the outline inside the bar's own width
                ax.add_patch(Rectangle((x + inset, 0), fill - 2 * inset, y, zorder=2, joinstyle="miter", **ONE_PASS))
            else:
                ax.bar(x, y, fill, align="edge", color=colour, linewidth=0, zorder=2)
            # Labels step down with the bars: the first reads leftwards, the others rightwards.
            if key == "parallax_gpu":
                paired = row.get("parallax_gpu_n1") is not None
                ax.annotate(num(y, 3), (x + (fill if paired else fill / 2), y), xytext=(-1 if paired else 0, 4),
                            textcoords="offset points", ha="right" if paired else "center", va="bottom",
                            fontsize=BODY, fontweight="bold", color=ink, **HALO)
            elif key in ("parallax_gpu_n1", best):
                ax.annotate(num(y, 3), (x, y), xytext=(2, 4), textcoords="offset points", ha="left",
                            va="bottom", fontsize=BODY, color=ink, **HALO)
        centres.append(edge + (len(shown) - 1 + fill) / 2)
        edge += len(shown) - 1 + fill

    left, right = -2.3, edge + 1.3
    ax.set_xlim(left, right)
    ax.set_ylim(0, 1.27)

    # Two call-outs: the lead over Foldseek on proteins, and over DIAMOND on frameshifted DNA.
    protein = [r for r in rows if r[FOLDSEEK] is not None]
    lead = [100 * (r["parallax_gpu"] - r[FOLDSEEK]) for r in protein]
    lead_n1 = [100 * (r["parallax_gpu_n1"] - r[FOLDSEEK]) for r in protein]
    shift = next(r for r in rows if "Frameshift" in r["task"])
    fold = shift["parallax_gpu"] / shift["diamond_best"]
    strong, plain = dict(color=TEAL_TEXT, fontweight="bold"), dict(color=TEAL_TEXT)
    where = (split - left) / (right - left)
    callout(ax, (where - 0.02, 0.925), (1, 1), [
        (f"Lead over Foldseek ({FOLDSEEK_SETTING})", dict(color=INK)),
        (f"{span(lead)} pp", strong, dict(fc=TEAL, ec="none")),
        (f"{span(lead_n1)} pp, one pass (-n 1)", plain, ONE_PASS)])
    callout(ax, (0.995, 0.925), (1, 1), [
        ("Lead over DIAMOND --ultra-sensitive -F 15", dict(color=INK)),
        (f"{num(fold, 1)}\u00d7 on 5% frameshift DNA", strong, dict(fc=TEAL, ec="none"))])

    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8], ["0", "0.2", "0.4", "0.6", "0.8"])
    ax.yaxis.grid(True, color=GRID, linewidth=1)
    ax.spines["left"].set_visible(False)
    two_line_ticks(ax, centres, [pretty(r["task"]) for r in rows])
    nudge_ticks(ax)
    ax.set_ylabel("Superfamily AUC1", fontsize=BODY, labelpad=8)
    query_split(ax, split)


def panel_b(ax, rows, order):
    """PARALLAX on the strict benchmark: CPU-to-GPU dumbbells, with top-hit F1 as a second score."""
    rows = sorted(rows, key=lambda r: order.index(r["task"]))
    keys = ("sf_fast", "sf_gpu", "f1_gpu")
    mean = {"task": "Mean of six", **{k: sum(r[k] for r in rows) / len(rows) for k in keys}}
    ys = [len(rows) + 0.25 - i for i in range(len(rows))] + [0]

    columns = ((1.047, "AUC1", "sf_gpu", TEAL_TEXT), (1.398, "F1", "f1_gpu", INK))
    for y, row in zip(ys, rows + [mean]):
        weight = "bold" if row is mean else "normal"
        fast, gpu, f1 = (row[k] for k in keys)
        if row is not mean:  # the mean's --fast score is printed where its line would be
            ax.plot([fast, gpu], [y, y], color="#B5D3D8", linewidth=3, solid_capstyle="butt", zorder=2)
        ax.plot(fast, y, "o", ms=9.5, color=TEAL_LIGHT, mec="white", mew=1, zorder=3)
        ax.plot(gpu, y, "o", ms=10.5, color=TEAL, mec="white", mew=1, zorder=4)
        ax.plot(f1, y, "D", ms=6.8, color="white", mec=TEAL, mew=1.8, zorder=5)
        ax.annotate(pretty(row["task"]).replace("full length", "full DNA").replace(" bp", " bp DNA"),
                    (0, y), xytext=(-10, LIFT), textcoords="offset points",
                    ha="right", va="center_baseline", fontsize=BODY, fontweight=weight, color=INK)
        for x, _, key, colour in columns:
            ax.annotate(num(row[key], 3), (x, y), xytext=(0, LIFT), textcoords="offset points", ha="left",
                        va="center_baseline", fontsize=BODY, fontweight=weight, color=colour,
                        annotation_clip=False)
    for x, name, _, colour in columns:
        ax.annotate(name, (x, len(rows) + 1.15), ha="left", va="center_baseline", fontsize=BODY,
                    fontweight="semibold", color=colour, annotation_clip=False)
    ax.annotate(num(mean["sf_fast"], 3), ((mean["sf_fast"] + mean["sf_gpu"]) / 2, 0), xytext=(-0.5, LIFT),
                textcoords="offset points", ha="center", va="center_baseline", fontsize=SMALL,
                fontweight="bold", color="#2F7480", zorder=2.5)

    ax.plot([-1.2, columns[-1][0] + 0.3], [0.63, 0.63], color=RULE, linewidth=1, clip_on=False)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(-0.6, len(rows) + 0.75)
    ax.set_xticks([0, 0.5, 1.0], ["0", "0.5", "1"])
    ax.xaxis.grid(True, color=GRID, linewidth=1)
    ax.set_yticks([])
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("Score (higher is better)", fontsize=BODY, labelpad=5)

    return [Line2D([], [], ls="", marker="o", ms=9.5, color=TEAL_LIGHT, label="AUC1, --fast (CPU)"),
            Line2D([], [], ls="", marker="o", ms=10.5, color=TEAL, label="AUC1, GPU"),
            Line2D([], [], ls="", marker="D", ms=6.8, color="white", mec=TEAL, mew=1.8,
                   label="Top-hit F1, GPU")]


def panel_c(ax, panel):
    """Genes annotated in a real archaeal genome, horizontal bars."""
    names = {"PARALLAX (GPU)": ("PARALLAX (GPU)", TEAL),
             "DIAMOND --ultra -F 15": ("DIAMOND -F 15", CORAL),
             "PARALLAX --fast (CPU)": ("PARALLAX --fast (CPU)", TEAL_LIGHT),
             "DIAMOND --ultra": ("DIAMOND without -F 15", CORAL_LIGHT),
             "MMseqs2 -s 7.5": ("MMseqs2", SILVER)}
    methods = sorted(panel["methods_at_1e5"], key=lambda m: -m["genes"])
    ys = list(range(len(methods)))[::-1]
    thick = 0.68
    for y, m in zip(ys, methods):
        ax.barh(y, m["genes"], thick, color=names[m["label"]][1], linewidth=0)
        lead = y == ys[0]
        ax.annotate(f"{num(m['genes'])}  ({num(m['pct'], 1)}%)", (m["genes"], y), xytext=(8, LIFT),
                    textcoords="offset points", va="center_baseline", fontsize=BODY,
                    fontweight="bold" if lead else "normal", color=TEAL_TEXT if lead else INK,
                    bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))

    first, second = methods[:2]
    gain = first["genes"] - second["genes"]
    ax.add_patch(Rectangle((second["genes"], ys[0] - thick / 2), gain, thick, fc="#1F8292", ec="none"))
    ax.annotate(f"+{num(gain)} vs {names[second['label']][0]}", (second["genes"], ys[0]),
                xytext=(-8, LIFT), textcoords="offset points", ha="right", va="center_baseline",
                fontsize=BODY, fontweight="semibold", color="white")

    ax.set_xlim(0, panel["total_cds"])
    ax.set_ylim(-0.6, len(methods) - 0.4)
    ax.set_yticks(ys, [names[m["label"]][0] for m in methods], color=INK)
    ax.get_yticklabels()[0].set_fontweight("bold")
    nudge_ticks(ax)
    ax.set_xticks([0, 500, 1000, 1500, 2000], ["0", "500", "1,000", "1,500", "2,000"])
    ax.xaxis.grid(True, color=GRID, linewidth=1)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("Genes annotated at E \u2264 1e-5", fontsize=BODY, labelpad=5)
    ax.annotate(f"At the looser E \u2264 1e-3, PARALLAX (GPU) annotates {num(first['genes_1e3'])}.", (0.5, 0),
                xycoords="axes fraction", xytext=(0, -60), textcoords="offset points", ha="center",
                va="baseline", fontsize=SMALL, color=MUTED)


def panel_d(ax, rows):
    """Queries that hit a reversed decoy, grouped bars. A zero has no bar, only its number."""
    foldseek = "foldseek_s95"
    tools = [("parallax", TEAL, TEAL_TEXT), (foldseek, AMBER, AMBER_TEXT), ("diamond", CORAL, CORAL_TEXT)]
    bar = 0.26
    centres = [0.95 * i + (0.13 if i == len(rows) - 1 else 0) for i in range(len(rows))]  # room for the last name
    for centre, row in zip(centres, rows):
        shown = [t for t in tools if row[t[0]] is not None]
        left = centre - bar * len(shown) / 2
        for j, (key, colour, ink) in enumerate(shown):
            x = left + j * bar
            if row[key]:  # some PDF viewers draw a zero-height bar as a hairline
                ax.bar(x, row[key], bar * 0.92, align="edge", color=colour, linewidth=0)
            ax.annotate(num(row[key]), (x + bar * 0.46, row[key]), xytext=(0, 4),
                        textcoords="offset points", ha="center", va="bottom", fontsize=BODY,
                        fontweight="bold" if key == "parallax" else "normal", color=ink, **HALO)
    low, high = -0.55, centres[-1] + 0.65
    ax.set_xlim(low, high)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75])
    ax.yaxis.grid(True, color=GRID, linewidth=1)
    ax.spines["left"].set_visible(False)
    two_line_ticks(ax, centres, [pretty(r["dataset"]) for r in rows])
    nudge_ticks(ax)
    ax.set_ylabel("Queries with a decoy hit", fontsize=BODY, labelpad=8)

    protein = [r for r in rows if r[foldseek] is not None]
    ours, theirs = (sum(r[k] for r in protein) for k in ("parallax", foldseek))
    split = (centres[len(protein) - 1] + centres[len(protein)]) / 2
    query_split(ax, split)
    where = (split - low) / (high - low)
    callout(ax, (where + 0.03, 0.84), (0, 1), [
        (f"{num(theirs / ours)}\u00d7 fewer than Foldseek ({FOLDSEEK_SETTING})",
         dict(color=TEAL_TEXT, fontweight="bold")),
        (f"{num(ours)} vs {num(theirs)} queries on the two protein sets", dict(color=INK))])


def footer(fig, nulls, database, y, height, left, right):
    """Three facts in one strip."""
    fig.add_artist(FancyBboxPatch((left / W, y / H), (right - left) / W, height / H,
                                  boxstyle="round,pad=0,rounding_size=0.008", mutation_aspect=W / H,
                                  transform=fig.transFigure, fc=WASH, ec="none"))

    def gib(key):
        return f"{num(nulls[key], 1)} GiB"

    facts = [
        (num(nulls["iid_false_calls_1e3"]),
         "false calls at E \u2264 1e-3 on random",
         f"sequences, up to {num(nulls['iid_targets_max_scale'] / 1e6, 2)}M targets"),
        (gib("gpu_vram_scope_cath_gib"),
         f"GPU VRAM ({gib('gpu_total_scope_cath_gib')} total) on SCOPe/CATH;",
         f"{gib('gpu_vram_558k_gib')} ({gib('gpu_total_558k_gib')} total) on {database}"),
        (nulls["cpu_long_insertion_bridged"],
         f"long insertions and {nulls['cpu_intron_bridged']}",
         "introns bridged in --fast (CPU)"),
    ]
    middle, pad, renderer = y + height / 2, 0.3, fig.canvas.get_renderer()

    def extent(t):
        box = t.get_window_extent(renderer)
        return box.x0 / fig.dpi, box.x1 / fig.dpi

    blocks = []
    for big, line1, line2 in facts:  # draw at the left edge, measure, then spread out evenly
        number = text_in(fig, left, middle - 0.1, big, fontsize=20, fontweight="bold", color=TEAL_TEXT, va="baseline")
        x = extent(number)[1] + 0.15
        lines = [text_in(fig, x, middle + dy, line, fontsize=SMALL + 0.5, va="baseline")
                 for dy, line in ((0.055, line1), (-0.165, line2))]
        blocks.append(([number, *lines], max(extent(t)[1] for t in lines) - left))
    gap = (right - left - 2 * pad - sum(w for _, w in blocks)) / (len(blocks) - 1)
    x = left + pad
    for texts, w in blocks:
        for t in texts:
            t.set_x(t.get_position()[0] + (x - left) / W)
        x += w + gap


def footnotes(fig, data, x, y, width):
    """How the other tools were run, and what Foldseek scores at its other settings."""
    protein = [r for r in data["panel_a_open_structural_sf_auc1"] if r[FOLDSEEK] is not None]
    decoys = [r for r in data["panel_d_false_positives_and_calibration"]["decoy_queries_at_1e3"]
              if r["foldseek_s95"] is not None]
    names = " / ".join(r["task"].split("\n")[0] for r in protein)

    def auc1(key):
        return " / ".join(num(r[key], 3) for r in protein)

    lines = [
        f"Other Foldseek settings ({names} AUC1): GPU search (--gpu 1) {auc1('foldseek_prostt5_gpu1')}; "
        f"ModernProst {auc1('foldseek_modernprost')}; two passes {auc1('foldseek_prostt5_2pass')} "
        f"with {' / '.join(num(r['foldseek_2pass']) for r in decoys)} decoy queries.",
        "DIAMOND adds -F 15 (frameshift-aware) on DNA unless noted; MMseqs2 runs -s 7.5. "
        "PARALLAX (GPU) makes two passes by default (-n 2); the other tools make one.",
        "AUC1 ignores same-family hits. Top-hit F1: each query\u2019s best hit at E \u2264 1e-3. "
        "pp: percentage points. Memory was measured on protein queries; total adds host RAM.",
    ]
    for k, line in enumerate(lines):
        fit_width(text_in(fig, x, y - 0.215 * k, line, fontsize=SMALL - 0.5, color=MUTED, va="baseline"), width)


# ---------------------------------------------------------------- the figure
def build(data):
    fig = plt.figure(figsize=(W, H), dpi=300)  # text is measured at the resolution it is saved at
    left, right = 0.42, W - 0.38

    fit_width(text_in(fig, left, H - 0.52, "PARALLAX: Structural Homology Search for Proteins, Short "
                      "Reads & Frameshifted DNA", fontsize=BIG, fontweight="bold", va="baseline"), right - left)
    text_in(fig, left, H - 0.86, "Remote superfamily accuracy, archaeal genome annotation, and "
            "false-positive control (zero dataset-specific tuning)", fontsize=BODY + 1.5, color=MUTED,
            va="baseline")
    text_in(fig, right, H - 0.86, data["version"], fontsize=BODY + 1.5, fontweight="semibold", color=MUTED,
            ha="right", va="baseline")

    # One key for the whole figure.
    key = [("PARALLAX (GPU)", TEAL), ("PARALLAX --fast (CPU)", TEAL_LIGHT),
           (f"Foldseek-ProstT5 ({FOLDSEEK_SETTING})", AMBER),
           ("DIAMOND --ultra-sensitive", CORAL), ("NCBI BLAST+", GREY), ("MMseqs2", SILVER)]
    fig.legend(handles=[Rectangle((0, 0), 1, 1, fc=c, ec="none", label=n) for n, c in key],
               loc="center left", bbox_to_anchor=(left / W, (H - 1.2) / H), ncol=len(key),
               frameon=False, fontsize=BODY, handlelength=1.0, handleheight=1.0,
               handletextpad=0.5, columnspacing=1.6, borderaxespad=0, borderpad=0)

    top = H - 1.78        # baseline of the upper row's titles
    low = H - 6.32        # baseline of the lower row's titles
    split_top, split_low = 8.55, 7.2

    panel_heading(fig, left, top, split_top - 0.2, "A", "Most accurate on all six open remote-homology tasks",
                  "Superfamily AUC1: share of true relatives ranked above the first false hit")
    panel_a(axes_in(fig, left + 0.72, top - 3.58, split_top - left - 1.12, 3.12),
            data["panel_a_open_structural_sf_auc1"])

    strict = data["panel_b_strict_disjoint30_sf_and_f1"]
    decoys = sum(r["dec_1e3"] for r in strict)
    panel_heading(fig, split_top, top, right, "B", "Strict test: \u226430% identity, family-disjoint",
                  f"PARALLAX only; {num(decoys)} queries in total hit a decoy (E \u2264 1e-3)")
    order = [r["task"].replace("\n", " ") for r in data["panel_a_open_structural_sf_auc1"]]
    ax = axes_in(fig, split_top + 2.1, top - 3.58, 1.74, 2.5)
    handles = panel_b(ax, strict, order)
    fig.legend(handles=handles, loc="center left",
               bbox_to_anchor=((split_top + 0.36) / W, (top - 0.6) / H), ncol=3, frameon=False,
               fontsize=SMALL, handlelength=0.8, handletextpad=0.45, columnspacing=1.1,
               borderaxespad=0, borderpad=0)

    name = next(k for k in data if k.startswith("panel_c_"))
    genome, database = data[name], f"{re.search(r'[0-9]+k', name).group()} Swiss-Prot"
    share = max(m["pct"] for m in genome["methods_at_1e5"])
    panel_heading(fig, left, low, split_low - 0.2, "C", f"Annotates {num(share)}% of genes in a real archaeal genome",
                  f"$\\it{{Sulfolobus}}$: {num(genome['total_cds'])} genes searched against {database} proteins")
    panel_c(axes_in(fig, left + 2.15, low - 2.5, split_low - left - 2.65, 2.07), genome)

    control = data["panel_d_false_positives_and_calibration"]
    worst = max(r["parallax"] for r in control["decoy_queries_at_1e3"])
    panel_heading(fig, split_low, low, right, "D", f"Rarely hits decoys: at most {num(worst)} queries per task",
                  "Queries that hit a reversed-sequence decoy at E \u2264 1e-3; lower is better")
    panel_d(axes_in(fig, split_low + 0.78, low - 2.68, right - split_low - 0.78, 2.2),
            control["decoy_queries_at_1e3"])

    footer(fig, control["null_summary"], database, 0.86, 0.62, left, right)
    footnotes(fig, data, left, 0.6, right - left)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--font-dir", help="folder of .ttf files to load before drawing")
    args = parser.parse_args()
    setup_fonts(args.font_dir)
    fig = build(json.loads(DATA.read_text()))
    fig.savefig(f"{STEM}.png", metadata={"Software": None})
    fig.savefig(f"{STEM}.pdf", metadata={"CreationDate": None, "Creator": None, "Producer": None})
    print(f"wrote {STEM}.png and {STEM}.pdf")


if __name__ == "__main__":
    main()
