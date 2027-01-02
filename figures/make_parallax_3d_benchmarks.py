#!/usr/bin/env python3
"""Draw the README figure for PARALLAX protein structure search.

Every plotted value and every number in a label is read from
``benchmarks/v220_3d_figure_data.json``; nothing is typed in by hand except the names of
datasets, thresholds and command-line settings ("100,000 structures", "E <= 0.1", "-e 10").
Fonts, text sizes and page size come from ``make_parallax_benchmarks.py``, so the two README
figures match.

    python figures/make_parallax_3d_benchmarks.py                    # writes the PNG and PDF
    python figures/make_parallax_3d_benchmarks.py --font-dir DIR     # also load .ttf files from DIR

The published version is set in Inter (https://rsms.me/inter, SIL Open Font License).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import make_parallax_benchmarks as base
import matplotlib.pyplot as plt
from make_parallax_benchmarks import (
    BIG, BODY, GRID, HALO, INK, LIFT, MUTED, RULE, SMALL, H, W, axes_in, fit_width, nudge_ticks, num, panel_heading,
    text_in,
)
from matplotlib.patches import FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "benchmarks" / "v220_3d_figure_data.json"
STEM = HERE / "fig_parallax_3d_benchmarks"

# PARALLAX in blue (navy: full hit list; cobalt outline: default cutoff), the other tools in greys.
NAVY, COBALT = "#1B4F72", "#2471A3"
SLATE, SLATE_TEXT = "#657382", "#55616D"
SILVER, SILVER_TEXT = "#AEB9C4", "#66727E"
WASH, WARM, WARM_TEXT = "#EDF3F8", "#FBEBCF", "#8A5B00"
OUTLINE = dict(fc="white", ec=COBALT, linewidth=1.6)

FPRS = ("0.001", "0.005", "0.01")
MODES = {"foldseek exhaustive": "exhaustive", "foldseek iterative": "iterative",
         "foldseek lolalign": "LoL-align", "foldseek lolalign (recorded run)": "LoL-align"}
MINUS = "\u2212"


# ---------------------------------------------------------------- numbers
def signed(value, places=1):
    """'+7.1' or a true minus sign."""
    return ("+" if value > 0 else MINUS if value < 0 else "") + num(abs(value), places)


def best(table, tool, score):
    """The run of a tool with the highest score, so that no tool is shown in a weak mode."""
    return max((k for k in table if k.startswith(tool)), key=lambda k: score(table[k]))


def gib(mib):
    return mib / 1024


# ---------------------------------------------------------------- small helpers
def label(ax, x, y, s, size=BODY, dx=0, dy=LIFT, **kw):
    """Text at a data position, nudged by points and centred on the digits."""
    kw = {"ha": "left", "va": "center_baseline", "color": INK, "annotation_clip": False, **kw}
    return ax.annotate(s, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=size, **kw)


def hbar(ax, y, value, height, style, zorder=2):
    """A horizontal bar from zero. An outline is drawn inside the bar's own size."""
    if "ec" in style:
        fig = ax.figure
        box = ax.get_window_extent(fig.canvas.get_renderer())
        px = style["linewidth"] / 72 * fig.dpi / 2
        ix = px / box.width * abs(ax.get_xlim()[1] - ax.get_xlim()[0])
        iy = px / box.height * abs(ax.get_ylim()[1] - ax.get_ylim()[0])
        ax.add_patch(Rectangle((ix, y - height / 2 + iy), value - 2 * ix, height - 2 * iy, zorder=zorder,
                               joinstyle="miter", **style))
    else:
        ax.add_patch(Rectangle((0, y - height / 2), value, height, zorder=zorder, linewidth=0, **style))


def bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)


# ---------------------------------------------------------------- panels
def panel_a(fig, left, top, ecod):
    """Recall at three false-positive rates, with the plotted values tabulated under the axis."""
    def recall(run, group):
        return [run["recall"][f][group] for f in FPRS]

    foldseek = best(ecod, "foldseek", lambda r: sum(r["recall"]["0.01"]))
    lines = [("parallax -e 1e6", "PARALLAX, full list", NAVY, NAVY, "-", "o"),
             ("via-align --min-score -20", "via-align, loosened", SLATE, SLATE_TEXT, "-", "s"),
             ("via-align default", "via-align, default", SLATE, SLATE_TEXT, "--", "s"),
             ("parallax -e 10", "PARALLAX, default", COBALT, COBALT, "--", "o"),
             (foldseek, "Foldseek, best mode", SILVER, SILVER_TEXT, "-", "D")]
    xs = [0, 1, 2]
    width, height, gap = 2.02, 2.36, 0.42
    low, high = 20, 82
    x0 = left + 0.84
    for group, name in enumerate(("All domains", "Curated domains only")):
        ax = axes_in(fig, x0 + group * (width + gap), top - 0.78 - height, width, height)
        ax.set_xlim(-0.42, 2.16)
        ax.set_ylim(low, high)
        ax.set_xticks([])
        ax.set_yticks([20, 40, 60, 80], [""] * 4 if group else ["20%", "40%", "60%", "80%"])
        if not group:
            nudge_ticks(ax)
            ax.set_ylabel("Distant relatives found", fontsize=BODY, labelpad=8)
        ax.yaxis.grid(True, color=GRID, linewidth=1)
        ax.spines["left"].set_visible(False)
        ax.annotate(name, (0, 1), xycoords="axes fraction", xytext=(2, 5), textcoords="offset points",
                    fontsize=BODY, fontweight="semibold", color=INK, va="bottom")
        ends = []
        for rank, (key, text, colour, ink, dash, marker) in enumerate(lines):
            ys = recall(ecod[key], group)
            strong = key == lines[0][0]
            hollow = dash != "-"
            level = 2 * (len(lines) - rank)  # earlier lines are drawn on top
            ax.plot(xs, ys, color=colour, linewidth=3 if strong else 1.7 if hollow else 2, zorder=level,
                    linestyle=(0, (3.4, 1.9)) if hollow else "-", solid_capstyle="round")
            size = {"o": 8.8, "s": 7.4, "D": 6.8}[marker]
            ax.plot(xs, ys, ls="", marker=marker, ms=size - 2.6 if hollow else size,
                    color="white" if hollow else colour, mec=colour if hollow else "white",
                    mew=1.7 if hollow else 1, zorder=level + 1)
            ends.append([ys[-1], text, ink, strong])
        if group:  # names at the line ends, kept at least one line apart
            ends.sort(key=lambda e: e[0])
            step = 0.205 / height * (high - low)
            at = [e[0] for e in ends]
            for _ in range(50):
                for i in range(len(at) - 1):
                    short = step - (at[i + 1] - at[i])
                    if short > 1e-9:
                        at[i], at[i + 1] = at[i] - short / 2, at[i + 1] + short / 2
            for y, (_, text, ink, strong) in zip(at, ends):
                label(ax, 2, y, text, dx=11, color=ink, fontweight="bold" if strong else "normal")

        # Table under the axis: one column per false-positive rate.
        ours = recall(ecod[lines[0][0]], group)
        theirs = [max(recall(ecod[k], group)[i] for k in ecod if k.startswith("via-align")) for i in range(3)]
        rows = [([f"{num(100 * float(f), 1).removesuffix('.0')}%" for f in FPRS], "False positives", MUTED, MUTED),
                ([num(v, 2) for v in ours], "PARALLAX, full list", NAVY, NAVY),
                ([num(v, 2) for v in theirs], "via-align, better run", SLATE_TEXT, SLATE_TEXT),
                ([signed(a - b, 2) for a, b in zip(ours, theirs)], "Lead (pp)", None, INK)]
        for k, (cells, text, colour, ink) in enumerate(rows):
            dy = -(17 + 16.5 * k + (3 if k else 0))
            for x, cell in zip(xs, cells):
                c = colour or (NAVY if cell[0] == "+" else WARM_TEXT)
                ax.annotate(cell, (x, 0), xycoords=("data", "axes fraction"), xytext=(0, dy),
                            textcoords="offset points", ha="center", va="baseline", fontsize=BODY, color=c,
                            fontweight="bold" if k == 3 else "normal")
            if group:
                ax.annotate(text, (2, 0), xycoords=("data", "axes fraction"), xytext=(30, dy),
                            textcoords="offset points", ha="left", va="baseline", fontsize=SMALL if not k else BODY,
                            color=ink, fontweight="bold" if k == 3 else "normal")


    # via-align ranks better before the first error: say so beside the curves.
    x, y, wide, tall = x0 + 2 * width + gap + 0.03, top - 0.78 - height + 0.07, 1.62, 0.72
    fig.add_artist(FancyBboxPatch((x / W, y / H), wide / W, tall / H, mutation_aspect=W / H,
                                  boxstyle="round,pad=0,rounding_size=0.005", transform=fig.transFigure, fc=WASH,
                                  ec="none"))
    text_in(fig, x + 0.1, y + 0.505, "AUC1, all domains", fontsize=SMALL, color=INK, va="baseline")
    scores = sorted(((max(r["all"]["sf"] for k, r in ecod.items() if k.startswith(tool)), name, ink)
                     for tool, name, ink in (("parallax", "PARALLAX", NAVY), ("via-align", "via-align", SLATE_TEXT))),
                    reverse=True)
    for k, (value, name, ink) in enumerate(scores):
        weight = "normal" if k else "bold"
        text_in(fig, x + 0.1, y + 0.3 - 0.195 * k, name, fontsize=SMALL, color=ink, fontweight=weight, va="baseline")
        text_in(fig, x + wide - 0.1, y + 0.3 - 0.195 * k, num(value, 2), fontsize=SMALL, color=ink, fontweight=weight,
                ha="right", va="baseline")


def panel_b(ax, groups):
    """Superfamily AUC1 on SCOPe40 and CATH40, horizontal bars. Names stand in the first group's bars."""
    bar, pitch, gap = 0.88, 1.0, 0.8
    ax.set_xlim(0, 0.9)
    ax.set_ylim(len(groups) * (4 * pitch + gap) - gap + 0.02, -0.55)
    for g, (name, detail, scores) in enumerate(groups):
        y0 = g * (4 * pitch + gap)
        for k, (text, value, style, inside, ink) in enumerate(scores):
            y = y0 + k * pitch
            hbar(ax, y, value, bar, style)
            label(ax, value, y, num(value, 3), dx=7, color=ink, fontweight="bold" if k == 0 else "normal", **HALO)
            if g == 0:
                label(ax, 0, y, text, size=SMALL, dx=9, color=inside, fontweight="semibold" if k == 0 else "normal",
                      zorder=4)
        label(ax, 0, y0 + 1.5 * pitch, name, dx=-12, dy=8.5, ha="right", fontweight="semibold")
        label(ax, 0, y0 + 1.5 * pitch, detail, size=SMALL, dx=-12, dy=-8, ha="right", color=MUTED)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8], ["0", "0.2", "0.4", "0.6", "0.8"])
    ax.xaxis.grid(True, color=GRID, linewidth=1)
    ax.set_yticks([])
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.annotate("Share of relatives ranked above the first wrong fold (AUC1)", (1, 0), xycoords="axes fraction",
                xytext=(0, -35), textcoords="offset points", ha="right", va="baseline", fontsize=BODY, color=MUTED)


def panel_c_counts(fig, left, top, false):
    """False matches as counts: one row per database, one column per kind of query and cutoff."""
    chimeras = next(k for k in false if k.startswith("chimeras_"))
    decoys, joined = false["pure_decoys_tested"], int(re.search(r"\d+", chimeras).group())
    rows = [("scope40", "SCOPe40", ""), ("ecod_2024", "ECOD", ""), ("hundred_thousand", "100,000", "structures"),
            ("hundred_thousand_ca_only", "100,000", "C\u03b1 atoms only")]
    columns = [("Decoys", "E \u2264 0.1", false["at_E_0.1"], decoys),
               ("Decoys", "E \u2264 0.01", false["at_E_0.01"], decoys),
               ("Chimeras", "E \u2264 0.01", false[chimeras], joined)]
    name_w, tile_w, tile_h, gap = 1.26, 0.78, 0.62, 0.08
    text_in(fig, left, top, "Queries with a false match", fontsize=BODY, fontweight="semibold", va="baseline")
    first = top - 0.62  # top edge of the first row of tiles
    for r, (_, name, detail) in enumerate(rows):
        y = first - r * (tile_h + gap) - tile_h / 2
        text_in(fig, left, y + (0.03 if detail else -0.065), name, fontsize=BODY, color=INK, va="baseline")
        if detail:
            text_in(fig, left, y - 0.165, detail, fontsize=SMALL, color=MUTED, va="baseline")
    middle = dict(ha="center", va="baseline")
    for c, (name, cut, counts, n) in enumerate(columns):
        x = left + name_w + c * (tile_w + gap)
        text_in(fig, x + tile_w / 2, first + 0.27, name, fontsize=SMALL, color=INK, **middle)
        text_in(fig, x + tile_w / 2, first + 0.09, cut, fontsize=SMALL, color=MUTED, **middle)
        shown = [counts.get(key) for key, _, _ in rows]
        blank = shown.count(None)  # the last rows; drawn as one empty tile
        for r, k in enumerate(shown):
            if k is None and r > len(rows) - blank:
                continue
            tall = tile_h if k is not None else blank * (tile_h + gap) - gap
            y = first - r * (tile_h + gap) - tall
            fig.add_artist(FancyBboxPatch((x / W, y / H), tile_w / W, tall / H, mutation_aspect=W / H,
                                          boxstyle="round,pad=0,rounding_size=0.005", transform=fig.transFigure,
                                          fc="white" if k is None else WARM if k else WASH,
                                          ec=RULE if k is None else "none", linewidth=1))
            if k is None:
                text_in(fig, x + tile_w / 2, y + tall / 2 - 0.06, "not run", fontsize=SMALL, color=MUTED, **middle)
                continue
            text_in(fig, x + tile_w / 2, y + 0.285, num(k), fontsize=20, fontweight="bold",
                    color=WARM_TEXT if k else NAVY, **middle)
            text_in(fig, x + tile_w / 2, y + 0.095, f"of {num(n)}", fontsize=SMALL, color=MUTED, **middle)


def panel_c_recall(fig, left, top, width, recalls):
    """Recall after entries are added that skew the database: a bar under each name."""
    text_in(fig, left, top, "Recall at 0.5% false positives", fontsize=BODY, fontweight="semibold", va="baseline")
    height = 3.18
    ax = axes_in(fig, left, top - 0.16 - height, width, height)
    ax.set_xlim(0, 100)
    ax.set_ylim(len(recalls) - 1 + 0.42, -0.5)
    clean = recalls[0][1]
    for y, (name, value) in enumerate(recalls):
        ax.add_patch(Rectangle((0, y), 100, 0.41, fc=WASH, ec="none"))
        ax.add_patch(Rectangle((0, y), value, 0.41, fc=NAVY, ec="none"))
        label(ax, 0, y - 0.215, name, size=SMALL, dy=0)
        label(ax, value, y + 0.205, f"{num(value, 1)}%", size=SMALL, dx=-6, dy=1, ha="right", color="white",
              fontweight="bold")
        if y:
            label(ax, 100, y + 0.205, signed(value - clean) + " pp", size=SMALL, dx=-5, dy=1, ha="right", color=NAVY)
    bare(ax)


def panel_d(fig, left, top, end, data):
    """One row per run on the 100,000-structure set; three measures side by side."""
    search, accuracy = data["search"], data["accuracy"]
    queries = int(data["queries_speed"].split()[0].replace(",", ""))
    full = next(k for k in search if k.startswith("parallax full list"))
    full_queries = int(re.search(r"([\d,]+) queries", full).group(1).replace(",", ""))
    prepare = search["via_align prepares queries"]["wall_s"]
    four = data["via_align_memory_by_threads"]["4"]

    def via(run):
        return gib(search[run]["peak_mib"]), queries / (search[run]["wall_s"] + prepare)

    default = search["parallax -e 10 -k 500"]
    foldseek = search["foldseek -e 10"]
    solid, slate, silver = dict(fc=NAVY), dict(fc=SLATE), dict(fc=SILVER)
    rows = [  # tool, run, bar style, ink, GiB, queries/s, AUC1
        ("PARALLAX", "full list", solid, NAVY, gib(search[full]["peak_mib"]), full_queries / search[full]["wall_s"],
         accuracy["parallax no cutoff"]["sf_auc1"]),
        ("", "default cutoff", OUTLINE, COBALT, gib(default["peak_mib"]), queries / default["wall_s"],
         accuracy["parallax -e 10"]["sf_auc1"]),
        ("via-align", "all hits", slate, SLATE_TEXT, *via("via_align all hits"),
         accuracy["via-align default"]["sf_auc1"]),
        ("", "500 hits", slate, SLATE_TEXT, *via("via_align --max-hits 500"), None),
        ("", "500 hits, 4 threads", slate, SLATE_TEXT, four["anonymous_gib"], queries / (four["wall_s"] + prepare), None),
        ("Foldseek", "default", silver, SILVER_TEXT, gib(foldseek["peak_mib"]), queries / foldseek["wall_s"],
         accuracy["foldseek -s 9.5 wide"]["sf_auc1"]),
    ]
    ys, y = [], 0.0
    for i, row in enumerate(rows):
        y += 0 if i == 0 else 1.0 if not row[0] else 1.32
        ys.append(y)
    columns = [  # title, direction, field, decimals, width in inches, share of it that the longest bar takes
        ("Peak RAM, GiB", "lower is better", 4, 1, 1.33, 0.63),
        ("Queries/s", "higher is better", 5, 0, 1.24, 0.63),
        ("AUC1", "higher is better", 6, 3, 1.17, 0.5),
    ]
    name_w, height = 1.79, 2.4
    gap = (end - left - name_w - sum(column[4] for column in columns)) / (len(columns) - 1)
    for c, (title, unit, field, places, width, longest) in enumerate(columns):
        x = left + name_w + sum(column[4] + gap for column in columns[:c])
        ax = axes_in(fig, x, top - 0.33 - height, width, height)
        bare(ax)
        ax.set_xlim(0, max(r[field] for r in rows if r[field] is not None) / longest)
        ax.set_ylim(ys[-1] + 0.5, -0.5)
        ax.plot([0, 0], [ys[-1] + 0.5, -0.5], color=RULE, linewidth=1, clip_on=False, zorder=1)
        text_in(fig, x, top, title, fontsize=BODY, fontweight="semibold", va="baseline")
        text_in(fig, x, top - 0.2, unit, fontsize=SMALL, color=MUTED, va="baseline")
        for y, row in zip(ys, rows):
            lead = "bold" if row is rows[0] else "normal"
            if c == 0:
                label(ax, 0, y, row[1], dx=-9, ha="right", fontweight=lead)
                label(ax, 0, y, row[0], dx=-name_w * 72, color=row[3], fontweight="bold" if lead == "bold" else "semibold")
            if row[field] is None:
                label(ax, 0, y, "not scored", size=SMALL, dx=6, color=MUTED)
                continue
            hbar(ax, y, row[field], 0.74, row[2])
            mark = "\u2020" if field == 5 and row is rows[0] else "\u2021" if field == 6 and row is rows[-1] else ""
            label(ax, row[field], y, num(row[field], places) + mark, dx=6, color=row[3], fontweight=lead)

    # What building the database costs, in one strip.
    y, tall = top - 0.33 - height - 0.62, 0.5
    fig.add_artist(FancyBboxPatch((left / W, y / H), (end - left) / W, tall / H, mutation_aspect=W / H,
                                  boxstyle="round,pad=0,rounding_size=0.005", transform=fig.transFigure, fc=WASH,
                                  ec="none"))
    text_in(fig, left + 0.14, y + 0.275, "Database", fontsize=SMALL, color=INK, va="baseline")
    text_in(fig, left + 0.14, y + 0.095, "build", fontsize=SMALL, color=INK, va="baseline")
    for c, (key, name, ink) in enumerate((("parallax", "PARALLAX", NAVY), ("via_align", "via-align", SLATE_TEXT),
                                          ("foldseek", "Foldseek", SILVER_TEXT))):
        run, x = data["build"][key], left + 1.12 + c * 1.62
        time = f"{num(run['wall_s'] / 60, 1)} min" if run["wall_s"] >= 60 else f"{num(run['wall_s'])} s"
        text_in(fig, x, y + 0.275, name, fontsize=SMALL, color=ink, va="baseline",
                fontweight="bold" if c == 0 else "semibold")
        text_in(fig, x, y + 0.095, f"{time}, {num(gib(run['peak_mib']), 1)} GiB", fontsize=SMALL, color=INK, va="baseline")
    return num(full_queries), num(queries)


def footnotes(fig, modes, queries, false, x, y, width):
    """Settings, definitions and the limits of each comparison."""
    ecod = next(v for k, v in false.items() if k.startswith("chimeras_"))
    chimeras, unexplained = ecod["ecod_2024"], ecod["ecod_2024_unexplained_by_intact_parent"]
    other_fold = false["real_scope40_queries_with_other_fold_at_E_10"]
    lines = [
        "PARALLAX\u2019s full list uses -e 1500 (SCOPe40, CATH40), -e 1e6 (ECOD) or -e 6589 (100,000 structures); its "
        "default cutoff is -e 10. via-align is loosened with --min-score -20.",
        f"Foldseek\u2019s best mode: {modes[0]} on SCOPe40, {modes[1]} on CATH40, {modes[2]} on ECOD. "
        "The 100,000 structures hold CATH40 and SCOPe40 twice each (copies jittered).",
        "PARALLAX\u2019s design was chosen watching SCOPe40 and ECOD; CATH40 was scored once, with the final code. "
        "No confidence intervals: gaps of a few thousandths are ties.",
        "A: distant relatives share a superfamily, not a family; pairs pooled over queries. B: CATH40 subset "
        f"stratified by topology. {num(100 * other_fold)}% of SCOPe40 queries list another fold at E \u2264 10.",
        "C: chimeras join halves of two folds; a match to a third fold is false (in "
        f"{num(chimeras - unexplained)} of the {num(chimeras)} ECOD cases an intact parent matches it too). "
        "Recall: C\u03b1-only files.",
        f"D: \u2020 {queries[0]} SCOPe40 queries, other rows {queries[1]} ECOD. via-align\u2019s time includes query "
        "preparation. AUC1 in default rows: longer lists, \u2021 at -s 9.5. PARALLAX was timed later.",
    ]
    for k, line in enumerate(lines):
        fit_width(text_in(fig, x, y - 0.187 * k, line, fontsize=SMALL - 0.5, color=MUTED, va="baseline"), width)


# ---------------------------------------------------------------- the figure
def build(data):
    fig = plt.figure(figsize=(W, H), dpi=300)  # text is measured at the resolution it is saved at
    left, right, split = 0.42, W - 0.38, 7.72
    scope, cath, ecod = data["scope40"], data["cath40"], data["ecod_2024"]
    machine = re.search(r"(c3d-standard-16) \(.*?(\d+) vCPU", data["provenance"]["hardware"])

    fit_width(text_in(fig, left, H - 0.52, f"PARALLAX {data['version']}: Native 3D Structure Search", fontsize=BIG,
                      fontweight="bold", va="baseline"), right - left)
    text_in(fig, left, H - 0.86, "C++17 and NumPy only, no GPU, constants fitted without class labels; timed on "
            f"{machine.group(2)} vCPUs ({machine.group(1)})", fontsize=BODY + 1.5, color=MUTED, va="baseline")

    top, low = H - 1.37, H - 5.96  # baselines of the two rows of titles

    panel_heading(fig, left, top, split - 0.2, "A", "Full list: highest recall at 0.5% and 1% false positives",
                  "Post-2024 ECOD domains; via-align leads at 0.1% and at default cutoffs")
    panel_a(fig, left, top, ecod)

    def scores(table, group):
        fold = best(table, "foldseek", lambda r: r[group]["sf"])
        return [("PARALLAX, full list", table["parallax -e 1500"][group]["sf"], dict(fc=NAVY), "white", NAVY),
                ("PARALLAX, default cutoff", table["parallax -e 10"][group]["sf"], OUTLINE, COBALT, COBALT),
                ("via-align", table["via-align"][group]["sf"], dict(fc=SLATE), "white", SLATE_TEXT),
                ("Foldseek, best mode", table[fold][group]["sf"], dict(fc=SILVER), INK, SILVER_TEXT)]

    def count(table, group):
        return f"{num(table['parallax -e 1500'][group]['nq'])} queries"

    panel_heading(fig, split, top, right, "B", "Full list: close to via-align, well ahead of Foldseek",
                  "Just ahead of via-align on SCOPe40, just behind on CATH40")
    panel_b(axes_in(fig, split + 1.58, top - 3.63, right - split - 1.88, 3.2),
            [("SCOPe40", count(scope, "all"), scores(scope, "all")),
             ("CATH40", count(cath, "all"), scores(cath, "all")),
             ("CATH40 subset", count(cath, "q2k"), scores(cath, "q2k"))])

    false, skew = data["false_matches"], data["contamination_ecod"]["recall_at_0.5pct_all"]

    def added(key):
        n = re.findall(r"\d+", key)
        return ("ECOD set alone" if not n else f"+{n[0]} two-domain chains" if "two_domain" in key
                else f"+{n[0]} copies each of {n[1]} domains")

    worst = max(v for k, v in false["at_E_0.1"].items() if not k.endswith("_ca_only"))
    panel_heading(fig, left, low, split - 0.2, "C", f"{'At most ' if worst else ''}{num(worst)} of "
                  f"{num(false['pure_decoys_tested'])} full-backbone decoys matched at E \u2264 0.1",
                  "PARALLAX only; decoys are reversed, mirrored, scrambled or artificial")
    panel_c_counts(fig, left + 0.34, low - 0.64, false)
    panel_c_recall(fig, left + 4.34, low - 0.64, split - 0.34 - left - 4.34, [(added(k), v) for k, v in skew.items()])

    hundred = data["hundred_thousand"]
    heaviest = max(v["peak_mib"] for k, v in hundred["search"].items() if k.startswith("parallax"))
    memory = hundred["search"]["via_align --max-hits 500"]["peak_mib"] / heaviest  # the closest of the 16-thread runs
    panel_heading(fig, split, low, right, "D", "Full list: faster than via-align, "
                  f"~{num(10 * round(memory / 10))}\u00d7 less memory",
                  "100,000 structures, 16 threads; similar accuracy; Foldseek fastest")
    queries = panel_d(fig, split + 0.04, low - 0.64, right, hundred)

    modes = [MODES[best(table, "foldseek", lambda r: r["all"]["sf"])] for table in (scope, cath, ecod)]
    footnotes(fig, modes, queries, false, left, 1.1, right - left)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--font-dir", help="folder of .ttf files to load before drawing")
    args = parser.parse_args()
    base.setup_fonts(args.font_dir)
    fig = build(json.loads(DATA.read_text()))
    fig.savefig(f"{STEM}.png", metadata={"Software": None})
    fig.savefig(f"{STEM}.pdf", metadata={"CreationDate": None, "Creator": None, "Producer": None})
    print(f"wrote {STEM}.png and {STEM}.pdf")


if __name__ == "__main__":
    main()
