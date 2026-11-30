"""Rate-distortion plots per clip from every results/<method>/summary.csv.

  python eval/plot_rd.py [--results results] [--out results/plots]

Left: size -> masked SSIM (higher is better). Right: size -> masked flicker delta (lower is better).
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Fixed categorical order (validated reference palette slots 1..3); colour follows the method.
METHOD_ORDER = ["baseline", "ours", "prev"]
SLOTS = ["#257de0", "#f47230", "#00b894"]
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
LABELS = {"baseline": "ffmpeg + gifsicle (ROI palette)", "ours": "importance-guided",
          "prev": "previous workflow (64 colours)"}


def method_color(m, seen):
    order = METHOD_ORDER + sorted(x for x in seen if x not in METHOD_ORDER)
    return SLOTS[order.index(m) % len(SLOTS)]


def load(results):
    rows = []
    for summary in sorted(Path(results).glob("*/summary.csv")):
        with open(summary, newline="", encoding="utf-8") as f:
            rows += list(csv.DictReader(f))
    return rows


def style_axis(ax, ylabel):
    ax.set_facecolor(SURFACE)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9, length=0)
    ax.set_xlabel("file size (MB, 10^6 B)", color=TEXT2, fontsize=9)
    ax.set_ylabel(ylabel, color=TEXT2, fontsize=9)


def plot_clip(clip, rows, out_dir):
    from matplotlib.lines import Line2D

    methods = sorted({r["method"] for r in rows},
                     key=lambda m: (m not in METHOD_ORDER, METHOD_ORDER.index(m) if m in METHOD_ORDER else 0, m))
    caps = sorted({float(r["cap_mb"]) for r in rows if r["cap_mb"] != "fixed"})
    fixed_x = [int(r["bytes"]) / 1e6 for r in rows if r["status"] == "fixed"]
    lo, hi = min(caps + fixed_x), max(caps + fixed_x)
    fig = plt.figure(figsize=(10, 4.8), dpi=150, facecolor=SURFACE)
    gs = fig.add_gridspec(2, 2, height_ratios=[5, 0.35 + 0.25 * len(methods)], hspace=0.08)
    panels = [("masked_ssim", "masked SSIM (I > 0.5)  ↑ better"),
              ("flicker_delta", "masked flicker, out − source  ↓ better")]
    for col, (key, ylabel) in enumerate(panels):
        ax = fig.add_subplot(gs[0, col])
        strip = fig.add_subplot(gs[1, col], sharex=ax)
        style_axis(ax, ylabel)
        ax.set_xlabel("")
        ax.tick_params(labelbottom=False)
        for c in caps:
            for a in (ax, strip):
                a.axvline(c, color=TEXT2, linewidth=0.8, linestyle=(0, (2, 3)), zorder=0)
            ax.annotate(f"{c:g} MB", (c, 1), xycoords=("data", "axes fraction"), xytext=(0, 4),
                        textcoords="offset points", color=TEXT2, fontsize=8, ha="center")
        if key == "flicker_delta":
            ax.axhline(0, color=TEXT2, linewidth=0.8, zorder=0)
        for i, m in enumerate(methods):
            color = method_color(m, methods)
            pts = sorted((int(r["bytes"]) / 1e6, float(r[key])) for r in rows
                         if r["method"] == m and r["status"] == "ok")
            if pts:
                xs, ys = zip(*pts)
                ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=8,
                        markeredgecolor=SURFACE, markeredgewidth=2)
            for r in (r for r in rows if r["method"] == m and r["status"] == "fixed"):
                x, y = int(r["bytes"]) / 1e6, float(r[key])
                ax.plot([x], [y], marker="D", markersize=8, markerfacecolor=SURFACE, markeredgecolor=color,
                        markeredgewidth=2, linestyle="none")
                ax.annotate(f"lossy={r['param']}", (x, y), xytext=(0, 9), textcoords="offset points",
                            color=TEXT2, fontsize=8, ha="center")
            # "No fit" strip: one row per method, an x at every cap the method cannot reach.
            bad = [float(r["cap_mb"]) for r in rows if r["method"] == m and r["status"] == "infeasible"]
            strip.plot(bad, [i] * len(bad), marker="x", markersize=7, markeredgewidth=2, color=color, linestyle="none")
        strip.set_ylim(len(methods) - 0.5, -0.5)
        strip.set_yticks([])
        strip.set_facecolor(SURFACE)
        for s_ in ("top", "right", "left"):
            strip.spines[s_].set_visible(False)
        strip.spines["bottom"].set_color(GRID)
        strip.tick_params(colors=TEXT2, labelsize=9, length=0)
        strip.set_ylabel("no fit", color=TEXT2, fontsize=8, rotation=0, ha="right", va="center")
        strip.set_xlabel("file size (MB, 10^6 B)", color=TEXT2, fontsize=9)
        ax.set_xlim(lo - 0.15, hi + 0.15)

    r0 = rows[0]
    title = f"{clip}: {r0['width']}×{r0['height']} @ {r0['fps']} fps, {r0['frames']} frames"
    if r0.get("src_width"):
        title += f" (source {r0['src_width']}×{r0['src_height']})"
    fig.suptitle(title, color=TEXT, fontsize=11, x=0.01, ha="left")
    handles = [Line2D([], [], color=method_color(m, methods), linewidth=2, marker="o", markersize=7,
                      markeredgecolor=SURFACE, label=LABELS.get(m, m)) for m in methods]
    if fixed_x:
        handles.append(Line2D([], [], color=TEXT2, marker="D", markersize=7, markerfacecolor=SURFACE,
                              linestyle="none", label="fixed setting as used (no cap)"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.95), ncol=len(handles), frameon=False,
               fontsize=8.5, labelcolor=TEXT)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.82, bottom=0.12, wspace=0.25)
    out = Path(out_dir) / f"{clip}_rd.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    return out


def plot_all(results, out_dir):
    by_clip = defaultdict(list)
    for r in load(results):
        by_clip[r["clip"]].append(r)
    return [plot_clip(c, rows, out_dir) for c, rows in sorted(by_clip.items())]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/plots")
    args = ap.parse_args()
    for p in plot_all(args.results, args.out):
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
