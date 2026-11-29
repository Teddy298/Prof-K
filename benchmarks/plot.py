"""Plot latency measurements from a CSV produced by latency.py."""
import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.csv.open(newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: int(row["n"]))
    if not rows:
        parser.error("empty benchmark CSV")
    first = rows[0]
    x = [math.log2(int(row["n"])) for row in rows]
    background, ink = "#F6F8FB", "#172B43"
    fig, ax = plt.subplots(figsize=(9.6, 4.0), facecolor=background)
    ax.set_facecolor(background)
    fig.subplots_adjust(left=0.105, right=0.965, bottom=0.17, top=0.72)
    fig.text(0.035, 0.9, "Exact top-k latency", fontsize=22, color=ink, weight="bold")
    gpu = first["gpu"].removeprefix("NVIDIA GeForce ").removeprefix("NVIDIA ")
    subtitle = f"{gpu}   /   k = {int(first['k']):,}   /   FP32   /   unsorted output"
    fig.text(0.035, 0.82, subtitle, fontsize=11, color="#405572")
    for field, name, color, marker in [
        ("torch_ms", "torch.topk", "#905017", "s"),
        ("profk_ms", "Prof-K", "#116678", "o"),
    ]:
        ax.plot(x, [float(row[field]) for row in rows], label=name, linewidth=2.5,
                color=color, marker=marker, markersize=6)
    ax.set_xticks(x, [f"$2^{{{int(power)}}}$" for power in x])
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(colors=ink, length=0, pad=6, which="both")
    ax.grid(axis="y", color="#D9DFE7", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("Input size (elements)", color=ink)
    ax.set_ylabel("Latency (ms)", color=ink)
    ax.legend(loc="upper left", frameon=False, ncols=2, labelcolor=ink)
    fig.savefig(args.output, dpi=150, facecolor=background)
    plt.close(fig)


if __name__ == "__main__":
    main()
