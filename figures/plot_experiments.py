"""Rebuild bounds.pdf and elimination_scale.pdf from recorded JSONL."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogFormatterMathtext, PercentFormatter


FIGURES = Path(__file__).resolve().parent
RECORDS = FIGURES.parent / "artifact" / "recorded"
NETWORKS = {
    "CS-Aarhus": "Aarhus",
    "Lazega-Law-Firm": "Lazega",
    "Vickers-Chan-7th-Graders": "Vickers–Chan",
    "EU-Air-Transportation-Multiplex": "EU Air",
}
BLUE = "#176379"
RUST = "#943F1D"
DARK = "#30363A"
GRID = "#D7DCDE"


def records(name):
    with (RECORDS / name).open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def save(fig, name):
    fig.savefig(FIGURES / name, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def width_reduction(row, field):
    lower, upper = row[field]
    assert lower <= row["lo"] <= row["hi"] <= upper and lower < upper
    return 1 - (row["hi"] - row["lo"]) / (upper - lower)


def bounds_figure():
    rows = records("results.jsonl")
    assert len(rows) == len({row["id"] for row in rows}) == 64
    fig, axes = plt.subplots(2, 2, figsize=(150 / 25.4, 87 / 25.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.135, right=0.987, bottom=0.18, top=0.835, hspace=0.45, wspace=0.13)
    handles = []
    for panel, ((network, label), ax) in enumerate(zip(NETWORKS.items(), axes.flat)):
        group = [row for row in rows if row["id"].split("/")[0] == network]
        assert len(group) == 16
        # Stable sorting preserves the archive order used by the original bounds figure.
        group.sort(key=lambda row: width_reduction(row, "triangle_bounds"))
        for field, shape, color in (("triangle_bounds", "o", BLUE), ("scope_bounds", "^", RUST)):
            points = ax.scatter(range(1, 17), [width_reduction(row, field) for row in group],
                                color=color, s=15, marker=shape, linewidths=0.35, zorder=3)
            if panel == 0:
                handles.append(points)
        ax.set_title(label, loc="left", fontsize=9, weight="bold", pad=3)
        ax.set_xlim(0.4, 16.6)
        ax.set_xticks([1, 4, 8, 12, 16])
        ax.set_ylim(-0.04, 1.04)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.tick_params(axis="y", length=0, pad=3)
        ax.grid(axis="y", color=GRID, lw=0.55)
    fig.legend(handles, ["Triangle-wise relaxation", "Grouped relaxation"],
               loc="upper center", bbox_to_anchor=(0.52, 1.005), ncol=2,
               frameon=False, fontsize=9, handlelength=1.0, columnspacing=1.8)
    fig.text(0.56, 0.035, "Configuration ranked by triangle-wise width reduction",
             ha="center", fontsize=9)
    fig.text(0.016, 0.505, "Reduction in bound width", va="center", rotation=90, fontsize=9)
    save(fig, "bounds.pdf")


def scale_figure():
    followup = [r for r in records("scale_results.jsonl") if r["cohort"] == "follow_up"]
    assert len(followup) == len({row["id"] for row in followup}) == 10
    assert {row["additions_limit"] for row in followup} == {80_000_000}
    assert {row["width_limit"] for row in followup} == {18}
    assert {row["virtual_memory_limit_MiB"] for row in followup} == {768}
    cap = followup[0]["additions_limit"]
    fig, ax = plt.subplots(figsize=(4.28, 2.86))
    fig.subplots_adjust(left=0.31, right=0.977, top=0.88, bottom=0.16)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=0.55)
    ax.axvline(cap, color=DARK, linewidth=1, ls=(0, (3, 2)))
    y = 0
    tick_positions = []
    tick_labels = []
    for network, label in NETWORKS.items():
        network_rows = sorted((r for r in followup if r["id"].split("/")[0] == network),
                              key=lambda r: r["bits"])
        assert network_rows
        first = y
        for row in network_rows:
            assert row["id"].split("/")[1:3] == ["random", "107"]
            over_cap = row["width"] > row["width_limit"] or row["estimated_additions"] > cap
            assert row["status"] == ("unsolved_budget" if over_cap else "solved")
            ax.plot(row["estimated_additions"], y, "x" if over_cap else "o",
                    color=RUST if over_cap else BLUE, ms=5.5, mew=1.4)
            tick_positions.append(y)
            tick_labels.append(str(row["bits"]))
            y -= 1
        midpoint = (first + y + 1) / 2
        ax.text(-0.14, midpoint, label, transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=8.5)
        if y > -10:
            ax.axhline(y - 0.03, color=GRID, lw=0.55)
        y -= 0.9
    ax.set_yticks(tick_positions, tick_labels)
    ax.set_ylim(min(tick_positions) - 0.65, 0.7)
    ax.set_xscale("log")
    ax.set_xlim(100, 4e12)
    ax.set_xticks([10 ** k for k in range(2, 13, 2)])
    ax.xaxis.set_major_formatter(LogFormatterMathtext(base=10))
    ax.set_xlabel("Estimated table additions (both passes)")
    ax.tick_params(axis="y", length=0, pad=4)
    ax.text(-0.027, 1.024, "Pairs", transform=ax.transAxes, ha="right",
            fontsize=7.5, color=DARK)
    handles = [
        Line2D([], [], ls="none", marker="o", color=BLUE, ms=5, label="Certified"),
        Line2D([], [], ls="none", marker="x", color=RUST, ms=5.5, mew=1.4, label="Declined"),
        Line2D([], [], ls=(0, (3, 2)), color=DARK, lw=1, label="Addition cap"),
    ]
    fig.legend(handles=handles, ncol=3, loc="upper center", frameon=False,
               handlelength=1.3, columnspacing=1.35, bbox_to_anchor=(0.52, 1.015))
    save(fig, "elimination_scale.pdf")


if __name__ == "__main__":
    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8.5,
        "text.color": DARK, "axes.labelcolor": DARK, "xtick.color": DARK,
        "ytick.color": DARK, "axes.edgecolor": DARK, "axes.linewidth": 0.65,
        "xtick.major.width": 0.6, "xtick.major.size": 3, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    }):
        bounds_figure()
        scale_figure()
