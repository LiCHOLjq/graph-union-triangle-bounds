"""Draw the two analytical examples in the manuscript using Matplotlib."""
from itertools import combinations, product
from math import prod
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon


OUT = Path(__file__).resolve().parent
INK, LAYER_A, LAYER_B = "#24333B", "#15556A", "#A44215"
FAINT, HIGHLIGHT = "#CDD6D7", "#E7F1EF"


def canvas(width, height):
    # Coordinates are in points, so node radii and typography share one scale.
    fig = plt.figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(0, height),
                      aspect="equal")
    ax.set_axis_off()
    return fig, ax


def label(ax, x, y, message, size=10, **kwargs):
    ax.text(x, y, message, fontsize=size, ha="center", va="center", color=INK,
            **kwargs)


def edge(ax, start, end, style):
    x, y = zip(start, end)
    if style in ("a", "shared"):
        ax.plot(x, y, color=LAYER_A, linewidth=2.8 if style == "shared" else 1.8,
                solid_capstyle="round")
    if style in ("b", "shared"):
        ax.plot(x, y, color=LAYER_B, linewidth=1.6, linestyle=(0, (2.7, 2)))
        if style == "shared":
            # White dashes on top of a solid edge distinguish overlap in print.
            ax.plot(x, y, color="white", linewidth=.65, linestyle=(0, (2.7, 2)))


def graph(ax, positions, layer_a, layer_b, radius=6):
    for u, v in sorted(layer_a | layer_b):
        e = (u, v)
        style = "shared" if e in layer_a & layer_b else "a" if e in layer_a else "b"
        edge(ax, positions[u], positions[v], style)
    for vertex, (x, y) in positions.items():
        ax.add_patch(Circle((x, y), radius, fc="white", ec=INK, lw=.85, zorder=3))
        label(ax, x, y - .1, str(vertex), 8.6, zorder=4)


def counts(layer_a, layer_b):
    vertices = set(v for edge_ in layer_a | layer_b for v in edge_)
    triangles = set()
    weighted = 0
    for triple in combinations(sorted(vertices), 3):
        multiplicity = prod(int(e in layer_a) + int(e in layer_b)
                            for e in combinations(triple, 2))
        if multiplicity:
            triangles.add(triple)
            weighted += multiplicity
    return triangles, weighted


def legend(ax, center, height, items):
    offset = 87
    start = center - (len(items) - 1) * offset / 2
    for i, (style, text) in enumerate(items):
        x = start + i * offset
        edge(ax, (x - 37, height), (x - 18, height), style)
        ax.text(x - 13, height, text, color=INK, va="center", fontsize=9.3)


def alignment():
    fig, ax = canvas(406, 159)
    layer_a = {("a", "d"), ("c", "d"), ("c", "e"), ("b", "e")}
    legend(ax, 203, 149, [("a", "Layer A"), ("b", "Layer B")])
    ax.plot([203, 203], [38, 132], color=FAINT, lw=.7)
    for bit, center in enumerate((101, 305)):
        label(ax, center, 126, ("Identity ($x=0$)", "Swap $a$ and $b$ ($x=1$)")[bit],
              11, fontweight="medium")
        positions = {"a": (center - 47, 101), "b": (center + 47, 101),
                     "d": (center - 47, 61), "e": (center + 47, 61),
                     "c": (center, 66)}
        layer_b = {("a", "c")} if bit == 0 else {("b", "c")}
        closed, _ = counts(layer_a, layer_b)
        assert closed == ({("a", "c", "d")} if bit == 0 else {("b", "c", "e")})
        ax.add_patch(Polygon([positions[v] for v in next(iter(closed))],
                             facecolor=HIGHLIGHT, edgecolor="none"))
        graph(ax, positions, layer_a, layer_b)
        label(ax, center, 39, ("Only $acd$ closes", "Only $bce$ closes")[bit], 10)
    ax.axhline(26, xmin=.03, xmax=.97, color=FAINT, lw=.7)
    label(ax, 203, 12, "Over both alignments   ·   Triangle-wise [0, 2]   ·   Exact [1, 1]", 10)
    fig.savefig(OUT / "concept_alignment.pdf", metadata={"Title": "Triangles under one shared alignment bit"})
    plt.close(fig)


def deduplication():
    fig, ax = canvas(428, 166)
    centers = [145, 223, 301, 379]
    legend(ax, 224, 155, [("a", "Layer A"), ("b", "Layer B"), ("shared", "Shared edge")])
    layer_a = set(combinations((0, 2, 4), 2))
    layouts = [
        {0: (0, 20), 2: (-20, -12), 4: (20, -12)},
        {0: (0, 23), 1: (0, -23), 2: (-23, 0), 4: (23, 0)},
        {0: (-27, 15), 2: (-27, -15), 4: (0, 0), 1: (27, 15), 3: (27, -15)},
        {0: (-20, 15), 2: (-34, -11), 4: (-6, -11),
         1: (20, 15), 3: (6, -11), 5: (34, -11)}
    ]
    by_k = {}
    for bits in product(range(2), repeat=3):
        layer_b = set(combinations((bits[0], 2 + bits[1], 4 + bits[2]), 2))
        triangles, q = counts(layer_a, layer_b)
        row = (q, q - len(triangles), len(triangles))
        assert by_k.setdefault(sum(bits), row) == row
    assert list(by_k[k] for k in range(4)) == [(8, 7, 1), (4, 2, 2), (2, 0, 2), (2, 0, 2)]
    for k, center in enumerate(centers):
        label(ax, center, 132, f"$k={k}$", 11)
        vertices_b = tuple(v + int(i < k) for i, v in enumerate((0, 2, 4)))
        layer_b = set(combinations(vertices_b, 2))
        positions = {v: (center + x, 94 + y) for v, (x, y) in layouts[k].items()}
        graph(ax, positions, layer_a, layer_b, radius=5.2)
        for y, value in zip((49, 30, 11), by_k[k]):
            label(ax, center, y, str(value), 10.3, weight="bold" if y == 11 else "normal")
    for y, text in ((49, "Weighted count  $Q$"), (30, "Excess  $Q-T$"),
                    (11, "Union count  $T$")):
        ax.text(4, y, text, fontsize=9.4, color=INK, va="center")
    ax.axhline(62, color=FAINT, lw=.8)
    ax.axhline(20, color=FAINT, lw=.6)
    fig.savefig(OUT / "concept_dedup.pdf", metadata={"Title": "Edge multiplicity in two aligned triangles"})
    plt.close(fig)


if __name__ == "__main__":
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "mathtext.fontset": "dejavusans"}):
        alignment()
        deduplication()
