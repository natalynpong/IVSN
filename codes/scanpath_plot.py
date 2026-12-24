"""Scanpath drawing for the Figure 5 panels: the 4c conventions from exp2_naturaldesign_ivsn.ipynb.

Yellow circles, numbered from 1 for the first fixation away from the start; the start circle is
unnumbered unless start_label is given (4c and 5c number it 0). With offset_labels, numbers are 16 pt
yellow with a black outline, placed just outside each circle on the side away from the scanpath there.
Arrows are shortened to the circles and curve where they would cross another circle.
repel() runs adjustText on panels whose labels still overlap, with leader lines to their circles.
"""
import matplotlib.patheffects as pe
import numpy as np
from adjustText import adjust_text
from matplotlib.patches import Circle, FancyArrowPatch


def draw_scanpath(ax, pts, start, r, fs, lw=3, start_label=None, offset_labels=False):
    path = [tuple(start)] + [tuple(q) for q in pts]
    labels = {}
    if start_label is not None:
        labels[path[0]] = [start_label]
    for i, q in enumerate(pts):
        labels.setdefault(tuple(q), []).append(str(i + 1))
    for q in set(path):
        ax.add_patch(Circle(q, r, fill=False, ec="yellow", lw=lw))
    texts = []
    for q, ns in labels.items():
        s, size = ",".join(ns), fs if len(ns) == 1 else 0.8 * fs
        if not offset_labels:
            texts.append(ax.text(*q, s, color="yellow", fontsize=size, ha="center", va="center", weight="bold"))
            continue
        nbrs = {path[j + d] for j, p_ in enumerate(path) if p_ == q for d in (-1, 1)
                if 0 <= j + d < len(path) and path[j + d] != q}
        units = [np.subtract(q, n, dtype=float) / np.hypot(*np.subtract(q, n, dtype=float)) for n in nbrs]
        u = np.sum(units, axis=0) if units else np.array([-1.0, -1.0])
        if np.hypot(*u) < 0.3:
            u = np.array([-units[0][1], units[0][0]]) if units else np.array([-1.0, -1.0])
        u = u / np.hypot(*u)
        x, y = np.add(q, 1.15 * r * u)
        ha = "left" if u[0] > 0.38 else "right" if u[0] < -0.38 else "center"
        va = "top" if u[1] > 0.38 else "bottom" if u[1] < -0.38 else "center"    # image y points down
        t = ax.text(x, y, s, color="yellow", fontsize=size, ha=ha, va=va, weight="bold",
                    path_effects=[pe.withStroke(linewidth=3, foreground="black")])
        t.circle = q
        texts.append(t)
    for a_, b_ in zip(path[:-1], path[1:]):
        d = np.subtract(b_, a_, dtype=float)
        L = np.hypot(*d)
        if L <= 2 * r:
            continue
        u = d / L
        crosses = any(q not in (a_, b_) and 0 < np.dot(np.subtract(q, a_), u) < L
                      and abs(u[0] * (q[1] - a_[1]) - u[1] * (q[0] - a_[0])) < r for q in set(path))
        ax.add_patch(FancyArrowPatch(tuple(a_ + r * u), tuple(b_ - r * u), arrowstyle="-|>",
                                     connectionstyle="arc3,rad=0.35" if crosses else "arc3",
                                     mutation_scale=15, color="yellow", lw=2, shrinkA=0, shrinkB=0))
    return texts


def label_collisions(fig, texts):
    fig.canvas.draw()
    bb = [t.get_window_extent() for t in texts]
    return [(texts[i].get_text(), texts[j].get_text()) for i in range(len(bb)) for j in range(i + 1, len(bb))
            if bb[i].overlaps(bb[j])]


def repel(fig, ax, texts):
    """adjustText on overlapping labels; returns (overlaps before, overlaps after)."""
    hits = label_collisions(fig, texts)
    if hits:
        adjust_text(texts, ax=ax, target_x=[t.circle[0] for t in texts], target_y=[t.circle[1] for t in texts],
                    expand=(1.15, 1.3), force_text=(0.4, 0.6), max_move=None, iter_lim=2000,
                    arrowprops=dict(arrowstyle="-", color="yellow", lw=1.2))
    return hits, label_collisions(fig, texts)
