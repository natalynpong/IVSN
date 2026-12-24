"""Read the published Figure 4e curves out of the paper PDF's vector graphics, at every fixation 1..30.

Panel 4e is vector, as 5e is, so each curve is a polyline whose vertices can be read exactly.
Same method as digitise_fig5e.py. Needs the article PDF (Nat. Commun. 9:3730, s41467-018-06217-x.pdf;
Figure 4 is on page 7) and PyMuPDF:
  uvx --with pymupdf python digitise_fig4e.py ~/Downloads/s41467-018-06217-x.pdf

Calibration: linear fits to the 6 x ticks (fixations 5..30) and the 11 y ticks (0..1).
Per fixation, a curve's value is its polyline vertex there. Where the plotting software left a vertex
out (collinear runs), the midpoint of that fixation's error bar is used instead (bars are symmetric).
Chance is a dashed polyline drawn together with its own small error bars; its vertices are the
endpoints of the sloped segments, its bars the vertical ones.
"ALL" points are the centres of the two circles right of the axis break.
Prints Python lists for the values at fixations 1..30.
"""
import sys

import numpy as np
import pymupdf

page = pymupdf.open(sys.argv[1])[6]
E = [d for d in page.get_drawings() if d["rect"].x0 > 290 and 250 < d["rect"].y0 < 420]   # panel e
col = lambda d: tuple(round(v, 2) for v in (d.get("color") or ()))
wid = lambda d: round(d.get("width") or 0, 2)

axis = [(it[1].x, it[1].y, it[-1].x, it[-1].y) for d in E if col(d) == (0, 0, 0) and wid(d) == 0.5 for it in d["items"]]
x_axis_y = max(s[1] for s in axis if abs(s[1] - s[3]) < 1e-6 and s[2] - s[0] > 100)
y_axis_x = min(s[0] for s in axis if abs(s[0] - s[2]) < 1e-6 and abs(s[1] - s[3]) > 100)
xt = sorted(s[0] for s in axis if abs(s[0] - s[2]) < 1e-6 and abs(s[1] - x_axis_y) < 0.05 and s[3] > s[1])
yt = sorted((s[1] for s in axis if abs(s[1] - s[3]) < 1e-6 and abs(s[0] - y_axis_x) < 0.05 and s[2] < s[0]), reverse=True)
assert len(xt) == 6 and len(yt) == 11, (xt, yt)
kx = np.polyfit(xt, np.arange(5, 35, 5), 1)
ky = np.polyfit(yt, np.linspace(0, 1, 11), 1)
X = lambda x: float(np.polyval(kx, x))
Y = lambda y: float(np.polyval(ky, y))
FIX = np.arange(1, 31)


def report(name, vertex, bars):
    both = [abs(vertex[f] - bars[f]) for f in vertex if f in bars]
    known = {**bars, **vertex}
    f_known = sorted(f for f in known if 1 <= f <= 30)
    missing = sorted(set(FIX) - set(f_known))
    v = np.interp(FIX, f_known, [known[f] for f in f_known])
    print(f"# {name}: {len(vertex)} vertices, {len(bars)} error bars, vertex vs bar max {max(both):.4f}, "
          f"interpolated at {missing}")
    print(f"{name} = [" + ", ".join(f"{x:.3f}" for x in v) + "]")
    return v


out = {}
for name, lc, bw in (("humans", (0.87, 0.17, 0.16), 1.38), ("ivsn", (0.12, 0.45, 0.71), 2.07)):
    line = [d for d in E if col(d) == lc and wid(d) == 1.38 and len(d["items"]) > 10]
    assert len(line) == 1, name
    pts = [line[0]["items"][0][1]] + [it[-1] for it in line[0]["items"]]
    fx = np.array([X(q.x) for q in pts])
    assert np.abs(fx - fx.round()).max() < 0.1, name               # one vertex per (integer) fixation
    vertex = dict(zip(fx.round().astype(int), [Y(q.y) for q in pts]))
    bars = {}
    for d in E:
        if col(d) == lc and wid(d) == bw and len(d["items"]) == 1:
            a, b = d["items"][0][1], d["items"][0][-1]
            if abs(a.x - b.x) < 1e-6 and abs(a.y - b.y) > 1e-6:      # vertical bar, not a cap
                bars[int(round(X(a.x)))] = Y((a.y + b.y) / 2)
    out[name] = report(name, vertex, bars)

vertex, bars = {}, {}
for d in E:
    if col(d) == (0, 0, 0) and wid(d) == 0.69 and len(d["items"]) > 5:   # dashed chance curve + its bars
        for it in d["items"]:
            a, b = it[1], it[-1]
            if abs(a.x - b.x) < 1e-6 and abs(a.y - b.y) > 1e-6:
                bars[int(round(X(a.x)))] = Y((a.y + b.y) / 2)
            elif abs(a.y - b.y) > 1e-6:                                # sloped: a line segment
                for q in (a, b):
                    f = X(q.x)
                    assert abs(f - round(f)) < 0.1, f
                    vertex[int(round(f))] = Y(q.y)
out["chance"] = report("chance", vertex, bars)

for d in E:
    if len(d["items"]) == 4 and d["items"][0][0] == "c" and wid(d) == 1.38 and d["rect"].x0 > 490:
        print(f"{'humans' if col(d)[0] > 0.5 else 'ivsn'}_all = {Y((d['rect'].y0 + d['rect'].y1) / 2):.3f}")
