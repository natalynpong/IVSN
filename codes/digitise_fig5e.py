"""Read the published Figure 5e curves out of the paper PDF's vector graphics.

Panel 5e is vector, not raster, so each curve is a polyline whose vertices can be read exactly.
Needs the article PDF (Nat. Commun. 9:3730, s41467-018-06217-x.pdf; Figure 5 is on page 8) and PyMuPDF:
  uvx --with pymupdf python digitise_fig5e.py ~/Downloads/s41467-018-06217-x.pdf

Calibration: linear fits to the 8 x ticks (fixations 10..80) and the 11 y ticks (0..1).
Per fixation 1..80, a curve's value is its polyline vertex there. Where the plotting software left a
vertex out (collinear runs), the midpoint of that fixation's error bar is used instead (bars are
symmetric), and failing both, linear interpolation. Where both exist they agree within 0.0007.
"ALL" points are the centres of the two circles right of the axis break.
Prints Python lists to paste into fig5e_digitised.py.
"""
import sys

import numpy as np
import pymupdf

page = pymupdf.open(sys.argv[1])[7]
E = [d for d in page.get_drawings() if d["rect"].x0 > 290 and 250 < d["rect"].y0 < 420]   # panel e
col = lambda d: tuple(round(v, 2) for v in (d.get("color") or ()))
wid = lambda d: round(d.get("width") or 0, 2)

axis = [(it[1].x, it[1].y, it[-1].x, it[-1].y) for d in E if col(d) == (0, 0, 0) and wid(d) == 0.5 for it in d["items"]]
x_axis_y = max(s[1] for s in axis if abs(s[1] - s[3]) < 1e-6 and s[2] - s[0] > 100)
y_axis_x = min(s[0] for s in axis if abs(s[0] - s[2]) < 1e-6 and abs(s[1] - s[3]) > 100)
xt = sorted(s[0] for s in axis if abs(s[0] - s[2]) < 1e-6 and abs(s[1] - x_axis_y) < 0.05 and s[3] > s[1])
yt = sorted((s[1] for s in axis if abs(s[1] - s[3]) < 1e-6 and abs(s[0] - y_axis_x) < 0.05 and s[2] < s[0]), reverse=True)
assert len(xt) == 8 and len(yt) == 11, (xt, yt)
kx = np.polyfit(xt, np.arange(10, 90, 10), 1)
ky = np.polyfit(yt, np.linspace(0, 1, 11), 1)

series = {"humans": ((0.87, 0.18, 0.16), (0.87, 0.17, 0.16)),     # (polyline colour, error-bar colour)
          "ivsn": ((0.13, 0.45, 0.71), (0.12, 0.45, 0.71)),
          "chance": ((0.35, 0.35, 0.35), (0.27, 0.27, 0.27))}
out = {}
for name, (lc, bc) in series.items():
    line = [d for d in E if col(d) == lc and len(d["items"]) > 10]
    assert len(line) == 1, name
    pts = [line[0]["items"][0][1]] + [it[-1] for it in line[0]["items"]]
    fx = np.polyval(kx, [q.x for q in pts])
    assert np.abs(fx - fx.round()).max() < 0.1, name               # one vertex per (integer) fixation
    vertex = dict(zip(fx.round().astype(int), np.polyval(ky, [q.y for q in pts])))
    bars = {}
    for d in E:
        if col(d) == bc and wid(d) == 0.68 and len(d["items"]) == 1:
            a, b = d["items"][0][1], d["items"][0][-1]
            if abs(a.x - b.x) < 1e-6:                               # vertical bar, not a cap
                bars[int(round(np.polyval(kx, a.x)))] = float(np.polyval(ky, (a.y + b.y) / 2))
    both = [abs(vertex[f] - bars[f]) for f in vertex if f in bars]
    known = {**bars, **vertex}
    f_known = sorted(f for f in known if 1 <= f <= 80)
    v = np.interp(np.arange(1, 81), f_known, [known[f] for f in f_known])
    out[name] = v
    print(f"# {name}: {len(vertex)} vertices, {len(bars)} error bars, vertex vs bar max {max(both):.4f}, "
          f"interpolated at {sorted(set(range(1, 81)) - set(f_known))}")
    print(f"{name} = [" + ", ".join(f"{x:.3f}" for x in v) + "]")
for d in E:
    if len(d["items"]) == 4 and d["items"][0][0] == "c" and wid(d) == 1.35 and d["rect"].x0 > 490:
        print(f"{'humans' if col(d)[0] > 0.5 else 'ivsn'}_all = {np.polyval(ky, (d['rect'].y0 + d['rect'].y1) / 2):.3f}")
