"""Read the "Humans without oracle" curves (thin red) of Supplementary Figure 12C-D.

The supplementary PDF (41467_2018_6217_MOESM1_ESM.pdf, from Europe PMC, PMC6137219) holds Figure S12 as a
2525x2072 JPEG on page 32, so this is a pixel reading, not a vector one:
  uvx --with pymupdf --with pillow --with numpy python digitise_figS12.py 41467_2018_6217_MOESM1_ESM.pdf

Calibration: linear fits to the x ticks (panel C: fixations 5..30; panel D: 10..80) and the y ticks
(0 and 1). At each fixation's column, the red runs are found; the run containing the thick "Humans"
curve (the published Figure 4e / 5e curve, known from the vector readings in fig4e_digitised.py and
fig5e_digitised.py) is the oracle curve, and the nearest red run below it is the thin curve.
Check: reading the thick curve the same way reproduces its vector values within 0.007, and the
chance curve within 0.002.
Where no separate thin run is found it is left as NaN: C 25-30 and D 2-3, where the thin curve merges
into the thick one, and D 80, the last point. In D at 65, 67, 70-72 the chance curve's black error bars cover it; those values are
interpolated between neighbours, which agree within 0.005. Prints arrays for figS12_digitised.py.
"""
import io
import sys

import numpy as np
import pymupdf
from PIL import Image

import fig4e_digitised as D4
import fig5e_digitised as D5

page = pymupdf.open(sys.argv[1])[31]
xref = max(page.get_images(full=True), key=lambda im: im[2] * im[3])[0]
a = np.asarray(Image.open(io.BytesIO(page.parent.extract_image(xref)["image"])).convert("RGB")).astype(int)
assert a.shape[:2] == (2072, 2525), a.shape
red = (a[..., 0] > 170) & (a[..., 1] < 120) & (a[..., 2] < 120)
blk = a.max(2) < 90


def axes(x0, x1, y0, y1):
    """y-axis column, x-axis row, x tick columns and y tick rows inside a panel box."""
    sub = blk[y0:y1, x0:x1]
    cx, ry = x0 + int(sub.sum(0).argmax()), y0 + int(sub.sum(1).argmax())
    cols = np.where(blk[ry + 2:ry + 14, cx - 5:x1].sum(0) >= 6)[0] + cx - 5
    xt = [g.mean() for g in np.split(cols, np.where(np.diff(cols) > 2)[0] + 1)]
    rows = np.where(blk[y0:ry + 3, cx - 14:cx - 2].sum(1) >= 6)[0] + y0
    yt = [g.mean() for g in np.split(rows, np.where(np.diff(rows) > 2)[0] + 1)]
    return ry, xt, yt


def runs(c, top, bot):
    ys = np.where(c[top:bot])[0] + top
    return [(g[0], g[-1]) for g in np.split(ys, np.where(np.diff(ys) > 1)[0] + 1)] if len(ys) else []


PANELS = {"exp2": dict(box=(1300, 2450, 40, 960), ticks=[5, 10, 15, 20, 25, 30], N=30, thick=D4.humans),
          "exp3": dict(box=(1300, 2450, 1060, 2000), ticks=[10, 20, 30, 40, 50, 60, 70, 80], N=80, thick=D5.humans)}
for name, p in PANELS.items():
    ry, xt, yt = axes(*p["box"])
    xt = xt[1:]                                    # first tick is fixation 1; fit on the regular ones
    assert len(xt) == len(p["ticks"]) and len(yt) == 11, (name, xt, yt)
    X = np.poly1d(np.polyfit(p["ticks"], xt, 1))
    Yp = np.poly1d(np.polyfit([0, 1], [yt[-1], yt[0]], 1))
    V = np.poly1d(np.polyfit([yt[-1], yt[0]], [0, 1], 1))
    top, bot = p["box"][2] + 20, ry
    thin = np.full(p["N"], np.nan)
    check = []
    for n in range(1, p["N"] + 1):
        x = int(round(X(n)))
        R = runs(red[:, x - 1:x + 2].any(1), top, bot)
        k = [r for r in R if r[0] - 3 <= Yp(p["thick"][n - 1]) <= r[1] + 3]
        if not k:
            continue
        check.append(abs(V((k[0][0] + k[0][1]) / 2) - p["thick"][n - 1]))
        below = [r for r in R if r[0] > k[0][1] and V((r[0] + r[1]) / 2) > p["thick"][n - 1] - 0.15]
        if below:
            thin[n - 1] = V((below[0][0] + below[0][1]) / 2)
    known = np.where(~np.isnan(thin))[0]
    gaps = [i for i in range(known[0], known[-1]) if np.isnan(thin[i])]
    interp = [i + 1 for i in gaps if known[0] < i < known[-1] and (i + 1) > 10]        # interior, past the start
    for n in interp:
        thin[n - 1] = np.interp(n - 1, known, thin[known])
    print(f"# {name}: thick read-back max |diff| {max(check):.3f}; interpolated at {interp}; "
          f"unreadable at {[i + 1 for i in range(p['N']) if np.isnan(thin[i])]}")
    print(f"{name}_no_oracle = np.array([" + ", ".join("np.nan" if np.isnan(v) else f"{v:.3f}" for v in thin) + "])")
