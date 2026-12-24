"""Digitise the dashed "Chance" curve of the published Figure 4e (one square marker per fixation).

SUPERSEDED by digitise_fig4e.py, which reads all three curves from the PDF's vector graphics.
Its output is kept as fig4e_digitised.chance_png (within 0.001 of the vector reading).

The figure image is not in the repo. Download the publisher's full-resolution PNG (1756x1504):
  https://media.springernature.com/full/springer-static/image/art%3A10.1038%2Fs41467-018-06217-x/MediaObjects/41467_2018_6217_Fig4_HTML.png
and run:  python digitise_fig4e_chance.py Fig4.png

Calibration: linear fits to the 11 y ticks (0..1) and the x ticks at fixations 5..30.
Each chance value is the vertical centre of the black marker at that fixation.
As a check, the blue and red curves are read at the fixations of fig4e_digitised.py and compared
with the values there. The result was pasted into fig4e_digitised.chance (now chance_png).
"""
import sys

import numpy as np
from PIL import Image

import fig4e_digitised as D

a = np.asarray(Image.open(sys.argv[1]).convert("RGB")).astype(int)
assert a.shape[:2] == (1504, 1756), f"expected the 1756x1504 publisher PNG, got {a.shape[1]}x{a.shape[0]}"
R, G, B = a[..., 0], a[..., 1], a[..., 2]
black = (R < 80) & (G < 80) & (B < 80)
red = (R > 180) & (G < 90) & (B < 90)
blue = (B > 150) & (R < 90) & (G > 80) & (G < 160)
AX_X, AX_Y, TOP = 965, 1404, 840          # panel e: y-axis column, x-axis row, top of the plot area


def runs(idx):
    return [g.mean() for g in np.split(np.array(idx), np.where(np.diff(idx) > 1)[0] + 1)]


# ticks point outward: left of the y-axis, below the x-axis
col = black[:, AX_X - 7:AX_X - 1].sum(1)
ytick = np.array(runs([y for y in range(830, AX_Y + 4) if col[y] >= 5]))
row = black[AX_Y + 2:AX_Y + 8, :].sum(0)
xtick = np.array(runs([x for x in range(AX_X - 3, 1700) if row[x] >= 5]))
assert len(ytick) == 11 and len(xtick) == 6, (ytick, xtick)
ky = np.polyfit(ytick, np.linspace(1, 0, 11), 1)
kpx = np.polyfit([5, 10, 15, 20, 25, 30], xtick, 1)
px = lambda n: int(round(np.polyval(kpx, n)))
val = lambda y: float(np.polyval(ky, y))


def marker(mask, n, half=5, minw=7):
    # vertical centre of the square marker at fixation n: rows where the mask spans >= minw px
    w = mask[TOP:AX_Y - 2, px(n) - half:px(n) + half + 1].sum(1)
    rows = np.where(w >= minw)[0] + TOP
    g = max(np.split(rows, np.where(np.diff(rows) > 1)[0] + 1), key=len)
    return val(g.mean())


def centroid(mask, n, half=2):
    ys = np.where(mask[TOP:AX_Y - 2, px(n) - half:px(n) + half + 1].any(1))[0] + TOP
    return val(ys.mean())


chance = np.array([marker(black, n) for n in D.fx_chance])   # D.chance is now the vector reading; this script is superseded
print("chance =", ", ".join(f"{v:.3f}" for v in chance))
print("max |diff| from fig4e_digitised.chance_png:", f"{np.abs(chance - D.chance_png).max():.4f}")
ivsn = np.array([marker(blue, n) for n in D.fx7])
hum = np.array([centroid(red, n) for n in D.fx7])
print(f"calibration check, max |diff| from fig4e_digitised: IVSN {np.abs(ivsn - D.ivsn7).max():.3f}, "
      f"humans {np.abs(hum - D.humans7).max():.3f}")
