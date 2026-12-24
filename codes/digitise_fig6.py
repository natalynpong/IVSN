"""Read the published bar heights and SEMs of Figure 6 (scanpath similarity) from the paper PDF's vectors.

  uvx --with pymupdf --with numpy python digitise_fig6.py s41467-018-06217-x.pdf

Figure 6 is on page 9 (index 8) as vector drawings: 14 filled bars per panel, error bars as vertical
lines above each bar's centre. The y axis is calibrated per panel from the tick labels' centres
(linear fit; the panels carry no separate tick-mark strokes), so values are good to about 0.002.
Prints the dictionary in fig6_digitised.py.
"""
import sys

import numpy as np
import pymupdf

NAMES = ["Human-Within", "Human-Between", "IVSN", "Chance", "IVSN24-23", "IVSN17-16", "IVSN10-9", "IVSN5-4",
         "IVSNrecog", "IVSNsize", "IVSNfIOR", "IVSNAlexNet", "IVSNResNet", "IVSNFastRCNN"]
p = pymupdf.open(sys.argv[1])[8]
words = p.get_text("words")
drs = p.get_drawings()
bars_all = [dr for dr in drs if dr.get("fill") is not None and dr["rect"].width > 2 and dr["rect"].height > 0.3]
segs = [(it[1].x, it[1].y, it[2].x, it[2].y) for dr in drs for it in dr["items"] if it[0] == "l"]
out = {}
for exp, (y0, y1) in zip((1, 2, 3), [(40, 230), (240, 440), (450, 640)]):
    tk = sorted((float(w[4]), (w[1] + w[3]) / 2) for w in words
                if y0 < w[1] < y1 and w[0] < 110 and w[4].replace(".", "", 1).isdigit())
    v, ty = map(np.array, zip(*tk))
    cal = np.poly1d(np.polyfit(ty, v, 1))
    assert np.abs(cal(ty) - v).max() < 0.002
    bars = sorted([b for b in bars_all if y0 < b["rect"].y1 < y1 + 5], key=lambda b: b["rect"].x0)
    assert len(bars) == len(NAMES), len(bars)
    out[exp] = {}
    for nm, b in zip(NAMES, bars):
        r = b["rect"]; cx = (r.x0 + r.x1) / 2
        top = min(min(s[1], s[3]) for s in segs if abs(s[0] - s[2]) < 0.01 and abs(s[0] - cx) < 0.6 and y0 < min(s[1], s[3]) < y1)
        out[exp][nm] = (round(float(cal(r.y0)), 3), round(float(cal(top) - cal(r.y0)), 3))
print("# name: (mean, SEM over 15 subjects)")
print("published = {")
for exp, d in out.items():
    print(f"    {exp}: {{" + ", ".join(f'"{k}": {v}' for k, v in d.items()) + "},")
print("}")
