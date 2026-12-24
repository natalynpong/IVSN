"""Experiment 2 IVSN runs against the IVSN (blue, "IVSNoracle") curve digitised from Figure 4e.

Convention (a): fixation n = search count n, so a forced centre fixation is fixation 1.
Also checks that, with the forced centre, the images found on the centre fixation are exactly
the stimulus-defined set E (target box overlaps the central 200x200 window; 27 images).
Run from codes/. Rows whose result file is missing are skipped.
"""
import os
import pickle

import numpy as np

import exp2_paper_config as P
import fig4e_digitised as D

assert os.path.exists("utils.py"), "run from codes/"
R = "../results/NaturalDesign/"
fx, paper = D.fx, D.ivsn          # digitised Figure 4e IVSN curve (fig4e_digitised.py)

# E: same overlap test as the search, with the window at the centre (x-99..x+100)
cx, cy, h = P.W // 2, P.H // 2, P.WIN // 2
E = set()
for n in range(1, 241):
    x0, y0, x1, y1 = P.bbox(n)
    if not (cx + h < x0 or cx - h + 1 > x1 or cy + h < y0 or cy - h + 1 > y1):
        E.add(n)

runs = {"lab notebook run (myrun), (a)": "IVSN_res_myrun.pkl",
        "paper config, forced centre, (a)": "IVSN_res_paperconfig.pkl",
        "paper config, no forced centre": "IVSN_res_paperconfig_nocentre.pkl",
        "CAFFE, forced centre, (a)": "IVSN_res_paperconfig_caffe.pkl",
        "CAFFE, no forced centre": "IVSN_res_paperconfig_caffe_nocentre.pkl"}

if __name__ == "__main__":
    print(f"|E| = {len(E)}")
    print(f"{'':34s}" + "".join(f"{n:>7d}" for n in fx) + "   max|diff|  argmax   n>30  mean±sd (found≤999)")
    print(f"{'paper Fig 4e (blue)':34s}" + "".join(f"{v:7.3f}" for v in paper))
    for lab, f in runs.items():
        if not os.path.exists(R + f):
            continue
        r = np.array(pickle.load(open(R + f, "rb")))
        v = np.array([(r <= n).mean() for n in fx])
        d = np.abs(v - paper)
        print(f"{lab:34s}" + "".join(f"{x:7.3f}" for x in v) + f"   {d.max():.3f}     fix {fx[d.argmax()]:<3d}"
              f"  {(r > 30).sum():4d}  {r[r < 999].mean():.2f}±{r[r < 999].std(ddof=1):.2f}")
        if "forced centre, (a)" in lab:
            c = {i + 1 for i, k in enumerate(r) if k == 1}
            print(f"   centre finds {len(c)}; identical to E: {c == E}")
