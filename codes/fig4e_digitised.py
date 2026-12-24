"""Curves read off the published Figure 4e (Zhang et al. 2018, Experiment 2, natural design).

No dependencies, so the human-data notebook can import it without torch.

- `ivsn`, `humans` at fixations `fx`: digitised from the paper PDF, page 7, as used since the first
  Figure 4e comparison (`exp2_naturaldesign.ipynb`). `humans_all` is the "ALL" point.
- `chance` at fixations 1..30: the dashed "Chance" curve, one square marker per fixation,
  digitised by `digitise_fig4e_chance.py` from the publisher's full-resolution Figure 4 PNG.
  The paper plots it; it is not simulated here. The same script reads the blue and red curves
  at `fx` as a calibration check: IVSN within 0.002 and humans within 0.012 of the values below.
"""
import numpy as np

fx = np.array([1, 2, 3, 5, 10, 20, 30])
ivsn = np.array([0.127, 0.207, 0.298, 0.447, 0.727, 0.922, 0.973])   # blue, "IVSNoracle"
humans = np.array([0.18, 0.36, 0.47, 0.59, 0.71, 0.80, 0.82])         # red
humans_all = 0.84

fx_chance = np.arange(1, 31)
chance = np.array([0.070, 0.134, 0.193, 0.249, 0.304, 0.355, 0.401, 0.445, 0.488, 0.526,
                   0.562, 0.595, 0.627, 0.656, 0.681, 0.705, 0.728, 0.748, 0.769, 0.789,
                   0.806, 0.822, 0.836, 0.851, 0.864, 0.876, 0.888, 0.899, 0.909, 0.919])
