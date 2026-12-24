"""Curves read off the published Supplementary Figure 12C-D: human performance without the oracle.

The thin red "Humans without oracle" curves, read from the figure's raster image (supplementary PDF,
page 32) by `digitise_figS12.py`. Pixel reading: the thick oracle curve read the same way reproduces its
vector values within 0.007, so these are good to about that. NaN where the thin curve cannot be read:
Experiment 2 fixations 25-30 and Experiment 3 fixations 2-3, where it merges into the thick curve, and
Experiment 3 fixation 80. Experiment 3 fixations 65, 67 and 70-72 are interpolated (chance error bars
cover the curve there; neighbours agree within 0.005).
The thick "Humans" and the chance curves in S12C-D are the Figure 4e and 5e curves
(fig4e_digitised.py, fig5e_digitised.py), copied by the authors.
"""
import numpy as np

nan = np.nan
fx2 = np.arange(1, 31)
exp2_no_oracle = np.array([0.137, 0.282, 0.395, 0.474, 0.532, 0.570, 0.604, 0.630, 0.651, 0.666,
                         0.684, 0.696, 0.709, 0.718, 0.731, 0.737, 0.744, 0.754, 0.761, 0.768,
                         0.776, 0.784, 0.787, 0.793, nan, nan, nan, nan, nan, nan])
fx3 = np.arange(1, 81)
exp3_no_oracle = np.array([0.014, nan, nan, 0.096, 0.126, 0.155, 0.176, 0.198, 0.210, 0.225,
                         0.240, 0.261, 0.281, 0.297, 0.322, 0.331, 0.343, 0.357, 0.364, 0.377,
                         0.392, 0.399, 0.408, 0.416, 0.424, 0.434, 0.442, 0.447, 0.451, 0.463,
                         0.468, 0.476, 0.484, 0.492, 0.501, 0.513, 0.519, 0.525, 0.535, 0.539,
                         0.542, 0.549, 0.554, 0.554, 0.557, 0.564, 0.573, 0.579, 0.579, 0.586,
                         0.593, 0.594, 0.599, 0.601, 0.605, 0.610, 0.613, 0.619, 0.621, 0.625,
                         0.628, 0.628, 0.631, 0.633, 0.634, 0.635, 0.636, 0.638, 0.638, 0.638,
                         0.638, 0.637, 0.637, 0.639, 0.639, 0.639, 0.639, 0.640, 0.640, nan])
