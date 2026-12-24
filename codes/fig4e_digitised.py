"""Curves read off the published Figure 4e (Zhang et al. 2018, Experiment 2, natural design).

No dependencies, so the human-data notebook can import it without torch.

Read from the vector graphics of the paper PDF (page 7) by `digitise_fig4e.py`, the same method as
`digitise_fig5e.py`: at every fixation 1..30, each curve's value is its polyline vertex, or the midpoint
of that fixation's error bar where the vertex was left out (both agree within 0.0007 where both exist).
IVSN at fixations 26 and 29 has neither; both sit inside flat runs (25-27, 28-30), so the cumulative
curve fixes them. `humans_all`, `ivsn_all`: the "ALL" circles right of the axis break.

Superseded, kept for the record: the 7-point reading used until 2026-12-24 (`fx7`, `ivsn7`, `humans7`,
`humans7_all`; humans to two decimals) and the chance curve read from the publisher's PNG by
`digitise_fig4e_chance.py` (`chance_png`). At the 7 fixations the vector values agree with them within
0.008 (humans), 0.002 (IVSN) and 0.001 (chance). The 7-point reading understated the IVSN error, because
the largest gaps fall between those points.
"""
import numpy as np

fx = np.arange(1, 31)
humans = np.array([0.183, 0.358, 0.472, 0.548, 0.593, 0.631, 0.654, 0.679, 0.699, 0.716,
                   0.728, 0.738, 0.750, 0.758, 0.766, 0.773, 0.779, 0.784, 0.788, 0.792,
                   0.796, 0.799, 0.801, 0.804, 0.806, 0.807, 0.810, 0.813, 0.816, 0.816])                    # red
ivsn = np.array([0.125, 0.207, 0.297, 0.376, 0.446, 0.507, 0.573, 0.639, 0.685, 0.725,
                   0.754, 0.788, 0.804, 0.849, 0.863, 0.884, 0.899, 0.904, 0.917, 0.921,
                   0.931, 0.931, 0.956, 0.964, 0.968, 0.968, 0.968, 0.972, 0.972, 0.972])                      # blue, "IVSNoracle"
chance = np.array([0.070, 0.135, 0.194, 0.249, 0.304, 0.355, 0.401, 0.444, 0.488, 0.526,
                   0.563, 0.595, 0.627, 0.656, 0.682, 0.706, 0.729, 0.749, 0.770, 0.788,
                   0.807, 0.822, 0.836, 0.850, 0.863, 0.876, 0.888, 0.899, 0.909, 0.918])                    # black dashed
humans_all = 0.835
ivsn_all = 0.991
fx_chance = fx

# superseded
fx7 = np.array([1, 2, 3, 5, 10, 20, 30])
ivsn7 = np.array([0.127, 0.207, 0.298, 0.447, 0.727, 0.922, 0.973])
humans7 = np.array([0.18, 0.36, 0.47, 0.59, 0.71, 0.80, 0.82])
humans7_all = 0.84
chance_png = np.array([0.070, 0.134, 0.193, 0.249, 0.304, 0.355, 0.401, 0.445, 0.488, 0.526,
                       0.562, 0.595, 0.627, 0.656, 0.681, 0.705, 0.728, 0.748, 0.769, 0.789,
                       0.806, 0.822, 0.836, 0.851, 0.864, 0.876, 0.888, 0.899, 0.909, 0.919])
