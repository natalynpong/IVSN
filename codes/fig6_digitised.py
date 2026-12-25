"""Published Figure 6 (scanpath similarity score) values, read from the paper PDF vectors by digitise_fig6.py.

* ``published[exp][name]``: the Figure 6 bars, within-subject, between-subject, IVSN-human, chance-human
  and ten model variants, for Experiment 1 (first 6 fixations), 2 (30) and 3 (80). Each value is
  (mean, SEM over 15 subjects), from the PDF's vectors, good to about 0.002.
* ``s8d_exp1``, ``s8e_exp2`` (lengths ``s8e_len``), ``s8f_exp3`` (``s8f_len``): the Supplementary Figure 8D-F
  curves, score against sequence length. These are a raster reading (supplementary PDF, page 26), good to
  about 0.005, and 0.01 where the within- and between-subject curves overlap. S8E/F chance curves are not
  read. A Figure 6 bar equals the mean of its S8 curve over length.
"""
# name: (mean, SEM over 15 subjects)
published = {
    1: {"Human-Within": (0.499, 0.033), "Human-Between": (0.444, 0.037), "IVSN": (0.4, 0.048), "Chance": (0.024, 0.005), "IVSN24-23": (0.399, 0.049), "IVSN17-16": (0.402, 0.05), "IVSN10-9": (0.391, 0.045), "IVSN5-4": (0.412, 0.048), "IVSNrecog": (0.39, 0.052), "IVSNsize": (0.378, 0.051), "IVSNfIOR": (0.405, 0.05), "IVSNAlexNet": (0.4, 0.048), "IVSNResNet": (0.39, 0.053), "IVSNFastRCNN": (0.387, 0.055)},
    2: {"Human-Within": (0.403, 0.004), "Human-Between": (0.381, 0.006), "IVSN": (0.28, 0.003), "Chance": (0.006, 0.001), "IVSN24-23": (0.292, 0.002), "IVSN17-16": (0.306, 0.002), "IVSN10-9": (0.292, 0.004), "IVSN5-4": (0.27, 0.004), "IVSNrecog": (0.226, 0.005), "IVSNsize": (0.268, 0.002), "IVSNfIOR": (0.185, 0.013), "IVSNAlexNet": (0.199, 0.006), "IVSNResNet": (0.253, 0.007), "IVSNFastRCNN": (0.201, 0.011)},
    3: {"Human-Within": (0.38, 0.004), "Human-Between": (0.337, 0.003), "IVSN": (0.268, 0.003), "Chance": (0.017, 0.001), "IVSN24-23": (0.265, 0.003), "IVSN17-16": (0.287, 0.003), "IVSN10-9": (0.268, 0.003), "IVSN5-4": (0.263, 0.003), "IVSNrecog": (0.25, 0.003), "IVSNsize": (0.275, 0.002), "IVSNfIOR": (0.281, 0.002), "IVSNAlexNet": (0.285, 0.002), "IVSNResNet": (0.283, 0.003), "IVSNFastRCNN": (0.275, 0.002)},
}

# Supplementary Figure 8D (Experiment 1): score against fixation sequence length 1-6, read from the
# raster image in the supplementary PDF (page 26), good to about 0.005. At lengths 4-6 the legend
# covers the between-subject and chance curves; those points are read below the legend.
# Figure 6a's bars equal these curves' means over length (0.497 / 0.443 / 0.399 / 0.024).
s8d_exp1 = {"Human-Within": [0.354, 0.463, 0.498, 0.537, 0.560, 0.571],
            "Human-Between": [0.280, 0.401, 0.445, 0.487, 0.517, 0.527],
            "IVSN": [0.198, 0.332, 0.409, 0.448, 0.499, 0.508],
            "Chance": [0.039, 0.037, 0.027, 0.019, 0.011, 0.008]}

# Supplementary Figure 8E (Experiment 2, lengths 5-30) and 8F (Experiment 3, lengths 10-80), read the same
# way. Where the within- and between-subject curves overlap (8E, lengths 10-20) the merged red run is
# split by line width (thick within on top), so those points are good to about 0.01.
s8e_len = [5, 10, 15, 20, 25, 30]
s8e_exp2 = {"Human-Within": [0.433, 0.398, 0.388, 0.384, 0.393, 0.408],
            "Human-Between": [0.407, 0.384, 0.376, 0.366, 0.356, 0.360],
            "IVSN": [0.288, 0.281, 0.279, 0.288, 0.286, 0.273]}
s8f_len = [10, 20, 30, 40, 50, 60, 70, 80]
s8f_exp3 = {"Human-Within": [0.362, 0.360, 0.357, 0.354, 0.361, 0.374, 0.377, 0.473],
            "Human-Between": [0.311, 0.327, 0.325, 0.323, 0.339, 0.345, 0.342, 0.340],
            "IVSN": [0.245, 0.265, 0.276, 0.282, 0.276, 0.283, 0.287, 0.299]}
