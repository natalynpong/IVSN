"""Published Figure 6 (scanpath similarity score) values, read from the paper PDF vectors by digitise_fig6.py.

Figure 6 bars: within-subject, between-subject, IVSN-human, chance-human and ten model variants, for
Experiment 1 (first 6 fixations), 2 (30) and 3 (80). Each value is (mean, SEM over 15 subjects), good to about 0.002.
"""
# name: (mean, SEM over 15 subjects)
published = {
    1: {"Human-Within": (0.499, 0.033), "Human-Between": (0.444, 0.037), "IVSN": (0.4, 0.048), "Chance": (0.024, 0.005), "IVSN24-23": (0.399, 0.049), "IVSN17-16": (0.402, 0.05), "IVSN10-9": (0.391, 0.045), "IVSN5-4": (0.412, 0.048), "IVSNrecog": (0.39, 0.052), "IVSNsize": (0.378, 0.051), "IVSNfIOR": (0.405, 0.05), "IVSNAlexNet": (0.4, 0.048), "IVSNResNet": (0.39, 0.053), "IVSNFastRCNN": (0.387, 0.055)},
    2: {"Human-Within": (0.403, 0.004), "Human-Between": (0.381, 0.006), "IVSN": (0.28, 0.003), "Chance": (0.006, 0.001), "IVSN24-23": (0.292, 0.002), "IVSN17-16": (0.306, 0.002), "IVSN10-9": (0.292, 0.004), "IVSN5-4": (0.27, 0.004), "IVSNrecog": (0.226, 0.005), "IVSNsize": (0.268, 0.002), "IVSNfIOR": (0.185, 0.013), "IVSNAlexNet": (0.199, 0.006), "IVSNResNet": (0.253, 0.007), "IVSNFastRCNN": (0.201, 0.011)},
    3: {"Human-Within": (0.38, 0.004), "Human-Between": (0.337, 0.003), "IVSN": (0.268, 0.003), "Chance": (0.017, 0.001), "IVSN24-23": (0.265, 0.003), "IVSN17-16": (0.287, 0.003), "IVSN10-9": (0.268, 0.003), "IVSN5-4": (0.263, 0.003), "IVSNrecog": (0.25, 0.003), "IVSNsize": (0.275, 0.002), "IVSNfIOR": (0.281, 0.002), "IVSNAlexNet": (0.285, 0.002), "IVSNResNet": (0.283, 0.003), "IVSNFastRCNN": (0.275, 0.002)},
}
