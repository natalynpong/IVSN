# Figure 6 — scanpath similarity

Method and full results for Figure 6 (README, "Figure 6"). Code: `codes/scanpath_similarity.py`; notebook: `codes/fig6_similarity.ipynb`.

## Method
- Scoring and averaging:
  - Needleman–Wunsch with match 1, mismatch 0, gap 0, divided by the longer sequence. This reproduces the Supplementary Figure 6 examples.
  - The first fixation is kept, because that matches Supplementary Figure 8D.
  - The score is a curve over sequence length; a bar is its mean over length. This is the Figure 6 averaging: the published Figure 6a bars equal the means of the S8D curves.
- Letters:
  - Experiment 1: the six object locations.
  - Experiments 2 and 3: per-image mean-shift clusters of all human fixations.
- Human scanpaths:
  - Experiment 1: the files as they are. Its `_oracle` and plain files are identical, so the authors never cut those sequences.
  - Experiments 2 and 3: the `_oracle` files, cut at the find, like IVSN's scanpaths and like the files behind Figures 4e and 5e.

## Results
- **Experiment 1 reproduces.** Bars 0.495 / 0.432 / 0.395 against 0.499 / 0.444 / 0.400. Every S8D point is within 0.024. IVSN is the headline run (original code); without the overwrite its bar is 0.396.
- **Experiments 2 and 3 do not, with mean-shift letters.** No source gives the bandwidth. The human bars meet the published values at 124-147 px, IVSN at 185-201 px (178-201 px without the overwrite), so no single bandwidth fits. The overwrite does not close the gap.
- **For scale:** ref 53's threshold rule, 2 SD of the human saccade amplitudes, gives 360-379 px (Experiment 2) and 323-330 px (Experiment 3), well above both ranges. A ScanMatch threshold and a mean-shift bandwidth are different quantities, so this is a comparison of scale, not a test.
- **Experiment 2's within/between order is reversed** between 100 and 250 px.
- **ScanMatch quantisation (ref 53).** This uses a 12 × 8 grid, substitution = threshold − distance between bins, and gap 0, each checked against the toolbox code.
  - **Experiment 3 with the toolbox default threshold, 3.5, matches all three bars with no free parameter:** 0.370 / 0.335 / 0.269 against 0.380 / 0.337 / 0.268, and every S8F point within 0.024. With ref 53's own threshold rule (3.01 bins) all three are 0.026-0.038 low.
  - **Experiment 2 does not match.** At 3.5 the bars are 0.394 / 0.397 / 0.306 against 0.403 / 0.381 / 0.280. IVSN runs up to 0.079 above S8E at long lengths, and the within/between order is still reversed.
  - **Experiment 1 is unchanged.** Its slots are at least 4.24 bins apart, so ScanMatch gives only exact matches credit there.
  - **Chance under ScanMatch is 0.24-0.26, against the published 0.006 and 0.017, and it rises with length.** That would put IVSN barely above chance, against the paper's p < 10^-15. So the published chance bars at least were not computed this way.
- **Chance is not reproduced.** The published curve falls with length. Every model tested here (random slot order, uniform locations, shuffled images) rises.

Earlier Figure 6 numbers in this repository are void. They averaged in the wrong order, dropped the first fixation and, for Experiment 1, cut the sequences at the find. See `fig6_similarity.ipynb`; the figure is `results/fig6_scanpath_similarity.png`.
