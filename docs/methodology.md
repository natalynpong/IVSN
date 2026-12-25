# Methodology

## Configurations chosen by source, not by fit

Each setting in the configuration table ([model_configuration.md](model_configuration.md)) is taken from the paper's Methods or the authors' original scripts, not from whichever version fits the published curves best. The fits cannot separate the candidates, as the Experiment 2 results (Figure 4e, max |diff| from the published IVSN curve) show.

- **The comparison between a forced first fixation at the centre and none changed sign three times:**
  - with torchvision weights, read at 7 fixations, the forced centre fit better (0.036 against 0.061);
  - with the authors' Caffe weights, at 7 fixations, no centre fit better (0.028 against 0.035);
  - with Caffe weights, read at all 30 fixations, the forced centre fit better again (0.047 against 0.050).

  The Caffe margins, 0.007 and 0.003, are the ones that flip. Both are smaller than the 0.013 by which the 7-point reading understated the headline's own error (0.031 against 0.044). They are also smaller than the 0.029 by which one faithful preprocessing step, the tile JPEG round-trip, moves the curve.
- **The best-fitting run overall is torchvision with a forced centre, at 0.043.** That is 0.001 better than the faithful headline (0.044), although it uses neither the paper's weights nor its centre behaviour: the Methods describe no centre fixation, and `visAttentionMap_naturaldesign.m` takes the first attention maximum as fixation 1.

**Conclusion: these fits cannot adjudicate between configurations, so the Methods and the original code do.** Every setting is chosen by its source, with file and line. A curve that fits worse is reported as it is, as for Figure 5e (0.102, against 0.073 from a superseded run with a resize bug).

## Per-image instability

Three measurements show that IVSN's per-image results move with small changes to the input or the weights:

- **Experiment 1:** 207 of the 300 arrays give the target a different rank under the two weight sets (torchvision and Caffe), while the two curves stay within 0.023 and 0.013 of the published one.
- **Experiment 2:** the tile JPEG round-trip changes the fixation count on 122 of the 240 natural-design images, while the curve moves by at most 0.029.
- **Experiment 3:** the same JPEG round-trip changes the count on 63 of the 67 Waldo images, while the curve moves by at most 0.060.
- **The overwrite** changes the target's rank on 24 of 300 arrays, and the fixation count on 104 of 240 natural-design and 57 of 67 Waldo images.

**The aggregate curves reproduce; per-image behaviour does not.** A replication can match the published cumulative curves without matching the paper's fixation count on any one image.
Figure 5a's example (`cropped_2_5`) shows this: without the overwrite the count is 9 without the JPEG round-trip and 8 with it, against the paper's 9; with the overwrite it is 9. Single-image counts, including the paper's two examples (4b and 5a), should therefore not be used to choose between configurations.
