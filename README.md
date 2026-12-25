# Replication of Finding any Waldo with Zero-Shot Invariant and Efficient Visual Search

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14.0-orange.svg)](https://pytorch.org/)

Author: Pong Qi Natalyn (Nanyang Technological University). Supervised by Asst/P Zhang Mengmi, with day-to-day supervision from Yipeng.

This is a fork of [ZhangLab-DeepNeuroCogLab/IVSN](https://github.com/ZhangLab-DeepNeuroCogLab/IVSN), used as the foundation for final year project CCDS26-0120, which extends IVSN from a single observer to two coordinating agents. The original README, abstract and framework figures remain in the parent repository. Original MATLAB code: [kreimanlab/VisualSearchZeroShot](https://github.com/kreimanlab/VisualSearchZeroShot).

Paper: [Nature Communications 9:3730](https://doi.org/10.1038/s41467-018-06217-x).

Work on branch `ivsn-replication`.

## Scope

Selected panels of Figures 3, 4 and 5 are reproduced from the distributed data and the group's PyTorch implementation. All three experiments use one IVSN pipeline (`codes/ivsn_pipeline.py`), configured per experiment from the paper's Methods and the authors' original scripts (see Model configuration). With that configuration, humans and IVSN are counted the same way in Experiment 2: fixation n is the nth fixation after the central start for both. An earlier Experiment 2 run in the PyTorch port's configuration is kept as a comparison (see Known discrepancies).

| Figure | Experiment | Status |
|---|---|---|
| 3a, 3b, 3c, 3e | 1 — object arrays | Replicated; IVSN within 0.007 of the published curve, with or without the overwrite (see below) |
| 3d, 4d, 5d | 1, 2, 3 — first-fixation latency | Replicated |
| 4a, 4b, 4c | 2 — natural images | Replicated on the paper's example (image 44); IVSN finds the target in 3 fixations, as published |
| 4e | 2 — natural images | Replicated; humans within 0.009, IVSN within 0.026 with the original code's overwrite (0.044 without) |
| 5a, 5b, 5c | 3 — Waldo | Paper's example image (`cropped_2_5`); IVSN finds Waldo in 9 fixations with the overwrite, as published (8 without) |
| 5e | 3 — Waldo | Humans replicated; IVSN within 0.026 with the overwrite (0.102 without) |

### Two sets of IVSN results: the original code, and the method as described

The authors' Lua scripts contain a side effect that the Methods do not describe:
- They build the search and target networks from the same layer objects (`cmodel:get(i)`; `IVSNtopdown_30_31_array.lua:36-43`, `…naturaldesign.lua:37-47`, `…waldo.lua:37-47`), and loadcaffe's ReLUs run in place.
- Each script forwards the search image first and the target second (`…array.lua:91, 94`; `…naturaldesign.lua:105, 106`; `…waldo.lua:104, 105`).
- The target pass resizes the shared conv5_3 output buffer to 512×2×2 without reallocating it. So when the 1×1 convolution runs, the first 2,048 values of the search image's features (channels 0-10) are the target's features.

**This is verified against the authors' own outputs.** They distribute 62 raw network maps:
- the 30 tiles of natural-design image 4 (`choppednaturaldesign/*_layertopdown.mat`);
- the 30 tiles of Waldo `cropped_2_1` (`choppedwaldo/`);
- arrays 1 and 2 of Experiment 1 (`results/result_30_31_{1,2}.mat`).

With the overwrite emulated, `ivsn_pipeline.py` reproduces all 62 to about 1e-6 of the peak. Without it, they differ by 6.5-26%. From the authors' sample inputs, the stitched maps and fixation sequences of both examples then match `visAttentionMap_*.m` exactly. The same check confirmed that every other step is exact: the Torch7 resize, the anisotropic scaling of partial edge tiles, the bicubic map resize, the 1028-row stitched map, and the single global normalisation.

**The mechanism is tested on its own, not only through the emulation** (`codes/test_shared_buffer.py`). The emulation copies the target's values in explicitly, so the test instead builds layers that follow Torch7's buffer rules, each checked in the Torch7 source:

| Torch7 rule | Source |
|---|---|
| loadcaffe builds every ReLU in place | `loadcaffe.cpp:250`, `nn.ReLU(true)` |
| An in-place ReLU points its output at the input's storage | `Threshold.c:15-21`, `THTensor_(set)(output, input)` |
| A convolution resizes and reuses its own output buffer on every call | `SpatialConvolutionMM.c:154, 168` |
| Resizing reallocates the storage only when it must grow | `THTensor.c:849-850` |
| `Sequential` returns the last module's output | `Sequential.lua:41-47` |
| The Lua's `:squeeze()` makes a new view of the same storage | `THTensor.c:545` |

| Test | Shared layer objects | Separate buffers, shared weights |
|---|---|---|
| Stock PyTorch, shared in-place `nn.ReLU` modules | no corruption: PyTorch modules keep no output buffers, so a PyTorch port cannot show the effect | — |
| A small network under Torch7's rules | the first n stored search values become exactly the target's ReLU output; the rest are unchanged | no change |
| The full Caffe VGG16 under Torch7's rules, in the Lua's order, against the authors' 62 maps | about 1e-6 (Exp 2: 9.0e-7, Exp 3: 1.5e-6, Exp 1: 1.2e-6) | 26%, 20%, 6.7% off |

**The lab's own later code builds the networks separately.** `kreimanlab/HumanIntentionInferenceZeroShot`, the next Lua project, was first committed on 2018-07-31, after IVSN's April 2018 code. In all three of its scripts (`torchMM/MMInferArray.lua:56`, `MMInferNaturalDesign.lua:56`, `MMFixationDistArray.lua:42`) it uses `model_target=model_stimuli:clone('weight','bias')`, which shares the weights but not the buffers. This was present from its first commit.

That is consistent with the pattern being recognised and avoided, though the commit gives no reason. `VisualSearchZeroShot` itself was never changed: its 2018-06-22 commit added the natural-design script with the same shared construction, and later commits touch only data and the README.

The other descendants do not bear on this:
- `kreimanlab/RefixationModel` (2020) uses a single PyTorch VGG16 and cosine similarity.
- `kreimanlab/VisualSearchAsymmetry` (eccNET, 2021) is TensorFlow.
- The upstream PyTorch port of IVSN (`IVSN_natural.ipynb`) also passes one `model_vgg`'s layers to both branches, which is harmless in PyTorch.

`ivsn_pipeline.CONFIG` has `overwrite=True` for all three experiments; `overwrite=False` turns it off. Both sets of results are kept:
- **With the overwrite** (`*_origcode_overwrite.pkl`, `*_origcode_jpeg_overwrite.pkl`) is the faithful reproduction of the published figures.
- **Without it** (`*_origcode.pkl`, `*_origcode_jpeg.pkl`) is what the method described in the Methods actually does.

| | Without overwrite (method as described) | With overwrite (original code) | Published |
|---|---|---|---|
| 3e max \|diff\| (fixation) | 0.007 (2) | 0.007 (3) | |
| 3e mean fixations | 2.78 ± 1.71 | 2.80 ± 1.71 | |
| 4e max \|diff\| (fixation) | 0.044 (7) | **0.026** (6) | |
| 4e mean fixations | 8.05 ± 7.52 | **8.31 ± 7.59** | 8.3 ± 7.5 |
| 4b, fixations on image 44 | 3 | 3 | 3 |
| 5e max \|diff\| (fixation) | 0.102 (29) | **0.026** (32) | |
| 5e mean fixations (found within 80) | 31.10 ± 21.92 | **29.06 ± 21.67** | 29.0 ± 21.6 |
| 5e found within 80 | 0.776 | 0.761 | 0.762 |
| 5a, fixations on `cropped_2_5` | 8 | **9** | 9 |

- **Experiment 1 barely moves.** The overwrite changes the target's rank on 24 of 300 arrays, and the curve moves by at most 0.01.
- **Experiments 2 and 3 improve substantially.** The fixation count changes on 104 of 240 natural-design images and 57 of 67 Waldo images. Both curves come within 0.026 of the published ones, and the mean fixations match the published values to within 0.1.
- **Figure 5a's example now takes 9 fixations, as published.**

Most of the Experiment 3 gap reported earlier (0.102) was therefore this side effect, not the configuration. **The figures, notebooks and tables below use the run with the overwrite as the headline**, with the method as described alongside it.

### Figure 3e — cumulative search performance

| Fixation | Humans (here) | Published | IVSN, original code (here) | IVSN, method as described | Published | Chance |
|---|---|---|---|---|---|---|
| 1 | 0.262 | 0.26 | 0.317 | 0.323 | 0.32 | 0.167 |
| 2 | 0.520 | 0.52 | 0.517 | 0.527 | 0.52 | 0.333 |
| 3 | 0.689 | 0.69 | 0.677 | 0.670 | 0.67 | 0.500 |
| 4 | 0.806 | 0.80 | 0.797 | 0.807 | 0.80 | 0.667 |
| 5 | 0.887 | 0.89 | 0.890 | 0.890 | 0.89 | 0.833 |
| 6 | 0.933 | 0.93 | 1.000 | 1.000 | 1.00 | 1.000 |

Mean fixations to target: humans 2.61 ± 0.20 (published 2.60 ± 0.22). IVSN with the original code: 2.80 ± 1.71, the published value exactly. IVSN as the method describes it: 2.78 ± 1.71. Maximum difference: humans 0.006, IVSN 0.007 with either.

### Figure 4e — cumulative search performance

| Fixation | 1 | 2 | 3 | 5 | 10 | 20 | 30 |
|---|---|---|---|---|---|---|---|
| Humans (here) | 0.184 | 0.356 | 0.465 | 0.585 | 0.712 | 0.788 | 0.814 |
| Published | 0.183 | 0.358 | 0.472 | 0.593 | 0.716 | 0.792 | 0.816 |
| IVSN, original code (here) | 0.125 | 0.221 | 0.300 | 0.433 | 0.733 | 0.925 | 0.979 |
| IVSN, method as described | 0.108 | 0.229 | 0.321 | 0.458 | 0.758 | 0.925 | 0.983 |
| Published | 0.125 | 0.207 | 0.297 | 0.446 | 0.725 | 0.921 | 0.972 |
| Chance (published) | 0.070 | 0.135 | 0.194 | 0.304 | 0.526 | 0.788 | 0.918 |

Maximum difference from the published curves, over all 30 fixations: **humans 0.009, IVSN 0.026** (original code; largest at fixation 6, 0.533 against 0.507). The method as described gives 0.044 (fixation 7: 0.617 against 0.573). Mean fixations to target, IVSN: 8.31 ± 7.59 with the original code and 8.05 ± 7.52 as described (published 8.3 ± 7.5). On the paper's example (image 44, Figure 4b) both find the target in 3 fixations, as published. Humans are the 15 `_oracle` files over all 480 trials, using the authors' plotting line. IVSN is the headline run in `exp2_naturaldesign_ivsn.ipynb`. Chance is the dashed curve the paper plots in Figure 4e. It is not simulated. The figure is `results/NaturalDesign/fig4e_cumulative.png`.

The published curves are read from the vector graphics of the paper PDF at every fixation 1-30 (`digitise_fig4e.py`, values in `fig4e_digitised.py`), as for Figure 5e. An earlier reading at seven fixations (1, 2, 3, 5, 10, 20, 30; humans to two decimals) gave humans 0.012 and IVSN 0.031. **The 7-point reading understated the IVSN error, because the largest gaps fall between those points.** It overstated the human error through rounding.
Under the finer measurement the ranking of the runs without the overwrite is unchanged: method as described 0.044, no JPEG round-trip 0.046, earlier headline 0.050. Two older comparison runs do reorder (forced-centre runs now fit slightly better than their no-centre versions; torchvision with a forced centre, 0.043, is 0.001 closer than the method as described), which shows how little these fits separate configurations; see `exp2_naturaldesign_ivsn.ipynb`.

### Figure 5e — cumulative search performance

| Fixation | 1 | 2 | 5 | 10 | 20 | 40 | 60 | 80 |
|---|---|---|---|---|---|---|---|---|
| Humans (here) | 0.022 | 0.063 | 0.161 | 0.269 | 0.434 | 0.625 | 0.707 | 0.724 |
| Published | 0.021 | 0.063 | 0.159 | 0.264 | 0.436 | 0.626 | 0.712 | 0.732 |
| IVSN, original code (here) | 0.015 | 0.045 | 0.119 | 0.164 | 0.299 | 0.582 | 0.657 | 0.761 |
| IVSN, method as described | 0.015 | 0.060 | 0.104 | 0.164 | 0.299 | 0.567 | 0.672 | 0.776 |
| Published | 0.016 | 0.042 | 0.124 | 0.170 | 0.307 | 0.580 | 0.659 | 0.762 |
| Chance (published, digitised) | 0.021 | 0.021 | 0.050 | 0.091 | 0.241 | 0.411 | 0.580 | 0.680 |

Maximum difference from the published curves: humans 0.011; IVSN 0.026 with the original code (fixation 32; only fixations 31-32 differ by more than 0.02) and 0.102 as the method describes it (fixation 29). Mean fixations over images found within 80: 29.06 ± 21.67 with the original code, 31.10 ± 21.92 as described (published 29.0 ± 21.6). On the paper's example (`cropped_2_5`, Figure 5a) IVSN finds Waldo in 9 fixations with the original code, as published, and 8 as described (see Per-image instability). Humans are the 15 `_oracle` files over all 134 trials, with the centre column dropped, as for Figure 4e. IVSN uses a 100 px inhibition window (Methods). The published curves were read from the vector graphics of the paper PDF (`fig5e_digitised.py`).

### Supplementary Figure 12C-D — humans with and without the oracle

| Panel | Humans (oracle) | Humans without oracle |
|---|---|---|
| S12C, Experiment 2 | 0.009 | 0.011 (24 of 30 fixations readable) |
| S12D, Experiment 3 | 0.011 | 0.011 (77 of 80 readable) |

Max |diff| from the published curves. The curve without the oracle is the plain (non-`_oracle`) files over all trials, centre column dropped. The next-best candidate is 0.041 for Experiment 2 and 0.043 for Experiment 3; click-based definitions are 0.062 or worse. The thick curves are those of Figures 4e and 5e. S12 is a raster image in the supplementary PDF, so the thin curves are a pixel reading. Reading the thick curve the same way recovers its vector values within 0.007. See `figS12_oracle.ipynb`; the figures are `results/NaturalDesign/figS12c_oracle.png` and `results/Waldo/figS12d_oracle.png`.

### Figure 6 — scanpath similarity (within, between, IVSN; chance and model variants not done)

**Method:**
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

**Results:**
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

### Superseded model numbers

Earlier versions of these results imitated the original code incompletely. **They are superseded, not alternatives**, and are kept here for the record. The last two columns are both results: the original code, which reproduces the published figures, and the method as the Methods describe it (see above).

| | Earlier headline | `2d7bb2e` pipeline | Original code, no JPEG round-trip | Method as described (result) | **Original code (headline)** |
|---|---|---|---|---|
| 3e, max \|diff\| | 0.013 (Caffe; torchvision 0.023) | 0.040 | 0.007 (no tiles, so no JPEG step) | 0.007 | **0.007** |
| 4e, max \|diff\| (all 30 fixations) | 0.050 (7-point: 0.028) | 0.049 (0.048) | 0.046 (0.035) | 0.044 (0.031) | **0.026** |
| 5e, max \|diff\| | 0.073 | 0.073 | 0.087 | 0.102 | **0.026** |
| 4b, fixations on image 44 (published 3) | 3 | 3 | 3 | 3 | **3** |
| 5a, fixations on `cropped_2_5` (published 9) | 11 | 11 | 9 | 8 | **9** |

- The earlier Experiment 1 and 2 headlines left out three details the original scripts contain: padding 1 on the 1×1 convolution, Torch7's `image.scale` for inputs with MATLAB's bicubic map resize, and (Experiment 2) resizing to 1028 rows before tiling.
- The `2d7bb2e` pipeline and the earlier Experiment 3 headline added them, but **imitated Torch7's resize incorrectly: they interpolated when shrinking and rounded to 8 bits.** Torch7's default `bilinear` mode area-averages when shrinking and works in floating point (`image.c`, `Main_scaleLinear_rowcol`). **The 0.073 reported earlier for Figure 5e came from that bug.**
- The no-JPEG column omits a step of the original code: `Preprocess*.m:15` writes each tile as a JPEG (MATLAB's default quality 75) that the Lua then reads. PIL at quality 75 reproduces the authors' distributed tiles (`choppednaturaldesign/`, `choppedwaldo/`) to a mean pixel difference of 0.00 (grey) / 0.02 (colour), against 1.5-5.2 without the round-trip. Experiment 1 writes no tiles, so it is unchanged.
- Without the overwrite, the method as described fits 5e less closely than the superseded runs. The curve fits are reported as they are, not used to choose: the configuration is set by the original scripts, and the overwrite was adopted because it reproduces the authors' raw maps, not because it improves the curves.

### Per-image instability

Three measurements show that IVSN's per-image results move with small changes to the input or the weights:

- **Experiment 1:** 207 of the 300 arrays give the target a different rank under the two weight sets (torchvision and Caffe), while the two curves stay within 0.023 and 0.013 of the published one.
- **Experiment 2:** the tile JPEG round-trip changes the fixation count on 122 of the 240 natural-design images, while the curve moves by at most 0.029.
- **Experiment 3:** the same JPEG round-trip changes the count on 63 of the 67 Waldo images, while the curve moves by at most 0.060.
- **The overwrite** changes the target's rank on 24 of 300 arrays, and the fixation count on 104 of 240 natural-design and 57 of 67 Waldo images.

**The aggregate curves reproduce; per-image behaviour does not.** A replication can match the published cumulative curves without matching the paper's fixation count on any one image.
Figure 5a's example (`cropped_2_5`) shows this: without the overwrite the count is 9 without the JPEG round-trip and 8 with it, against the paper's 9; with the overwrite it is 9. Single-image counts, including the paper's two examples (4b and 5a), should therefore not be used to choose between configurations.

### Figures 3d, 4d, 5d — first-fixation reaction time

| Panel | Experiment | Here | Published |
|---|---|---|---|
| 3d | object arrays | median 248 ms | median 248 ms |
| 4d | natural design | 258.1 ± 135.2 ms | 285 ± 135 ms |
| 5d | Waldo | 264.3 ± 112.4 ms | 264 ± 112 ms |

Histogram peak heights are 0.218, 0.283 and 0.281 against roughly 0.21, 0.28 and 0.27 in the published panels, so the distributions match in shape and not only in summary statistics.

## Repository layout

```
codes/
  ivsn_pipeline.py                 The IVSN pipeline for all three experiments, with
                                   per-experiment CONFIG from the original scripts.
  run_pipeline.py                  Writes or verifies its results: *_origcode_jpeg_overwrite.pkl
                                   (Exp 1: IVSN_rank_origcode_overwrite.pkl), the original code;
                                   with `nooverwrite`, *_origcode_jpeg.pkl, the method as described.
  test_shared_buffer.py            Tests the Lua's shared-buffer overwrite under Torch7's rules.
  exp1_arrays.ipynb                Figures 3a, 3b, 3c, 3e. Loads saved results.
  first_fixation_rt.ipynb          Figures 3d, 4d, 5d. All three experiments.
  exp2_naturaldesign_ivsn.ipynb    Figures 4a, 4b, 4c and the IVSN Figure 4e curve.
                                   Loads saved results.
  exp2_naturaldesign.ipynb         Experiment 2 human data and the Figure 4e human
                                   curve; the lab-notebook IVSN run as a comparison.
  exp2_paper_config.py             Superseded Experiment 2 pipeline (comparison runs).
  run_caffe.py                     Superseded Experiment 1 and 2 runs, either weight set.
  caffe_vgg.py                     Loads the authors' Caffe VGG16 weights.
  compare_4e.py                    Experiment 2 runs against the published Figure 4e.
  fig4e_digitised.py               Curves read off the published Figure 4e (30 points).
  digitise_fig4e.py                Reads Figure 4e from the paper PDF (needs PyMuPDF).
  exp3_waldo.ipynb                 Figures 5a, 5b, 5c, 5e. Loads saved results.
  exp3_waldo.py                    Waldo data helpers; superseded Experiment 3 runs.
  fig5e_digitised.py               Curves read off the published Figure 5e.
  digitise_fig5e.py                Reads Figure 5e from the paper PDF (needs PyMuPDF).
  scanpath_plot.py                 Scanpath drawing for the Figure 5 panels.
  figS12_oracle.ipynb              Supplementary Figure 12C-D (humans with/without oracle).
  figS12_digitised.py              Thin curves read off the published S12C-D (raster).
  digitise_figS12.py               Reads S12C-D from the supplementary PDF (needs PyMuPDF).
  fig6_similarity.ipynb            Figure 6: within, between, IVSN and chance bars.
  scanpath_similarity.py           Scanpath similarity score (Supplementary Figure 6 reading).
  fig6_digitised.py                Published Figure 6 bars (scanpath similarity).
  digitise_fig6.py                 Reads Figure 6 from the paper PDF (needs PyMuPDF).
  digitise_fig4e_chance.py         Superseded: chance curve from the publisher's PNG.
  IVSN_natural.ipynb               Upstream Experiment 2 notebook.
  IVSN_COCO.ipynb                  Upstream COCO notebook.
  utils.py                         Upstream shared helpers.
  naturaldesign/naturaldesign.py   Experiment 2 dataset loader.
  dataset/                         Stimuli and psychophysics. Not versioned.
results/
  Array/ NaturalDesign/ Waldo/     Figures. PNGs, IVSN_res_myrun.pkl and the IVSN
                                   outputs below are versioned. Large .pkl files are not.
```

The IVSN outputs `results/NaturalDesign/IVSN_res_paperconfig*.pkl`, `results/NaturalDesign/IVSN_scanpath_paperconfig*.pkl` and `results/Array/IVSN_rank_caffe.pkl` are committed because the Caffe variants depend on a 553 MB external weights file (`~/fyp/reference/caffevgg16/VGG_ILSVRC_16_layers.caffemodel`, from the [authors' link](https://drive.google.com/open?id=1AEJse0liaT8uJoLmImqhyJN2y2_6mDsJ)) that a fresh clone will not have.

`exp1_arrays.ipynb` imports neither `utils.py` nor the dataset loader. It loads images directly, builds the model inline, and scores by slot ranking.

## Running the replication

### Download dataset

Download the three parts linked from the [original repository](https://github.com/kreimanlab/VisualSearchZeroShot) (about 9 GB; part 1 contains `array`, `naturaldesign`, `waldo` and `novelobj`) and extract into `codes/dataset/`.

### Install

```
pip install torch torchvision numpy scipy matplotlib pillow pandas opencv-python adjustText pytest
```

Tested with Python 3.12.14 and PyTorch 2.14.0 on Apple Silicon. Experiment 1 runs on CPU. Nothing is moved to MPS or CUDA.

### Run

Run `codes/run_pipeline.py` from `codes/` to regenerate or verify the headline IVSN results (needs the Caffe weights). Run `codes/exp1_arrays.ipynb` for Figures 3a, 3b, 3c and 3e. Run `codes/first_fixation_rt.ipynb` for Figures 3d, 4d and 5d. Run `codes/exp2_naturaldesign_ivsn.ipynb` for Figures 4a, 4b, 4c and the IVSN Figure 4e curve. It loads the committed IVSN outputs, or reruns IVSN if they are missing; the attention-map panels need the Caffe weights. Run `codes/exp3_waldo.ipynb` for Figures 5a, 5b, 5c and 5e. Run `codes/exp2_naturaldesign.ipynb` for the human Figure 4e curve; it loads the committed lab-notebook run `IVSN_res_myrun.pkl`, which upstream `codes/IVSN_natural.ipynb` produced. Notebooks change into `codes/` if not already there, so they run from either the repository root or `codes/`.

### Commit hook

`.git/hooks/commit-msg` rejects a commit message with an AI attribution line: a `Co-Authored-By:` trailer naming Claude, or a `Generated with … Claude` footer, optionally preceded by an emoji or other symbols. Matching is anchored to line starts and case-insensitive, and `#` comment lines are ignored. A message that merely mentions the word passes. Git does not version hooks, so after a fresh clone reinstall it:

```sh
cat > .git/hooks/commit-msg <<'HOOK'
#!/bin/sh
PAT='^(co-authored-by:.*claude|[^[:alnum:]]*generated with.*claude)'
if grep -v '^#' "$1" | grep -qiE "$PAT"; then
    echo "commit-msg hook: attribution line found; commit rejected." >&2
    grep -v '^#' "$1" | grep -niE "$PAT" >&2
    exit 1
fi
exit 0
HOOK
chmod +x .git/hooks/commit-msg
```

## Methodology: configurations chosen by source, not by fit

Each setting in the table below is taken from the paper's Methods or the authors' original scripts, not from whichever version fits the published curves best. The fits cannot separate the candidates, as the Experiment 2 results (Figure 4e, max |diff| from the published IVSN curve) show.

- **The comparison between a forced first fixation at the centre and none changed sign three times:**
  - with torchvision weights, read at 7 fixations, the forced centre fit better (0.036 against 0.061);
  - with the authors' Caffe weights, at 7 fixations, no centre fit better (0.028 against 0.035);
  - with Caffe weights, read at all 30 fixations, the forced centre fit better again (0.047 against 0.050).

  The Caffe margins, 0.007 and 0.003, are the ones that flip. Both are smaller than the 0.013 by which the 7-point reading understated the headline's own error (0.031 against 0.044). They are also smaller than the 0.029 by which one faithful preprocessing step, the tile JPEG round-trip, moves the curve.
- **The best-fitting run overall is torchvision with a forced centre, at 0.043.** That is 0.001 better than the faithful headline (0.044), although it uses neither the paper's weights nor its centre behaviour: the Methods describe no centre fixation, and `visAttentionMap_naturaldesign.m` takes the first attention maximum as fixation 1.

**Conclusion: these fits cannot adjudicate between configurations, so the Methods and the original code do.** Every setting is chosen by its source, with file and line. A curve that fits worse is reported as it is, as for Figure 5e (0.102, against 0.073 from a superseded run with a resize bug).

## Model configuration

All three experiments use `codes/ivsn_pipeline.py`, configured per experiment (`CONFIG`) from the authors' original scripts, with the file and line for each setting:

| Detail | Exp 1 | Exp 2 | Exp 3 |
|---|---|---|---|
| Padding 1 on the 1×1 convolution (16×16 map per 224 input) | `IVSNtopdown_30_31_array.lua:50` | `…naturaldesign.lua:55` | `…waldo.lua:55` |
| Torch7 `image.scale` for target and search input | `…array.lua:78, 83` | `…naturaldesign.lua:83, 95` | `…waldo.lua:83, 94` |
| MATLAB bicubic map resize | `visAttentionMap_array.m:8` | `visAttentionMap_naturaldesign.m:61` | `visAttentionMap_waldo.m:61` |
| Resize to 1028×1280, then 224×224 tiles | absent: whole array to 224 | `PreprocessNaturalDesign.m:13, 16` | `PreprocessWaldoImage.m:13, 16` |
| Tiles written to JPEG (quality 75) and read back | absent: no tiles | `PreprocessNaturalDesign.m:15` | `PreprocessWaldoImage.m:15` |
| Input colour | grey | grey | colour |
| Inhibition window | slots | 200 px | 100 px |
| Shared-buffer overwrite (on by default; `overwrite=False` for the method as described) | `…array.lua:36-43, 91, 94` | `…naturaldesign.lua:37-47, 105, 106` | `…waldo.lua:37-47, 104, 105` |

All use the authors' Caffe VGG16 weights with the original Lua preprocessing. Torch7's default `bilinear` scaling area-averages when shrinking and interpolates (corner-aligned) when enlarging, in floating point. Experiment 1's pathways:

| Pathway | Input | Layers | Output |
|---|---|---|---|
| Search | 224×224 | `features[:30]` → relu5_3 | 14×14×512 (16×16 after the padded 1×1 convolution) |
| Target | 28×28 | `features[:31]` → pool5 | 1×1×512 |

The target's 1×1×512 output has exactly the shape of a `Conv2d(512, 1, kernel_size=1)` weight and is assigned directly as the kernel. The convolution computes, at each spatial position, the inner product between the local scene descriptor and the target descriptor.

`ceil_mode = True` must be set on every `MaxPool2d` before any forward pass. MatConvNet rounds pooling output sizes up, PyTorch rounds down. For a 28×28 target the two diverge at pool3: ceiling gives 28→14→7→4→2→1, floor gives 28→14→7→3→1→0 and PyTorch raises `Calculated output size: (512x0x0)`. The condition is irrelevant at 512/32, where divisions are exact, which is why the upstream natural-design notebook runs without it.

Experiment 2 uses the same two pathways. The search image is resized to 1028×1280 and cut into 224×224 tiles, 30 in all. The edge tiles are smaller and are scaled up to 224. Each tile's attention map is upsampled and the maps are stitched back together. This follows the Methods and the original code. Search uses winner-take-all with infinite inhibition of return in a 200 px window. A find is a window that overlaps the target's bounding box. There is no forced first fixation at the centre: the Methods describe none, and the original `visAttentionMap_naturaldesign.m` takes the first attention maximum as fixation 1. The torchvision weights and the earlier pipeline are kept as superseded comparisons.

### Scoring in Experiment 1

The human measure counts object visits, capped at six, so the model is scored to match. Resize the attention map to 756×676, take the peak within each of the six slot boxes, rank the slots, and take the rank of the target slot as the fixation count. No central starting fixation is forced, because an array's centre is empty and the published IVSN curve starts at 0.32, well above the 1/6 chance level. This is a design decision, not something the paper states.

## Changes to upstream code

Five compatibility changes were required before the upstream notebook would run. None alters the method.

| File | Change |
|---|---|
| `IVSN_natural.ipynb` cell 0 | Google Drive mount and Colab path replaced with a local working-directory change |
| `utils.py` line 27 | `from google.colab.patches import cv2_imshow` replaced with a matplotlib equivalent |
| `utils.py` line 118 | `pd.value_counts(...)` → `pd.Series(...).value_counts()`, removed in pandas 3.0 |
| `naturaldesign/naturaldesign.py` | `__len__` counted all directory entries, so a hidden `.ipynb_checkpoints` directory was counted as a stimulus and the loop requested a 241st image from a 240-image set. Restricted to `.jpg`. |
| — | Output directories referenced by the notebook did not exist. Created. |

Run `git diff main -- codes/utils.py codes/naturaldesign/` to see the first four.

## Findings about the distributed dataset

Undocumented upstream, and established here.

**Subject selection.** The paper reports 15 subjects per experiment. The data holds 15, 16 and 17 files. The published set is those with an `_oracle` file: arrays 15 of 15, natural design 15 of 16 excluding `subj01-mm`, Waldo 15 of 17 excluding `subj01-mm` and `subj17-ni`. The rule was derived from the natural-design `valid_paths_zhiwei` folder and applied unchanged to the others.

**Trial ordering differs between files, including within the same `.mat`.** Array `scoremat` rows are in image order. Natural-design and Waldo `FixData` rows are in shuffled presentation order, mapped back through `naturaldesign_seq.mat` and `array_seq.mat`. Pairing them incorrectly gives 19 per cent agreement against 99.7 per cent when correct. Always test the ordering.

**Array slot geometry is not in `readgt.m`.** That script loads `../psy/exp.mat`, which is absent from the download. The six positions were recovered by template matching across all 300 arrays, with match scores at or above 0.978: 156×156 boxes in a 676×756 image, hexagon, clockwise from lower-left, with the slot index equal to `find(arraycate == targetcate)`.

**Infinite inhibition of return is the default, not an option.** `searchProcess` in `utils.py` writes zeros into the window around each fixation and nothing restores them.

**A find is decided by window overlap, not by the fixation pixel.** The window size therefore serves as both suppression radius and hit tolerance.

**The original MATLAB repository cannot produce Figure 3 on its own.** It computes attention maps only, with no winner-take-all, inhibition of return, fixation counting or target test.

## Known discrepancies

**Figures 4e and 5e, IVSN, 0.044 and 0.102 from the published curves.** The pipeline follows the original scripts. The published Figure 5e IVSN curve has error bars and is not a multiple of 1/67, so it is not a single deterministic pass, which bounds how closely one run can match it.

**Figure 4d, mean 27 ms low.** The standard deviation matches to 0.2 ms and the distribution peak matches, so the measured quantity is right. A shift with the spread preserved suggests a constant offset or a different trial set. No filter tested moved it by more than 5 ms.

**The lab-notebook Experiment 2 run is the PyTorch port's configuration, kept as a comparison.** The upstream notebook passes the target through `features[:30]` at 32×32, giving a 2×2×512 modulation kernel rather than the paper's 1×1×512 from pool5. It also resizes the search image whole to 512×512 rather than tiling at 224×224. It forces IVSN's first fixation to the centre and counts it as fixation 1, while the human centre is fixation 0 and is dropped. That asymmetry is a property of the port, not of the paper. This run fits Figure 4e within 0.072. The headline fits within 0.044 (both over all 30 fixations).

**Experiment 2 human trial selection does not reconcile.** Three defensible definitions over the 15 oracle subjects give 8.56 ± 1.16, 8.84 ± 1.16 and 6.10 ± 0.80 fixations. The paper quotes 6.2 ± 0.7, but its plotted curve appears to correspond to a different selection.

## Citation

Please cite the original paper.

```
@article{zhang2018finding,
  title={Finding any Waldo with zero-shot invariant and efficient visual search},
  author={Zhang, Mengmi and Feng, Jiashi and Ma, Keng Teck and Lim, Joo Hwee and Zhao, Qi and Kreiman, Gabriel},
  journal={Nature communications},
  volume={9},
  number={1},
  pages={3730},
  year={2018},
  publisher={Nature Publishing Group UK London}
}
```

## License

Licensed under a [Creative Commons Attribution-NonCommercial 4.0 International](https://creativecommons.org/licenses/by-nc/4.0/) for Non-commercial use only.
Any commercial use should get formal permission first.

Upstream code remains the work of its authors. Changes made in this fork are listed above and carry the same licence.
