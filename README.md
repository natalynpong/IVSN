# Replication of Finding any Waldo with Zero-Shot Invariant and Efficient Visual Search

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14.0-orange.svg)](https://pytorch.org/)

Author: Pong Qi Natalyn (Nanyang Technological University). Supervised by Asst/P Zhang Mengmi, with day-to-day supervision from Yipeng.

This is a fork of [ZhangLab-DeepNeuroCogLab/IVSN](https://github.com/ZhangLab-DeepNeuroCogLab/IVSN), used as the foundation for final year project CCDS26-0120, which extends IVSN from a single observer to two coordinating agents. The original README, abstract and framework figures remain in the parent repository. Original MATLAB code: [kreimanlab/VisualSearchZeroShot](https://github.com/kreimanlab/VisualSearchZeroShot).

Paper: [Nature Communications 9:3730](https://doi.org/10.1038/s41467-018-06217-x).

Work on branch `ivsn-replication`.

## Scope

Selected panels of Figures 3, 4 and 5 are reproduced from the distributed data and the group's PyTorch implementation. All three experiments use one IVSN pipeline (`codes/ivsn_pipeline.py`), configured per experiment from the paper's Methods and the authors' original scripts (see [docs/model_configuration.md](docs/model_configuration.md)). With that configuration, humans and IVSN are counted the same way in Experiment 2: fixation n is the nth fixation after the central start for both. An earlier Experiment 2 run in the PyTorch port's configuration is kept as a comparison (see [Known discrepancies](#known-discrepancies)).

| Figure | Experiment | Status |
|---|---|---|
| 3a, 3b, 3c, 3e | 1 — object arrays | Replicated; IVSN within 0.007 of the published curve, with or without the overwrite (see below) |
| 3d, 4d, 5d | 1, 2, 3 — first-fixation latency | Replicated |
| 4a, 4b, 4c | 2 — natural images | Replicated on the paper's example (image 44); IVSN finds the target in 3 fixations, as published |
| 4e | 2 — natural images | Replicated; humans within 0.009, IVSN within 0.026 with the original code's overwrite (0.044 without) |
| 5a, 5b, 5c | 3 — Waldo | Paper's example image (`cropped_2_5`); IVSN finds Waldo in 9 fixations with the overwrite, as published (8 without) |
| 5e | 3 — Waldo | Humans replicated; IVSN within 0.026 with the overwrite (0.102 without) |

### Two sets of IVSN results: the original code, and the method as described

The authors' Lua scripts contain a side effect that the Methods do not describe. They build the search and target networks from the same layer objects, and loadcaffe's ReLUs run in place. When the target is forwarded after the search image, it overwrites the first 2,048 values (channels 0-10) of the search image's relu5_3 features before the 1×1 convolution runs.

Emulating this reproduces all 62 raw maps the authors distribute to about 1e-6; without it they are 6.5-26% off. A separate test reproduces the same maps from Torch7's buffer rules alone, with no explicit copy. The lab's next Lua project builds its target network with separate buffers. **The evidence (source lines, tests, the lab's later code) is in [docs/overwrite.md](docs/overwrite.md).**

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

Maximum difference from the published curves: humans 0.011; IVSN 0.026 with the original code (fixation 32; only fixations 31-32 differ by more than 0.02) and 0.102 as the method describes it (fixation 29). Mean fixations over images found within 80: 29.06 ± 21.67 with the original code, 31.10 ± 21.92 as described (published 29.0 ± 21.6). On the paper's example (`cropped_2_5`, Figure 5a) IVSN finds Waldo in 9 fixations with the original code, as published, and 8 as described (see [Per-image instability](#per-image-instability)). Humans are the 15 `_oracle` files over all 134 trials, with the centre column dropped, as for Figure 4e. IVSN uses a 100 px inhibition window (Methods). The published curves were read from the vector graphics of the paper PDF (`fig5e_digitised.py`).

### Supplementary Figure 12C-D — humans with and without the oracle

| Panel | Humans (oracle) | Humans without oracle |
|---|---|---|
| S12C, Experiment 2 | 0.009 | 0.011 (24 of 30 fixations readable) |
| S12D, Experiment 3 | 0.011 | 0.011 (77 of 80 readable) |

Max |diff| from the published curves. The curve without the oracle is the plain (non-`_oracle`) files over all trials, centre column dropped. The next-best candidate is 0.041 for Experiment 2 and 0.043 for Experiment 3; click-based definitions are 0.062 or worse. The thick curves are those of Figures 4e and 5e. S12 is a raster image in the supplementary PDF, so the thin curves are a pixel reading. Reading the thick curve the same way recovers its vector values within 0.007. See `figS12_oracle.ipynb`; the figures are `results/NaturalDesign/figS12c_oracle.png` and `results/Waldo/figS12d_oracle.png`.

### Figure 6 — scanpath similarity (within, between, IVSN; chance and model variants not done)

| | Within | Between | IVSN | Status |
|---|---|---|---|---|
| Exp 1, published | 0.499 | 0.444 | 0.400 | |
| Exp 1, here (six slots) | 0.495 | 0.432 | 0.395 | **reproduces**; every S8D point within 0.024 |
| Exp 2, published | 0.403 | 0.381 | 0.280 | |
| Exp 2, mean-shift letters | meets at 140 px | meets at 124 px | meets at 185 px | no single bandwidth fits; within/between order reversed |
| Exp 3, published | 0.380 | 0.337 | 0.268 | |
| Exp 3, mean-shift letters | meets at 147 px | meets at 139 px | meets at 201 px | no single bandwidth fits |
| Exp 3, ScanMatch 12 × 8, threshold 3.5 | 0.370 | 0.335 | 0.269 | all three within 0.010 with no free parameter; not adopted (see docs) |

Chance is not reproduced. No source gives the mean-shift bandwidth. ScanMatch fits Experiment 3 but not Experiment 2, and it puts chance at 0.24-0.26 against the published 0.006 and 0.017. **Method, bandwidth sweeps, ScanMatch and chance: [docs/fig6_scanpath_similarity.md](docs/fig6_scanpath_similarity.md).**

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

**The aggregate curves reproduce; per-image behaviour does not.** Small changes to the input move single-image counts: the tile JPEG round-trip changes the count on 122 of 240 natural-design and 63 of 67 Waldo images, and the overwrite on 104 and 57, while the curves move by at most 0.029-0.060. So single-image counts, including the paper's two examples (4b and 5a), are not used to choose between configurations. Details: [docs/methodology.md](docs/methodology.md#per-image-instability).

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
  config.py                        Global constants: dataset paths, display size, external resources.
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
tests/                             pytest suite; tests are named as sentences (see Run).
docs/                              Derivations and evidence behind the README's tables.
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

### Tests

From the repository root:

```
python -m pytest tests                                          # about 20 s
python -m pytest tests --runslow -k reproduces_committed        # about 15 min: reruns the pipeline without the overwrite
```

A fresh clone runs what it can and skips the rest, with the reason:
- `needs_dataset`: the dataset under `codes/dataset/`.
- `needs_caffe`: the Caffe weights (`config.CAFFEMODEL`, or the `CAFFE_VGG16` environment variable).
- `needs_authors_repo`: a clone of kreimanlab/VisualSearchZeroShot (`config.VSZS`, or `VSZS`).
- `slow`: skipped unless `--runslow` is given.

The tests cover:
- the overwrite mechanism under Torch7's buffer rules;
- the ScanMatch grid, substitution matrix and alignment against the toolbox;
- the Supplementary Figure 6 examples;
- the committed headline results against the published values;
- the human Figure 4e curve;
- the config values and aliases.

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

## Documentation

| File | Contents |
|---|---|
| [docs/overwrite.md](docs/overwrite.md) | The Lua's shared-buffer overwrite: source lines, the 62-map check, the mechanism test, the lab's later code |
| [docs/model_configuration.md](docs/model_configuration.md) | Every pipeline setting per experiment, with file and line in the authors' scripts; pathways; Experiment 1 scoring |
| [docs/methodology.md](docs/methodology.md) | Why configurations are chosen by source, not by fit; per-image instability |
| [docs/fig6_scanpath_similarity.md](docs/fig6_scanpath_similarity.md) | Figure 6 method, bandwidth sweeps, ScanMatch, chance |
| [docs/dataset_findings.md](docs/dataset_findings.md) | Undocumented properties of the distributed dataset |

## Not verified

| Item | Status |
|---|---|
| The overwrite mechanism on real Torch7 | The test emulates Torch7's buffer rules in PyTorch, as read from the Torch7, nn and loadcaffe sources. It reproduces the authors' 62 maps, but it was never run on Torch7 itself, which is not installed. |
| Figure 6 chance bars | Not reproduced. The published curve falls with length (Experiment 1: 0.039 to 0.008). Every model tested rises: random slot order, uniform locations, shuffled images, and ScanMatch scoring. |
| Figure 6 quantisation, Experiments 2 and 3 | Undetermined. The Methods describe mean-shift clusters, but no source gives the bandwidth, and no single bandwidth fits all three bars. ScanMatch fits Experiment 3 but not Experiment 2. |
| Figure 6, Experiment 2 within/between order | Reversed (between above within, 100-250 px; published within +0.022). |
| Figure 6, the ten model variants | Not run. |
| Supplementary Figure 12C-D thin curves | A pixel reading of a raster image, not vector values. |
| Figure 3a/3b example | Chosen by rule (the first array IVSN finds on its 3rd fixation); it is not the paper's example. |
| Per-image fixation counts | Do not reproduce; only the aggregate curves do (see [Per-image instability](#per-image-instability)). |
| Figure 4d mean | 27 ms low, cause unknown (see [Known discrepancies](#known-discrepancies)). |
| Dataset paths in the notebooks | The notebooks hard-code their dataset paths independently of `codes/config.py`. This is deliberate, so the notebooks stay as they are, but a change to `config.py` does not reach them. |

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

## Known discrepancies

**Figures 4e and 5e, IVSN, 0.026 and 0.026 from the published curves** with the original code (0.044 and 0.102 for the method as described). The pipeline follows the original scripts. The published Figure 5e IVSN curve has error bars and is not a multiple of 1/67, so it is not a single deterministic pass, which bounds how closely one run can match it.

**Figure 4d, mean 27 ms low.** The standard deviation matches to 0.2 ms and the distribution peak matches, so the measured quantity is right. A shift with the spread preserved suggests a constant offset or a different trial set. No filter tested moved it by more than 5 ms.

**The lab-notebook Experiment 2 run is the PyTorch port's configuration, kept as a comparison.** The upstream notebook passes the target through `features[:30]` at 32×32, giving a 2×2×512 modulation kernel rather than the paper's 1×1×512 from pool5. It also resizes the search image whole to 512×512 rather than tiling at 224×224. It forces IVSN's first fixation to the centre and counts it as fixation 1, while the human centre is fixation 0 and is dropped. That asymmetry is a property of the port, not of the paper. This run fits Figure 4e within 0.072. The headline fits within 0.026 (both over all 30 fixations).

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
