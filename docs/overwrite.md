# The original Lua's shared-buffer overwrite

Evidence for the side effect behind the two sets of IVSN results (README, "Two sets of IVSN results"). `ivsn_pipeline.CONFIG` emulates it with `overwrite=True`; `overwrite=False` gives the method as the Methods describe it.

## What the Lua does

The authors' Lua scripts contain a side effect that the Methods do not describe:
- They build the search and target networks from the same layer objects (`cmodel:get(i)`; `IVSNtopdown_30_31_array.lua:36-43`, `…naturaldesign.lua:37-47`, `…waldo.lua:37-47`), and loadcaffe's ReLUs run in place.
- Each script forwards the search image first and the target second (`…array.lua:91, 94`; `…naturaldesign.lua:105, 106`; `…waldo.lua:104, 105`).
- The target pass resizes the shared conv5_3 output buffer to 512×2×2 without reallocating it. So when the 1×1 convolution runs, the first 2,048 values of the search image's features (channels 0-10) are the target's features.

## Verified against the authors' own outputs

**This is verified against the authors' own outputs.** They distribute 62 raw network maps:
- the 30 tiles of natural-design image 4 (`choppednaturaldesign/*_layertopdown.mat`);
- the 30 tiles of Waldo `cropped_2_1` (`choppedwaldo/`);
- arrays 1 and 2 of Experiment 1 (`results/result_30_31_{1,2}.mat`).

With the overwrite emulated, `ivsn_pipeline.py` reproduces all 62 to about 1e-6 of the peak. Without it, they differ by 6.5-26%. From the authors' sample inputs, the stitched maps and fixation sequences of both examples then match `visAttentionMap_*.m` exactly. The same check confirmed that every other step is exact: the Torch7 resize, the anisotropic scaling of partial edge tiles, the bicubic map resize, the 1028-row stitched map, and the single global normalisation.

## The mechanism, tested on its own

**The mechanism is tested on its own, not only through the emulation** (`tests/test_shared_buffer.py`). The emulation copies the target's values in explicitly, so the test instead builds layers that follow Torch7's buffer rules, each checked in the Torch7 source:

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

## The lab's later code

**The lab's own later code builds the networks separately.** `kreimanlab/HumanIntentionInferenceZeroShot`, the next Lua project, was first committed on 2018-07-31, after IVSN's April 2018 code. In all three of its scripts (`torchMM/MMInferArray.lua:56`, `MMInferNaturalDesign.lua:56`, `MMFixationDistArray.lua:42`) it uses `model_target=model_stimuli:clone('weight','bias')`, which shares the weights but not the buffers. This was present from its first commit.

That is consistent with the pattern being recognised and avoided, though the commit gives no reason. `VisualSearchZeroShot` itself was never changed: its 2018-06-22 commit added the natural-design script with the same shared construction, and later commits touch only data and the README.

The other descendants do not bear on this:
- `kreimanlab/RefixationModel` (2020) uses a single PyTorch VGG16 and cosine similarity.
- `kreimanlab/VisualSearchAsymmetry` (eccNET, 2021) is TensorFlow.
- The upstream PyTorch port of IVSN (`IVSN_natural.ipynb`) also passes one `model_vgg`'s layers to both branches, which is harmless in PyTorch.

Run the tests: `python -m pytest tests/test_shared_buffer.py`. The full-network test needs the Caffe weights and a clone of kreimanlab/VisualSearchZeroShot (`config.VSZS`); without them it is skipped.
