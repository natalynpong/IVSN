# Model configuration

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

## Scoring in Experiment 1

The human measure counts object visits, capped at six, so the model is scored to match. Resize the attention map to 756×676, take the peak within each of the six slot boxes, rank the slots, and take the rank of the target slot as the fixation count. No central starting fixation is forced, because an array's centre is empty and the published IVSN curve starts at 0.32, well above the 1/6 chance level. This is a design decision, not something the paper states.
