"""Experiment 3 (Where's Waldo) IVSN run in the paper's configuration.

The Experiment 2 pipeline (exp2_paper_config.py, run_caffe.py) with the Waldo specifics. Sources:
Zhang et al. (2018) Methods, and the original code in kreimanlab/VisualSearchZeroShot
(IVSNtopdown_30_31_waldo.lua, PreprocessWaldoImage.m, visAttentionMap_waldo.m):
  * search image resized to 1024x1280 and partitioned into 224x224 segments (blockproc 224); edge
    segments scaled to 224x224; search through layer 30 = features[:30] (Methods, Lua)
  * target: the one Waldo image (target/waldo.JPG, identical to the authors' sampleimg/waldo.JPG),
    28x28, through layer 31 = features[:31] (pool5) -> 1x1x512 kernel (Lua)
  * colour input: the Waldo Lua loads both images with 3 channels; arrays and natural design are gray
  * Caffe VGG16 weights with the original Lua preprocessing (caffe_vgg.py)
  * inhibition of return: permanent, 100x100 px window (Methods: "100 x 100 in Experiment 3";
    visAttentionMap_waldo.m: receptiveSize = 100, used for both IOR and the oracle check)
  * oracle: the fixation window overlaps the target box (gt/ masks are filled rectangles)
  * no forced centre: fixation 1 is the first attention maximum (visAttentionMap_waldo.m)
  * instruction panels: "At the model evaluation stage, these areas were also discarded" (Methods).
    mask/ holds the 13 images with a panel (black = panel); attention there is set to its minimum.
Two pipelines on the same weights, target and window:
  * "original" (headline): also follows the original code on the three points Experiment 2 left out.
    The image is resized (bicubic) to 1028x1280 and cut with blockproc 224 (PreprocessWaldoImage.m).
    The 1x1 convolution has padding 1, so each tile gives a 16x16 map (nn.SpatialConvolution(...,1,1,1,1)).
    Each map is resized bicubic to its tile and the tiles fill a 1028x1280 map, while the ground truth is
    1024x1280 and the window is clipped to it (visAttentionMap_waldo.m). The oracle tests the window
    against the ground-truth pixels. The target (730 px -> 28) and the tiles (-> 224) are scaled as
    Torch7's image.scale does by default: bilinear, no antialiasing.
  * "exp2": the Experiment 2 pipeline unchanged (1024 rows, no padding, bilinear), as a comparison.
Fit to the published IVSN curve (max |diff|, fixations 1-80): original 0.073, Experiment 2 pipeline 0.102.
On the paper's example (cropped_2_5, 9 fixations in Fig. 5b) the original pipeline takes 11 and the
Experiment 2 pipeline 3. The example count is fragile: with a PIL-bicubic target it is 9, with
PIL-bilinear 11, while the curve fit stays within 0.073-0.083 across those resampling choices.
Run from codes/. Writes ../results/Waldo/IVSN_{res,scanpath}_{paperconfig,exp2pipeline}_caffe_nocentre.pkl.
"""
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import exp2_paper_config as P
import run_caffe as RC

import config
WD = config.WD                  # dataset location (config.py)
OUT = "../results/Waldo/"
H, W, TILE, TGT, WIN = P.H, P.W, P.TILE, P.TGT, 100
KEEP = 80                       # fixations kept per scanpath (the human files hold up to 80)
NAMES = sorted(os.listdir(WD + "stimuli"))      # cropped_<book>_<page>.jpg, 67 images
assert len(NAMES) == 67, len(NAMES)


def rgb(path, size=None):
    im = Image.open(path).convert("RGB")
    return im.resize(size, Image.BILINEAR) if size else im


def attention(nets, name):
    """1024x1280 attention map for one Waldo image: 30 colour segments of 224, Waldo target."""
    sn, tn, to_t = nets
    boxes = [(y, x, min(y + TILE, H), min(x + TILE, W)) for y in range(0, H, TILE) for x in range(0, W, TILE)]
    img = rgb(WD + "stimuli/" + name, (W, H))
    t = tn(to_t(rgb(WD + "target/waldo.JPG", (TGT, TGT))).unsqueeze(0))
    assert t.shape == (1, 512, 1, 1)
    batch = torch.stack([to_t(img.crop((x0, y0, x1, y1)).resize((TILE, TILE), Image.BILINEAR))
                         for y0, x0, y1, x1 in boxes])
    a = F.conv2d(sn(batch), t)
    assert a.shape == (30, 1, 14, 14)
    amap = np.zeros((H, W), np.float32)
    for k, (y0, x0, y1, x1) in enumerate(boxes):
        amap[y0:y1, x0:x1] = F.interpolate(a[k:k + 1], size=(y1 - y0, x1 - x0), mode="bilinear",
                                           align_corners=False)[0, 0].numpy()
    return amap


def panel(name):
    """Boolean 1024x1280 mask of the instruction panel (True = discarded), or None."""
    f = WD + "mask/" + name
    if not os.path.exists(f):
        return None
    m = np.asarray(Image.open(f).convert("L").resize((W, H), Image.NEAREST))
    return m < 128


def bbox(name):
    """Target box (x0, y0, x1, y1) in 1280x1024 px, scaled as P.bbox does for Experiment 2."""
    g = np.asarray(Image.open(WD + "gt/gt" + name[7:]).convert("L")) > 127
    r, c = np.where(g)
    gh, gw = g.shape
    x0, y0 = int(c.min() / gw * W), int(r.min() / gh * H)
    w, h = int((c.max() - c.min()) / gw * W), int((r.max() - r.min()) / gh * H)
    return x0, y0, x0 + w, y0 + h


def torch7_scale(im, size):
    """Torch7 image.scale(src, w, h) in its default 'bilinear' mode: no antialiasing, corner-aligned samples.
    PIL's bilinear averages over the whole footprint when shrinking, which for the 730 px Waldo -> 28 px
    target gives a different (smoother) kernel."""
    x = torch.from_numpy(np.asarray(im, np.float32)).permute(2, 0, 1)[None]
    y = F.interpolate(x, size=(size[1], size[0]), mode="bilinear", align_corners=True)[0].permute(1, 2, 0)
    return Image.fromarray(y.clamp(0, 255).round().byte().numpy())


def attention_orig(nets, name):
    """1028x1280 attention map as the original code builds it (see the module docstring)."""
    sn, tn, to_t = nets
    t = tn(to_t(torch7_scale(Image.open(WD + "target/waldo.JPG").convert("RGB"), (TGT, TGT))).unsqueeze(0))
    img = Image.open(WD + "stimuli/" + name).convert("RGB").resize((W, 1028), Image.BICUBIC)   # imresize
    out = np.zeros((1028, W), np.float32)
    for y in range(0, 1028, TILE):
        for x in range(0, W, TILE):
            tile = img.crop((x, y, min(x + TILE, W), min(y + TILE, 1028)))
            a = F.conv2d(sn(to_t(torch7_scale(tile, (TILE, TILE))).unsqueeze(0)), t, padding=1)
            assert a.shape == (1, 1, 16, 16)
            out[y:y + tile.size[1], x:x + tile.size[0]] = np.asarray(
                Image.fromarray(a[0, 0].numpy()).resize(tile.size, Image.BICUBIC))
    return out


def gt_mask(name):
    """1024x1280 ground truth as visAttentionMap_waldo.m reads it: imresize, mat2gray, im2bw(0.5)."""
    g = np.asarray(Image.open(WD + "gt/gt" + name[7:]).convert("L").resize((W, H), Image.BICUBIC), float)
    return (g - g.min()) / (g.max() - g.min()) > 0.5


def search_orig(amap, gt, win=WIN, keep=KEEP, maxfix=P.MAXFIX):
    """visAttentionMap_waldo.m search: window x-win/2+1 .. x+win/2 clipped to the ground truth's bounds,
    target found if the window holds a ground-truth pixel, permanent inhibition of the window."""
    sal = (amap - amap.min()) / (amap.max() - amap.min())
    path = []
    for k in range(1, maxfix + 1):
        y, x = np.unravel_index(sal.argmax(), sal.shape)
        path.append((int(x), int(y)))
        y0, y1 = max(y - win // 2 + 1, 0), min(y + win // 2, gt.shape[0] - 1)
        x0, x1 = max(x - win // 2 + 1, 0), min(x + win // 2, gt.shape[1] - 1)
        if gt[y0:y1 + 1, x0:x1 + 1].any():
            return k, path[:keep]
        sal[y0:y1 + 1, x0:x1 + 1] = 0
    return maxfix, path[:keep]


def amap_for(nets, name, pipeline):
    """Attention map with the instruction panel (if any) set to the map's minimum."""
    amap = attention_orig(nets, name) if pipeline == "original" else attention(nets, name)
    m = panel(name)
    if m is not None:
        x0, y0, x1, y1 = bbox(name)
        assert not m[y0:y1 + 1, x0:x1 + 1].any(), f"{name}: target under the instruction panel"
        mm = np.zeros(amap.shape, bool)
        mm[:H] = m
        amap[mm] = amap.min()
    return amap


def run(kind="caffe", pipeline="original"):
    """Fixations to find ({name: count}) and the first KEEP fixations ({name: [(x, y)]}), no forced centre."""
    nets = RC.build(kind)
    res, paths = {}, {}
    for i, name in enumerate(NAMES, 1):
        amap = amap_for(nets, name, pipeline)
        if pipeline == "original":
            res[name], paths[name] = search_orig(amap, gt_mask(name))
        else:
            res[name], paths[name] = P.search(amap, bbox(name), centre=False, win=WIN, keep=KEEP)
        if i % 20 == 0:
            print(f"  waldo {kind} {pipeline}: {i}/67", flush=True)
    return res, paths


if __name__ == "__main__":
    for pipeline, tag in (("original", "paperconfig"), ("exp2", "exp2pipeline")):
        res, paths = run("caffe", pipeline)
        RC.save_or_verify(res, OUT + f"IVSN_res_{tag}_caffe_nocentre.pkl")
        RC.save_or_verify(paths, OUT + f"IVSN_scanpath_{tag}_caffe_nocentre.pkl")
        k = np.array(list(res.values()))
        f = k[k <= 80]
        print(f"{pipeline}: mean fixations, found within 80: {f.mean():.2f} ± {f.std(ddof=1):.2f} (paper 29.0 ± 21.6); "
              f"cropped_2_5: {res['cropped_2_5.jpg']} (paper 9)")
