"""Experiment 2 (natural design) IVSN run in the paper's configuration.

Model code reused from exp1_arrays.ipynb (VGG16 ImageNet weights, ceil_mode pools,
grayscale->RGB inputs, torchvision normalisation, 1x1 conv with no padding, bilinear
upsampling). Natural-design specifics. Sources: Zhang et al. (2018) Methods, "Visual search computational
models" (read from PMC6137219), and the original code in kreimanlab/VisualSearchZeroShot,
NOT the PyTorch port:
  * search image partitioned into 224x224 segments, each run separately, maps concatenated
    (Methods: "we partitioned the whole image into segments of size 224 x 224 ...";
    PreprocessNaturalDesign.m blockproc 224, visAttentionMap_naturaldesign.m stitching).
    Edge segments are smaller and are scaled to 224x224, as image.scale in the Lua does.
  * search through layer 30 = features[:30]; target through layer 31 = features[:31] (pool5),
    a 512 vector -> 1x1x512 kernel (Methods). Target size 28x28: not stated for IVSN in the
    Methods (only for Template Matching); taken from IVSNtopdown_30_31_naturaldesign.lua.
  * inhibition of return: permanent, 200x200 px window (Methods: "200 x 200 in Experiment 2")
  * oracle: fixation window overlaps the target bounding box (same test as utils.searchProcess;
    Methods: bounding box; the original MATLAB tests the window against the mask pixels)
Not replicated from the original: padding 1 on the 1x1 conv, bicubic imresize, resizing to
1028 rows before tiling.
Two search variants on the same attention maps:
  * centre : forced first fixation at the image centre, counted as fixation 1 (user spec)
  * nocentre: first fixation = first attention maximum (original MATLAB visAttentionMap_naturaldesign.m)
Run from codes/. Writes ../results/NaturalDesign/IVSN_res_paperconfig*.pkl (new files only).
"""
import os, pickle, sys
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

import config
ND = config.ND                  # dataset location (config.py)
OUT = "../results/NaturalDesign/"
H, W = config.IMG_H, config.IMG_W
TILE, TGT, WIN, MAXFIX = 224, 28, 200, 999

torch.set_grad_enabled(False)
vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).eval()
for m in vgg.features:
    if isinstance(m, torch.nn.MaxPool2d):
        m.ceil_mode = True
search_net = vgg.features[:30]
target_net = vgg.features[:31]
normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
to_t = lambda im: normalize(transforms.functional.to_tensor(im))


def attention(n):
    """Concatenated attention map (1024x1280) for image n, plus shapes for checks."""
    img = Image.open(f"{ND}stimuli/img{n:03}.jpg").convert("L").convert("RGB")
    assert img.size == (W, H)
    tgt = Image.open(f"{ND}target/t{n:03}.jpg").convert("L").convert("RGB").resize((TGT, TGT), Image.BILINEAR)
    t = target_net(to_t(tgt).unsqueeze(0))                       # (1, 512, 1, 1)
    boxes = [(y, x, min(y + TILE, H), min(x + TILE, W)) for y in range(0, H, TILE) for x in range(0, W, TILE)]
    # each segment (edge segments are smaller) is scaled to 224x224, as in the original Lua
    batch = torch.stack([to_t(img.crop((x0, y0, x1, y1)).resize((TILE, TILE), Image.BILINEAR))
                         for y0, x0, y1, x1 in boxes])
    s = search_net(batch)                                         # (30, 512, 14, 14)
    a = F.conv2d(s, t)                                            # (30, 1, 14, 14)
    amap = np.zeros((H, W), np.float32)
    for k, (y0, x0, y1, x1) in enumerate(boxes):
        amap[y0:y1, x0:x1] = F.interpolate(a[k:k + 1], size=(y1 - y0, x1 - x0), mode="bilinear",
                                           align_corners=False)[0, 0].numpy()
    return amap, tuple(s.shape), tuple(t.shape), tuple(a.shape), len(boxes)


def bbox(n):
    """Target box (x0, y0, x1, y1) in 1280x1024 px, computed as NaturalDesign.__getitem__ + bbox_cordinates."""
    g = cv2.imread(f"{ND}gt/gt{n}.jpg")[:, :, 0]                  # same decoder and channel as the port
    r, c = np.where(g == g.max())
    gh, gw = g.shape
    x0, y0 = int(c.min() / gw * W), int(r.min() / gh * H)
    w, h = int((c.max() - c.min()) / gw * W), int((r.max() - r.min()) / gh * H)
    return x0, y0, x0 + w, y0 + h


def search(amap, box, centre, win=WIN, keep=30):
    """Number of fixations to find the target (1-based) and the first `keep` fixations.

    win: inhibition and oracle window in px (Experiment 2: 200; Experiment 3 passes 100).
    """
    WIN = win
    sal = amap - amap.min()            # non-negative, so an inhibited (zeroed) window is never re-chosen first
    sal = sal / max(sal.max(), 1e-12) + 1e-6
    tx0, ty0, tx1, ty1 = box
    path = []
    for k in range(1, MAXFIX + 1):
        if centre and k == 1:
            y, x = H // 2, W // 2
        else:
            y, x = np.unravel_index(sal.argmax(), sal.shape)
        path.append((int(x), int(y)))
        # window x-WIN/2+1 .. x+WIN/2 (200 px: x-99 .. x+100), as in visAttentionMap_naturaldesign.m
        wx0, wx1 = max(x - WIN // 2 + 1, 0), min(x + WIN // 2, W - 1)
        wy0, wy1 = max(y - WIN // 2 + 1, 0), min(y + WIN // 2, H - 1)
        if not (wx1 < tx0 or wx0 > tx1 or wy1 < ty0 or wy0 > ty1):
            return k, path[:keep]
        sal[wy0:wy1 + 1, wx0:wx1 + 1] = 0
    return MAXFIX, path[:keep]


if __name__ == "__main__":
    res = {"centre": [], "nocentre": []}
    paths = {"centre": {}, "nocentre": {}}
    for n in range(1, 241):
        amap, s_sh, t_sh, a_sh, ntiles = attention(n)
        if n == 1:
            assert s_sh == (30, 512, 14, 14) and t_sh == (1, 512, 1, 1) and a_sh == (30, 1, 14, 14) and ntiles == 30, \
                (s_sh, t_sh, a_sh, ntiles)
            print("shapes OK: search", s_sh, "target", t_sh, "attention", a_sh, "tiles", ntiles, flush=True)
        b = bbox(n)
        for v in res:
            k, p = search(amap, b, centre=(v == "centre"))
            res[v].append(k)
            paths[v][n] = p
        if n % 40 == 0:
            print(f"image {n}/240", flush=True)
    for v, suffix in (("centre", ""), ("nocentre", "_nocentre")):
        f = f"{OUT}IVSN_res_paperconfig{suffix}.pkl"
        assert not os.path.exists(f), f"refusing to overwrite {f}"
        with open(f, "wb") as fh:
            pickle.dump(res[v], fh)
        with open(f"{OUT}IVSN_scanpath_paperconfig{suffix}.pkl", "wb") as fh:
            pickle.dump(paths[v], fh)
    print("saved")
