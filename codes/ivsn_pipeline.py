"""One IVSN pipeline for Experiments 1, 2 and 3, following the original code (kreimanlab/VisualSearchZeroShot).

Common to all three: the authors' Caffe VGG16 weights with the Lua preprocessing (caffe_vgg.py); search
through layer 30, target (28x28) through layer 31 (pool5), so a 1x1x512 kernel; and three details of
the original code that the first PyTorch rebuild left out:
  1. resize to 1028 rows before tiling: PreprocessNaturalDesign.m and PreprocessWaldoImage.m resize the
     search image (bicubic) to 1028x1280 and cut it with blockproc 224. Exp 1 does not tile: the Lua
     scales the whole array to 224x224, so this detail does not apply there.
  2. padding 1 on the 1x1 convolution: nn.SpatialConvolution(512,1,1,1,1,1,1,1) in all three Lua
     scripts, so each 224 input gives a 16x16 map, not 14x14.
  3. Torch7-style resampling: image.scale's default bilinear (no antialiasing, corner-aligned) for the
     target and the search input; maps resized with MATLAB's default bicubic imresize.
Inputs are grayscale for Exps 1 and 2 and colour for Exp 3, as each Lua script loads them.
Search (Exps 2, 3): winner-take-all on the min-max-normalised map, no forced centre, permanent inhibition
of a win x win window (x-win/2+1 .. x+win/2) clipped to the 1024x1280 ground truth, target found when
that window overlaps the target box (visAttentionMap_*.m; Methods: bounding box).
"""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import run_caffe as RC

H, W, ROWS, TILE, TGT = 1024, 1280, 1028, 224, 28
torch.set_grad_enabled(False)


def torch7_scale(im, size):
    """Torch7 image.scale(src, w, h), default 'bilinear': no antialiasing, corner-aligned samples."""
    a = np.asarray(im, np.float32)
    x = torch.from_numpy(a if a.ndim == 3 else a[..., None]).permute(2, 0, 1)[None]
    y = F.interpolate(x, size=(size[1], size[0]), mode="bilinear", align_corners=True)[0].permute(1, 2, 0)
    y = y.clamp(0, 255).round().byte().numpy()
    return Image.fromarray(y if a.ndim == 3 else y[..., 0])


def load(path, colour):
    """Image as the Lua loads it: 3-channel colour, or 1-channel gray replicated to 3 channels."""
    im = Image.open(path)
    return im.convert("RGB") if colour else im.convert("L").convert("RGB")


def bicubic(a, size):
    """MATLAB imresize default (bicubic) for a float map; size = (width, height)."""
    return np.asarray(Image.fromarray(a.astype(np.float32)).resize(size, Image.BICUBIC))


def nets():
    return RC.build("caffe")


def kernel(net, target_path, colour):
    sn, tn, to_t = net
    t = tn(to_t(torch7_scale(load(target_path, colour), (TGT, TGT))).unsqueeze(0))
    assert t.shape == (1, 512, 1, 1)
    return t


def map16(net, im224, t):
    """16x16 attention map for one 224x224 input (padding 1)."""
    sn, tn, to_t = net
    a = F.conv2d(sn(to_t(im224).unsqueeze(0)), t, padding=1)
    assert a.shape == (1, 1, 16, 16)
    return a[0, 0].numpy()


def array_map(net, stim_path, target_path, size):
    """Exp 1: whole array scaled to 224 (no tiling), 16x16 map resized bicubic to `size` (w, h)."""
    t = kernel(net, target_path, colour=False)
    return bicubic(map16(net, torch7_scale(load(stim_path, False), (TILE, TILE)), t), size)


def tiled_map(net, stim_path, target_path, colour):
    """Exps 2, 3: 1028x1280 map from blockproc-224 tiles, each 16x16 map resized bicubic to its tile."""
    t = kernel(net, target_path, colour)
    img = load(stim_path, colour).resize((W, ROWS), Image.BICUBIC)
    out = np.zeros((ROWS, W), np.float32)
    for y in range(0, ROWS, TILE):
        for x in range(0, W, TILE):
            tile = img.crop((x, y, min(x + TILE, W), min(y + TILE, ROWS)))
            out[y:y + tile.size[1], x:x + tile.size[0]] = bicubic(map16(net, torch7_scale(tile, (TILE, TILE)), t), tile.size)
    return out


def gt_box(gt_path):
    """Target box (x0, y0, x1, y1) of the ground truth as visAttentionMap_*.m reads it:
    imresize to 1024x1280, mat2gray, im2bw(0.5)."""
    g = np.asarray(Image.open(gt_path).convert("L").resize((W, H), Image.BICUBIC), float)
    r, c = np.where((g - g.min()) / (g.max() - g.min()) > 0.5)
    return int(c.min()), int(r.min()), int(c.max()), int(r.max())


def search(amap, box, win, keep=80, maxfix=999):
    """Fixations to find (1-based) and the first `keep` fixations (x, y). No forced centre."""
    sal = (amap - amap.min()) / (amap.max() - amap.min())
    bx0, by0, bx1, by1 = box
    path = []
    for k in range(1, maxfix + 1):
        y, x = np.unravel_index(sal.argmax(), sal.shape)
        path.append((int(x), int(y)))
        y0, y1 = max(y - win // 2 + 1, 0), min(y + win // 2, H - 1)
        x0, x1 = max(x - win // 2 + 1, 0), min(x + win // 2, W - 1)
        if not (x1 < bx0 or x0 > bx1 or y1 < by0 or y0 > by1):
            return k, path[:keep]
        sal[y0:y1 + 1, x0:x1 + 1] = 0
    return maxfix, path[:keep]


# ---------------- the three experiments ----------------
def exp1(net=None):
    """Experiment 1: {"rank": [300 target ranks], "order": [300 slot orders, highest peak first]}.
    Slots ranked by peak attention in their boxes, as in exp1_arrays.ipynb."""
    net = net or nets()
    slots = RC.target_slots()
    rank, order = [], []
    for n in range(300):
        a = array_map(net, f"{RC.ARR}stimuli/array_{n+1}.jpg", f"{RC.ARR}target/target_{n+1}.jpg", (RC.IMG_W, RC.IMG_H))
        peak = {k: a[y0:y1 + 1, x0:x1 + 1].max() for k, (x0, y0, x1, y1) in RC.BOXES.items()}
        o = sorted(peak, key=peak.get, reverse=True)
        order.append(o)
        rank.append(o.index(slots[n]) + 1)
    return {"rank": rank, "order": order}


ND = "dataset/naturaldesign/"


def exp2_map(net, n):
    return tiled_map(net, f"{ND}stimuli/img{n:03}.jpg", f"{ND}target/t{n:03}.jpg", colour=False)


def exp2(net=None):
    """Experiment 2: ([240 fixation counts], {image: first 30 fixations}), 200 px window."""
    net = net or nets()
    res, paths = [], {}
    for n in range(1, 241):
        k, p = search(exp2_map(net, n), gt_box(f"{ND}gt/gt{n}.jpg"), win=200, keep=30)
        res.append(k)
        paths[n] = p
    return res, paths


def exp3_map(net, name):
    """Waldo map with the instruction panel (if any) set to the map's minimum (Methods: discarded)."""
    import exp3_waldo as X
    a = tiled_map(net, X.WD + "stimuli/" + name, X.WD + "target/waldo.JPG", colour=True)
    m = X.panel(name)
    if m is not None:
        mm = np.zeros(a.shape, bool)
        mm[:H] = m
        a[mm] = a.min()
    return a


def exp3(net=None):
    """Experiment 3: ({image: fixation count}, {image: first 80 fixations}), 100 px window."""
    import exp3_waldo as X
    net = net or nets()
    res, paths = {}, {}
    for name in X.NAMES:
        res[name], paths[name] = search(exp3_map(net, name), gt_box(X.WD + "gt/gt" + name[7:]), win=100, keep=80)
    return res, paths
