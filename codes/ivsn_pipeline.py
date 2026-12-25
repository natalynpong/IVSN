"""One IVSN pipeline for Experiments 1, 2 and 3, configured per experiment from the original code
(kreimanlab/VisualSearchZeroShot). One code path; CONFIG says, per experiment, what the original scripts do.

Common to all three: the authors' Caffe VGG16 weights with the Lua preprocessing (caffe_vgg.py); search
through layer 30, target (28x28) through layer 31 (pool5), so a 1x1x512 kernel.
The three details checked in each original script (CONFIG holds the file:line evidence):
  tile_rows  resize to 1028 rows, then blockproc 224 (Preprocess*.m:13,16). Exp 1 has no tiling: its Lua
             scales the whole array to 224x224 (IVSNtopdown_30_31_array.lua:78).
  pad        padding of the 1x1 convolution: nn.SpatialConvolution(512,1,1,1,1,1,1,1) -> padW = padH = 1,
             16x16 map per 224 input.
  torch7     Torch7 image.scale (default 'bilinear', image.c Main_scaleLinear_rowcol): separable;
             enlarging = corner-aligned linear interpolation, shrinking = area average (box filter);
             on 'double' tensors with no rounding. Map resizing: MATLAB imresize default (bicubic).
  tile_jpeg  each tile is written to JPEG and read back by the Lua (Preprocess*.m:15 imwrite(..., '.jpg'),
             MATLAB's default Quality 75). PIL at quality 75 reproduces the authors' own tiles in
             choppednaturaldesign/ and choppedwaldo/ (same tables, grey / 4:2:0 colour; mean |diff| <= 0.02).
             Exp 1 writes no tiles: its Lua reads the array JPEG directly.
  overwrite  the Lua builds model_stimuli and model_target from the same cmodel:get(i) modules (loadcaffe's
             ReLUs are in place) and forwards the search image first, then the target. The target pass resizes
             the shared conv5_3 output buffer to 1x512x2x2 without reallocating, so the first 2048 values
             (channels 0-10) of the search image's relu5_3 features hold the target's relu5_3 when the 1x1
             convolution runs. A side effect of the original code, not part of the method in the Methods.
             Emulating it reproduces all 62 raw maps the authors distribute (choppednaturaldesign/,
             choppedwaldo/ *_layertopdown.mat; results/result_30_31_{1,2}.mat) to about 1e-6 of the peak;
             without it they differ by 6.5-26%. overwrite=False gives the method as described.
In the original scripts all four are present wherever they can apply, so the three configurations differ
only in what the experiments themselves differ in (tiling, colour, window).
Search (Exps 2, 3): winner-take-all on the min-max-normalised map, no forced centre, permanent inhibition
of a win x win window (x-win/2+1 .. x+win/2) clipped to the 1024x1280 ground truth, target found when
that window overlaps the target box (visAttentionMap_*.m; Methods: bounding box).
"""
import io

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import config
import run_caffe as RC

H, W = config.IMG_H, config.IMG_W
ROWS, TILE, TGT = 1028, 224, 28
torch.set_grad_enabled(False)

L_ARR, L_ND, L_W = "IVSNtopdown_30_31_array.lua", "IVSNtopdown_30_31_naturaldesign.lua", "IVSNtopdown_30_31_waldo.lua"
CONFIG = {
    1: dict(tile_rows=None, pad=1, torch7=True, tile_jpeg=None, colour=False, win=None, overwrite=True,
            evidence={"tile_jpeg": "absent: no tiles are written; " + L_ARR + ":76 image.load of the array JPEG",
                      "tile_rows": "absent: no Preprocess script; " + L_ARR + ":78 scales the whole array to 224",
                      "pad": L_ARR + ":50 nn.SpatialConvolution(NumTemplates,1,ConvSize,ConvSize,1,1,1,1)",
                      "torch7": L_ARR + ":78, :83 image.scale(stimuli|target, ...); map imresize, visAttentionMap_array.m:8",
                      "overwrite": L_ARR + ":36-43 both models from cmodel:get(i); :91 stimuli forward, :94 target forward, :107 MMconv on output_stimuli"}),
    2: dict(tile_rows=ROWS, pad=1, torch7=True, tile_jpeg=75, colour=False, win=200, overwrite=True,
            evidence={"tile_jpeg": "PreprocessNaturalDesign.m:15 imwrite(block_struct.data, ....jpg), default Quality 75",
                      "tile_rows": "PreprocessNaturalDesign.m:13 imresize(img, [1028 1280]); :16 blockproc 224",
                      "pad": L_ND + ":55 nn.SpatialConvolution(NumTemplates,1,ConvSize,ConvSize,1,1,1,1)",
                      "torch7": L_ND + ":83, :95 image.scale(target|stimuli, ...); map imresize, visAttentionMap_naturaldesign.m:61",
                      "overwrite": L_ND + ":37-47 both models from cmodel:get(i); :105 stimuli forward, :106 target forward, :110 MMconv on output_stimuli"}),
    3: dict(tile_rows=ROWS, pad=1, torch7=True, tile_jpeg=75, colour=True, win=100, overwrite=True,
            evidence={"tile_jpeg": "PreprocessWaldoImage.m:15 imwrite(block_struct.data, ....jpg), default Quality 75",
                      "tile_rows": "PreprocessWaldoImage.m:13 imresize(img, [1028 1280]); :16 blockproc 224",
                      "pad": L_W + ":55 nn.SpatialConvolution(NumTemplates,1,ConvSize,ConvSize,1,1,1,1)",
                      "torch7": L_W + ":83, :94 image.scale(target|stimuli, ...); map imresize, visAttentionMap_waldo.m:61",
                      "overwrite": L_W + ":37-47 both models from cmodel:get(i); :104 stimuli forward, :105 target forward, :109 MMconv on output_stimuli"}),
}


def _torch7_matrix(src, dst):
    """Weights of Torch7's 1-D Main_scaleLinear_rowcol (image.c), as a dst x src matrix. float32 like the C."""
    M = np.zeros((dst, src))
    if dst > src:
        if src == 1:
            M[:, 0] = 1
        else:
            scale = np.float32(src - 1) / np.float32(dst - 1)
            for di in range(dst - 1):
                f = np.float32(di) * scale
                i = int(f)
                f = np.float32(f - i)
                M[di, i] += 1 - f
                M[di, i + 1] += f
        M[dst - 1] = 0
        M[dst - 1, src - 1] = 1
    elif dst < src:
        scale = np.float32(src) / np.float32(dst)
        i0, f0 = 0, np.float32(0)
        for di in range(dst):
            f1 = np.float32(np.float32(di + 1) * scale)
            i1 = int(f1)
            f1 = np.float32(f1 - i1)
            row = np.zeros(src)
            row[i0] += 1 - f0
            row[i0 + 1:i1] += 1
            if i1 < src:
                row[i1] += f1
            M[di] = row / row.sum()
            i0, f0 = i1, f1
    else:
        M = np.eye(src)
    return M


def torch7_scale(im, size):
    """Torch7 image.scale(src, w, h) on a 'double' image: float HxWx3 (0..255 scale), no rounding."""
    a = np.asarray(im, np.float64)
    a = a if a.ndim == 3 else a[..., None]
    My, Mx = _torch7_matrix(a.shape[0], size[1]), _torch7_matrix(a.shape[1], size[0])
    return np.einsum("ys,sxc->yxc", My, np.einsum("xs,ysc->yxc", Mx, a)).astype(np.float32)


def _cubic(x, a=-0.5):
    x = np.abs(x)
    return np.where(x <= 1, (a + 2) * x**3 - (a + 3) * x**2 + 1,
                    np.where(x < 2, a * x**3 - 5 * a * x**2 + 8 * a * x - 4 * a, 0))


def _matlab_bicubic_matrix(src, dst):
    """MATLAB imresize 'bicubic' (Keys a = -0.5, pixel-centre mapping, replicated edges), enlarging."""
    assert dst >= src
    u = (np.arange(1, dst + 1) / (dst / src)) + 0.5 * (1 - 1 / (dst / src))
    left = np.floor(u - 2)
    idx = left[:, None] + np.arange(4)[None] + 1
    w = _cubic(u[:, None] - idx)
    w /= w.sum(1, keepdims=True)
    M = np.zeros((dst, src))
    for r in range(dst):
        for k in range(4):
            M[r, int(np.clip(idx[r, k], 1, src)) - 1] += w[r, k]
    return M


def bicubic(a, size):
    """MATLAB imresize(a, [h w]) default bicubic, for a (small) float map; size = (width, height)."""
    return (_matlab_bicubic_matrix(a.shape[0], size[1]) @ a @ _matlab_bicubic_matrix(a.shape[1], size[0]).T).astype(np.float32)


def load(path, colour):
    """Image as the Lua loads it: 3-channel colour, or 1-channel gray replicated to 3 channels."""
    im = Image.open(path)
    return im.convert("RGB") if colour else im.convert("L").convert("RGB")


def nets():
    return RC.build("caffe")


def _scale(im, size, cfg):
    """Input resize to `size` (w, h): Torch7 image.scale when cfg['torch7'], else PIL bilinear."""
    return torch7_scale(im, size) if cfg["torch7"] else np.asarray(im.resize(size, Image.BILINEAR), np.float32)


def _map_resize(a, size, cfg):
    """Map resize to `size` (w, h): MATLAB bicubic imresize when cfg['torch7'], else torch bilinear."""
    if cfg["torch7"]:
        return bicubic(a, size)
    return F.interpolate(torch.from_numpy(a)[None, None], size=(size[1], size[0]), mode="bilinear",
                         align_corners=False)[0, 0].numpy()


def _jpeg(tile, quality, colour):
    """JPEG write and read back, as imwrite (grey tiles stay single-channel) and the Lua image.load."""
    b = io.BytesIO()
    tile.convert("RGB" if colour else "L").save(b, "JPEG", quality=quality)
    return Image.open(io.BytesIO(b.getvalue())).convert("RGB" if colour else "L").convert("RGB")


def attention_map(net, exp, stim_path, target_path, size=None, **override):
    """IVSN attention map for one search image, configured by CONFIG[exp].
    Untiled (Exp 1): whole image to 224, map resized to `size` (w, h).
    Tiled (Exps 2, 3): image resized to tile_rows x 1280, blockproc-224 tiles each scaled to 224,
    each tile map resized to its tile; returns a tile_rows x 1280 map."""
    cfg = {**CONFIG[exp], **override}
    sn, tn, to_t = net
    tin = to_t(_scale(load(target_path, cfg["colour"]), (TGT, TGT), cfg)).unsqueeze(0)
    t = tn(tin)
    assert t.shape == (1, 512, 1, 1)
    t5 = sn(tin).reshape(-1) if cfg["overwrite"] else None      # the target's relu5_3, 512x2x2
    n = 14 + 2 * cfg["pad"]

    def one(im):
        s = sn(to_t(_scale(im, (TILE, TILE), cfg)).unsqueeze(0))
        if t5 is not None:                                          # the Lua's shared-buffer overwrite
            s = s.clone()
            s.view(-1)[:t5.numel()] = t5
        a = F.conv2d(s, t, padding=cfg["pad"])
        assert a.shape == (1, 1, n, n)
        return a[0, 0].numpy()

    img = load(stim_path, cfg["colour"])
    if cfg["tile_rows"] is None:
        return _map_resize(one(img), size, cfg)
    rows = cfg["tile_rows"]
    img = img.resize((W, rows), Image.BICUBIC)
    out = np.zeros((rows, W), np.float32)
    for y in range(0, rows, TILE):
        for x in range(0, W, TILE):
            tile = img.crop((x, y, min(x + TILE, W), min(y + TILE, rows)))
            if cfg["tile_jpeg"]:
                tile = _jpeg(tile, cfg["tile_jpeg"], cfg["colour"])
            out[y:y + tile.size[1], x:x + tile.size[0]] = _map_resize(one(tile), tile.size, cfg)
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
def exp1(net=None, **override):
    """Experiment 1: {"rank": [300 target ranks], "order": [300 slot orders, highest peak first]}.
    Slots ranked by peak attention in their boxes, as in exp1_arrays.ipynb."""
    net = net or nets()
    slots = RC.target_slots()
    rank, order = [], []
    for n in range(300):
        a = attention_map(net, 1, f"{RC.ARR}stimuli/array_{n+1}.jpg", f"{RC.ARR}target/target_{n+1}.jpg", (RC.IMG_W, RC.IMG_H), **override)
        peak = {k: a[y0:y1 + 1, x0:x1 + 1].max() for k, (x0, y0, x1, y1) in RC.BOXES.items()}
        o = sorted(peak, key=peak.get, reverse=True)
        order.append(o)
        rank.append(o.index(slots[n]) + 1)
    return {"rank": rank, "order": order}


ND = config.ND                  # dataset location (config.py)


def exp2_map(net, n, **override):
    return attention_map(net, 2, f"{ND}stimuli/img{n:03}.jpg", f"{ND}target/t{n:03}.jpg", **override)


def exp2(net=None, **override):
    """Experiment 2: ([240 fixation counts], {image: first 30 fixations}), 200 px window."""
    net = net or nets()
    res, paths = [], {}
    for n in range(1, 241):
        k, p = search(exp2_map(net, n, **override), gt_box(f"{ND}gt/gt{n}.jpg"), win=CONFIG[2]["win"], keep=30)
        res.append(k)
        paths[n] = p
    return res, paths


def exp3_map(net, name, **override):
    """Waldo map with the instruction panel (if any) set to the map's minimum (Methods: discarded)."""
    import exp3_waldo as X
    a = attention_map(net, 3, X.WD + "stimuli/" + name, X.WD + "target/waldo.JPG", **override)
    m = X.panel(name)
    if m is not None:
        mm = np.zeros(a.shape, bool)
        mm[:H] = m
        a[mm] = a.min()
    return a


def exp3(net=None, **override):
    """Experiment 3: ({image: fixation count}, {image: first 80 fixations}), 100 px window."""
    import exp3_waldo as X
    net = net or nets()
    res, paths = {}, {}
    for name in X.NAMES:
        res[name], paths[name] = search(exp3_map(net, name, **override), gt_box(X.WD + "gt/gt" + name[7:]), win=CONFIG[3]["win"], keep=80)
    return res, paths
