"""Experiment 1 geometry, network construction and result-file helpers; and the superseded weight-set runs.

Used by the current pipeline (ivsn_pipeline.py, run_pipeline.py, scanpath_similarity.py):
* ``build(kind)``: the search (features[:30], relu5_3) and target (features[:31], pool5) networks with
  their input transform, for kind "caffe" (the authors' weights, Lua preprocessing: BGR, x256, mean
  subtracted) or "torchvision" (ImageNet normalisation).
* Experiment 1 geometry, recovered from the arrays (README, docs/dataset_findings.md): the array image is
  ``IMG_W`` x ``IMG_H`` = 676 x 756 px; ``BOXES`` are the six 156 x 156 px object slots, (x0, y0, x1, y1)
  inclusive, clockwise from lower-left. ``target_slots()``: the target's slot in each of the 300 arrays,
  1-based, = find(arraycate == targetcate) in psy/array.mat.
* ``save_or_verify(obj, path)``: writes a new result file; if it exists, asserts the rerun reproduces it
  exactly (==) and leaves it unchanged. Result files are never overwritten.

Superseded (kept for the record, not alternatives; see the README, "Superseded model numbers"):
* ``exp1(kind)``: Experiment 1 with PIL bilinear resizing, no padding, bilinear map; ranks the six slots
  by peak attention. ``exp2(kind)``: exp2_paper_config.py's pipeline (30 tiles of 224, 28 target, 200 px
  inhibition, bbox oracle), both centre variants. Only the weights and the input preprocessing change.

Run from codes/. ``python run_caffe.py`` writes new result files only.
"""
import os, pickle, sys
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.io import loadmat
from torchvision import models, transforms

assert os.path.exists("utils.py"), "run from codes/"
from caffe_vgg import caffe_vgg16, caffe_input
import exp2_paper_config as P

torch.set_grad_enabled(False)
norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def build(kind):
    if kind == "caffe":
        vgg, _ = caffe_vgg16()
        to_t = caffe_input
    else:
        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).eval()
        for m in vgg.features:
            if isinstance(m, torch.nn.MaxPool2d):
                m.ceil_mode = True
        to_t = lambda im: norm(transforms.functional.to_tensor(im))
    return vgg.features[:30], vgg.features[:31], to_t


def gray(path, size=None):
    im = Image.open(path).convert("L").convert("RGB")
    return im.resize((size, size), Image.BILINEAR) if size else im


# ---------------- Experiment 1 ----------------
import config
ARR = config.ARR                # dataset location (config.py)
IMG_W, IMG_H = 676, 756
BOXES = {1: (0, 450, 155, 605), 2: (0, 150, 155, 305), 3: (260, 0, 415, 155),
         4: (520, 150, 675, 305), 5: (520, 450, 675, 605), 6: (260, 600, 415, 755)}


def target_slots():
    MyData = loadmat(ARR + "psy/array.mat", squeeze_me=True, struct_as_record=False)["MyData"]
    return np.array([int(np.where(MyData[n].arraycate == MyData[n].targetcate)[0][0]) + 1 for n in range(300)])

paper_m = np.array([0.32, 0.52, 0.67, 0.80, 0.89, 1.00])


def exp1(kind):
    sn, tn, to_t = build(kind)
    target_slot = target_slots()
    rank = np.zeros(300, int)
    for n in range(300):
        s = sn(to_t(gray(f"{ARR}stimuli/array_{n+1}.jpg", 224)).unsqueeze(0))
        t = tn(to_t(gray(f"{ARR}target/target_{n+1}.jpg", 28)).unsqueeze(0))
        assert s.shape == (1, 512, 14, 14) and t.shape == (1, 512, 1, 1)
        a = F.interpolate(F.conv2d(s, t), size=(IMG_H, IMG_W), mode="bilinear", align_corners=False)[0, 0].numpy()
        peak = {k: a[y0:y1 + 1, x0:x1 + 1].max() for k, (x0, y0, x1, y1) in BOXES.items()}
        order = sorted(peak, key=peak.get, reverse=True)
        rank[n] = order.index(target_slot[n]) + 1
    accu = np.array([(rank <= k).mean() for k in range(1, 7)])
    return rank, accu


# ---------------- Experiment 2 ----------------
def attention(nets, n):
    """Concatenated 1024x1280 attention map for natural-design image n: 30 segments of 224, as P.attention."""
    sn, tn, to_t = nets
    H, W, T = P.H, P.W, P.TILE
    boxes = [(y, x, min(y + T, H), min(x + T, W)) for y in range(0, H, T) for x in range(0, W, T)]
    img = gray(f"{P.ND}stimuli/img{n:03}.jpg")
    t = tn(to_t(gray(f"{P.ND}target/t{n:03}.jpg", P.TGT)).unsqueeze(0))
    batch = torch.stack([to_t(img.crop((x0, y0, x1, y1)).resize((T, T), Image.BILINEAR)) for y0, x0, y1, x1 in boxes])
    a = F.conv2d(sn(batch), t)
    amap = np.zeros((H, W), np.float32)
    for k, (y0, x0, y1, x1) in enumerate(boxes):
        amap[y0:y1, x0:x1] = F.interpolate(a[k:k + 1], size=(y1 - y0, x1 - x0), mode="bilinear",
                                           align_corners=False)[0, 0].numpy()
    return amap


def exp2(kind):
    """Fixations to find ({variant: [240 counts]}) and first 30 fixations ({variant: {image: [(x, y)]}})."""
    nets = build(kind)
    res = {"centre": [], "nocentre": []}
    paths = {"centre": {}, "nocentre": {}}
    for n in range(1, 241):
        amap, b = attention(nets, n), P.bbox(n)
        for v in res:
            k, p = P.search(amap, b, centre=(v == "centre"))
            res[v].append(k)
            paths[v][n] = p
        if n % 60 == 0:
            print(f"  exp2 {kind}: {n}/240", flush=True)
    return res, paths


def save(obj, path):
    assert not os.path.exists(path), f"refusing to overwrite {path}"
    with open(path, "wb") as fh:
        pickle.dump(obj, fh)


def save_or_verify(obj, path):
    """Write a new result file; if it exists, check the rerun reproduces it exactly and leave it unchanged."""
    if os.path.exists(path):
        with open(path, "rb") as fh:
            old = pickle.load(fh)
        assert old == obj, f"rerun differs from the saved {path}; not overwritten"
        print(f"  verified {path}")
    else:
        save(obj, path)
        print(f"  saved {path}")


if __name__ == "__main__":
    # Existing result files are verified against the rerun, never overwritten.
    for kind in ("torchvision", "caffe"):
        rank, accu = exp1(kind)
        print(f"EXP1 {kind:11s} curve {np.round(accu, 3)}  max|diff| {np.abs(accu - paper_m).max():.3f}"
              f"  mean fix {rank.mean():.2f} ± {rank.std(ddof=1):.2f}", flush=True)
        if kind == "caffe":
            save_or_verify(rank.tolist(), "../results/Array/IVSN_rank_caffe.pkl")
    res, paths = exp2("caffe")
    for v, suffix in (("centre", ""), ("nocentre", "_nocentre")):
        save_or_verify(res[v], f"../results/NaturalDesign/IVSN_res_paperconfig_caffe{suffix}.pkl")
        save_or_verify(paths[v], f"../results/NaturalDesign/IVSN_scanpath_paperconfig_caffe{suffix}.pkl")
