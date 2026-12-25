"""Test the mechanism behind ivsn_pipeline's `overwrite` setting, independently of that emulation (which copies values).

The original Lua (kreimanlab/VisualSearchZeroShot, IVSNtopdown_30_31_*.lua) builds model_stimuli (layers 1-30)
and model_target (1-31) from the same cmodel:get(i) modules, forwards the search image, then the target, then
runs MMconv on the search output. Under Torch7's rules that corrupts the stored search activations:
  - loadcaffe builds nn.ReLU(true), in place (loadcaffe.cpp:250); in place, THNN Threshold sets its output to
    alias its input's storage (Threshold.c:15-21), so relu5_3's output is conv5_3's output buffer
  - nn.SpatialConvolution resizes its own self.output on every call (SpatialConvolutionMM.c:154/168), and
    THTensor resizeNd reallocates the storage only when it must grow (THTensor.c:849-850)
  - nn.Sequential returns the last module's output tensor (Sequential.lua:41-47); the Lua's :squeeze() makes a
    new tensor viewing the same storage (THTensor.c:545)
So the target pass writes its 512x2x2 conv5_3 output over the first 2048 values of the search features.
The lab's next Lua project (kreimanlab/HumanIntentionInferenceZeroShot, first commit 2018-07-31) builds the
target network with model_stimuli:clone('weight','bias'): shared weights, separate buffers.

(a) stock PyTorch, shared in-place ReLU modules: no corruption (PyTorch modules keep no output buffers)
(b) a minimal network under Torch7's buffer rules: corruption exactly as described; none with separate buffers
(c) the full Caffe VGG16 under the same rules, in the Lua's order: the authors' 62 distributed raw maps
    (choppednaturaldesign/, choppedwaldo/, results/result_30_31_{1,2}.mat) reproduced to about 1e-6
    with shared layers, 7-26% off with separate buffers.
(c) needs the Caffe weights and a clone of kreimanlab/VisualSearchZeroShot (config.VSZS); without them it
is skipped. Run: python -m pytest tests/test_shared_buffer.py
"""

import glob

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.io import loadmat

from conftest import needs_authors_repo, needs_caffe, needs_dataset


# ---------- Torch7's buffer rules, as layers ----------
class T7Conv:
    """nn.SpatialConvolution: SpatialConvolutionMM.c:154/168 resize self.output on every call; THTensor.c:849-850
    reallocate the storage only when it must grow; the result is written from the start of the storage."""
    def __init__(s, m): s.m, s.output = m, torch.empty(0)
    def __call__(s, x):
        y = F.conv2d(x, s.m.weight, s.m.bias, padding=s.m.padding)
        s.output.resize_(y.shape)
        return s.output.copy_(y)


class T7ReLU:
    """nn.ReLU(true) (loadcaffe.cpp:250) -> Threshold.c:15-21: in place, then THTensor_(set)(output, input)."""
    def __init__(s): s.output = torch.empty(0)
    def __call__(s, x):
        x.clamp_(min=0)
        return s.output.set_(x)


class T7Pool:
    def __init__(s, k): s.k, s.output = k, torch.empty(0)
    def __call__(s, x):
        y = F.max_pool2d(x, s.k, ceil_mode=True); s.output.resize_(y.shape); return s.output.copy_(y)


class T7Seq:
    """Sequential.lua:41-47: returns the last module's output tensor."""
    def __init__(s, mods): s.mods = mods
    def __call__(s, x):
        for m in s.mods:
            x = m(x)
        return x


def _small_net():
    torch.manual_seed(0)
    return nn.Conv2d(3, 8, 3, padding=1), nn.Conv2d(8, 8, 3, padding=1), torch.randn(1, 3, 14, 14), torch.randn(1, 3, 2, 2)


def _torch7_search_then_target(shared):
    """Search pass, then target pass, as in the Lua; returns (stored search output now, before, target's relu)."""
    conv1, conv2, xs, xt = _small_net()
    c1, r1, c2, r2 = T7Conv(conv1), T7ReLU(), T7Conv(conv2), T7ReLU()
    sn = T7Seq([c1, r1, c2, r2])
    tn = T7Seq([c1, r1, c2, r2, T7Pool(2)] if shared else [T7Conv(conv1), T7ReLU(), T7Conv(conv2), T7ReLU(), T7Pool(2)])
    with torch.no_grad():
        out_s = sn(xs.clone()).squeeze()          # the Lua's :squeeze(): a new view of the same storage (THTensor.c:545)
        before = out_s.clone()
        tn(xt.clone())
        relu_t = F.relu(conv2(F.relu(conv1(xt)))).reshape(-1)
    return out_s.reshape(-1), before.reshape(-1), relu_t


def test_stock_pytorch_shared_inplace_relu_does_not_corrupt():
    conv1, conv2, xs, xt = _small_net()
    relu1, relu2 = nn.ReLU(inplace=True), nn.ReLU(inplace=True)
    search_net = nn.Sequential(conv1, relu1, conv2, relu2)
    target_net = nn.Sequential(conv1, relu1, conv2, relu2, nn.MaxPool2d(2, ceil_mode=True))   # same module objects
    with torch.no_grad():
        s = search_net(xs); kept = s.clone(); target_net(xt)
    assert torch.equal(s, kept)


def test_torch7_rules_overwrite_the_first_values_with_the_targets_relu():
    now, before, relu_t = _torch7_search_then_target(shared=True)
    n = relu_t.numel()
    assert torch.equal(now[:n], relu_t)
    assert torch.equal(now[n:], before[n:])
    assert not torch.equal(now, before)


def test_separate_buffers_leave_the_search_activations_unchanged():
    now, before, _ = _torch7_search_then_target(shared=False)
    assert torch.equal(now, before)


@needs_dataset
@needs_caffe
@needs_authors_repo
def test_full_vgg_under_torch7_rules_reproduces_the_authors_62_maps():
    import config
    import ivsn_pipeline as U
    VS = config.VSZS
    _, tn, to_t = U.nets()
    mods = list(tn.modules())[1:]
    assert len(mods) == 31

    def t7(m):
        if isinstance(m, nn.Conv2d):
            return T7Conv(m)
        if isinstance(m, nn.ReLU):
            return T7ReLU()
        assert isinstance(m, nn.MaxPool2d) and m.ceil_mode
        return T7Pool(2)

    def lua_maps(pairs, shared):
        layers = [t7(m) for m in mods]
        sn7, tn7 = T7Seq(layers[:30]), T7Seq(layers if shared else [t7(m) for m in mods])
        out = []
        with torch.no_grad():
            for s_im, t_im in pairs:
                out_s = sn7(to_t(U.torch7_scale(s_im, (224, 224))).unsqueeze(0)).squeeze()
                out_t = tn7(to_t(U.torch7_scale(t_im, (28, 28))).unsqueeze(0))
                out.append(F.conv2d(out_s[None], out_t.reshape(1, 512, 1, 1), padding=1)[0, 0].numpy())
        return out

    def rel_err(theirs, ours):      # the Lua's random MMconv bias is the padding-ring value: removed
        T = np.stack([t - t[0, 0] for t in theirs]); O = np.stack(ours)
        return np.abs(O - T).max() / np.abs(T).max()

    sets = []
    for d, pre, tgt_path, colour in (("choppednaturaldesign/", "img_id004_", "sampleimg/targetgray004.jpg", False),
                                     ("choppedwaldo/", "img_id_2_1_", "sampleimg/waldo.JPG", True)):
        files = sorted(glob.glob(VS + d + pre + "*_layertopdown.mat"))
        assert len(files) == 30
        t_im = U.load(VS + tgt_path, colour)
        sets.append(([loadmat(f)["x"] for f in files], [(U.load(f.replace("_layertopdown.mat", ".jpg"), colour), t_im) for f in files]))
    sets.append(([loadmat(VS + f"results/result_30_31_{i}.mat")["x"] for i in (1, 2)],
                 [(U.load(config.ARR + f"stimuli/array_{i}.jpg", False), U.load(config.ARR + f"target/target_{i}.jpg", False)) for i in (1, 2)]))
    for theirs, pairs in sets:
        assert rel_err(theirs, lua_maps(pairs, shared=True)) < 1e-5
        assert rel_err(theirs, lua_maps(pairs, shared=False)) > 0.05
