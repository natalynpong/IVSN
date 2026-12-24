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
Run from codes/. (c) needs the Caffe weights and a clone of kreimanlab/VisualSearchZeroShot at $VSZS
(default ~/fyp/VisualSearchZeroShot); without them it is skipped.
"""
import sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, "."); torch.manual_seed(0)

# ---------- (a) stock PyTorch: shared modules, in-place ReLU ----------
conv1, relu1, conv2, relu2 = nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(8, 8, 3, padding=1), nn.ReLU(inplace=True)
search_net = nn.Sequential(conv1, relu1, conv2, relu2)
target_net = nn.Sequential(conv1, relu1, conv2, relu2, nn.MaxPool2d(2, ceil_mode=True))   # same module objects, one extra layer
with torch.no_grad():
    xs, xt = torch.randn(1, 3, 14, 14), torch.randn(1, 3, 2, 2)
    s = search_net(xs); kept = s.clone(); target_net(xt)
print(f"(a) stock PyTorch, shared in-place ReLU modules: stored search activations changed by the target pass? "
      f"{not torch.equal(s, kept)} (max change {(s - kept).abs().max():.1e})")

# ---------- (b) Torch7 buffer rules ----------
class T7Conv:                          # nn.SpatialConvolution -> SpatialConvolutionMM.c:154/168 resizes self.output
    def __init__(s, m): s.m, s.output = m, torch.empty(0)
    def __call__(s, x):
        y = F.conv2d(x, s.m.weight, s.m.bias, padding=s.m.padding)
        s.output.resize_(y.shape)      # THTensor.c:849-850: storage reallocated only when it must grow
        return s.output.copy_(y)       # written from the start of the storage (output->storageOffset)
class T7ReLU:                          # nn.ReLU(true) (loadcaffe.cpp:250) -> Threshold.c:15-21
    def __init__(s): s.output = torch.empty(0)
    def __call__(s, x):
        x.clamp_(min=0)
        return s.output.set_(x)        # THTensor_(set)(output, input): aliases the input's storage
class T7Pool:
    def __init__(s, k): s.k, s.output = k, torch.empty(0)
    def __call__(s, x):
        y = F.max_pool2d(x, s.k, ceil_mode=True); s.output.resize_(y.shape); return s.output.copy_(y)
class T7Seq:                           # Sequential.lua:41-47: returns the last module's output tensor
    def __init__(s, mods): s.mods = mods
    def __call__(s, x):
        for m in s.mods: x = m(x)
        return x

def run(shared):
    c1, r1, c2, r2 = T7Conv(conv1), T7ReLU(), T7Conv(conv2), T7ReLU()
    sn = T7Seq([c1, r1, c2, r2])
    tn = T7Seq([c1, r1, c2, r2, T7Pool(2)] if shared else [T7Conv(conv1), T7ReLU(), T7Conv(conv2), T7ReLU(), T7Pool(2)])
    with torch.no_grad():
        out_s = sn(xs.clone()).squeeze(); ptr = out_s.data_ptr(); before = out_s.clone()
        tn(xt.clone())                                   # the target pass, after the search pass, as in the Lua
        relu_t = F.relu(conv2(F.relu(conv1(xt))))         # the target's relu output, computed independently
        n = relu_t.numel(); flat_now, flat_before = out_s.reshape(-1), before.reshape(-1)
    return ptr == out_s.data_ptr(), n, flat_now, flat_before, relu_t.reshape(-1)

for shared, lab in ((True, "shared layer objects (IVSN: cmodel:get(i) in both)"), (False, "weights only, separate buffers (clone('weight','bias'))")):
    same_ptr, n, now, before, rt = run(shared)
    changed = (now != before).nonzero().reshape(-1)
    print(f"(b) Torch7 rules, {lab}:")
    print(f"    values changed: {len(changed)} of {now.numel()}" + (f", indices {int(changed.min())}-{int(changed.max())}" if len(changed) else ""))
    if shared:
        print(f"    first {n} stored values == target's relu output: {torch.equal(now[:n], rt)}; remaining {now.numel() - n} unchanged: {torch.equal(now[n:], before[n:])}")

# ---------- (c) the full VGG under Torch7 rules, run in the Lua's order, against the authors' maps ----------
import glob, os, warnings; warnings.simplefilter("ignore")
VS = os.path.expanduser(os.environ.get("VSZS", "~/fyp/VisualSearchZeroShot")) + "/"
if not os.path.isdir(VS + "choppedwaldo"):
    sys.exit(f"(c) skipped: no kreimanlab/VisualSearchZeroShot clone at {VS}")
from scipy.io import loadmat
import ivsn_pipeline as U
_, tn, to_t = U.nets()
mods = list(tn.modules())[1:] if isinstance(tn, nn.Sequential) else list(tn.features)
assert len(mods) == 31, [type(m).__name__ for m in mods]
def t7(m):
    if isinstance(m, nn.Conv2d): return T7Conv(m)
    if isinstance(m, nn.ReLU): return T7ReLU()
    assert isinstance(m, nn.MaxPool2d) and m.ceil_mode; return T7Pool(2)
def lua_maps(pairs, shared):
    """pairs: [(search image, target image)] as the Lua sees them. One network per script, as in the Lua:
    for each image, model_stimuli:forward(search):squeeze(), then model_target:forward(target), then MMconv."""
    layers = [t7(m) for m in mods]
    sn7 = T7Seq(layers[:30])
    tn7 = T7Seq(layers if shared else [t7(m) for m in mods])
    out = []
    with torch.no_grad():
        for s_im, t_im in pairs:
            out_s = sn7(to_t(U.torch7_scale(s_im, (224, 224))).unsqueeze(0)).squeeze()
            out_t = tn7(to_t(U.torch7_scale(t_im, (28, 28))).unsqueeze(0))
            out.append(F.conv2d(out_s[None], out_t.reshape(1, 512, 1, 1), padding=1)[0, 0].numpy())
    return out
def score(theirs, ours):
    T = np.stack([t - t[0, 0] for t in theirs]); O = np.stack(ours)
    return np.abs(O - T).max() / np.abs(T).max()
sets = []
for exp, d, pre, tgt_path, colour in ((2, "choppednaturaldesign/", "img_id004_", "sampleimg/targetgray004.jpg", False),
                                      (3, "choppedwaldo/", "img_id_2_1_", "sampleimg/waldo.JPG", True)):
    files = sorted(glob.glob(VS + d + pre + "*_layertopdown.mat"))
    t_im = U.load(VS + tgt_path, colour)
    sets.append((f"Exp {exp}: the authors' {len(files)} tiles + target", [loadmat(f)["x"] for f in files],
                 [(U.load(f.replace("_layertopdown.mat", ".jpg"), colour), t_im) for f in files]))
sets.append(("Exp 1: arrays 1, 2", [loadmat(VS + f"results/result_30_31_{i}.mat")["x"] for i in (1, 2)],
             [(U.load(f"dataset/datasets/array/stimuli/array_{i}.jpg", False), U.load(f"dataset/datasets/array/target/target_{i}.jpg", False)) for i in (1, 2)]))
print("(c) full VGG under Torch7 rules, Lua order, no explicit copy; max|diff|/max vs the authors' raw maps:")
for lab, theirs, pairs in sets:
    print(f"    {lab:42s} shared layers {score(theirs, lua_maps(pairs, True)):.2e}   separate buffers {score(theirs, lua_maps(pairs, False)):.2e}")
