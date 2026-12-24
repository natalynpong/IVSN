"""Scanpath similarity score for Figure 6 (Zhang et al. 2018), Supplementary Figure 6 reading.

Definition used (Methods, "Comparisons of fixation patterns", and Supplementary Figure 6):
- Fixations are turned into letters. Experiment 1: the six object locations. Experiments 2-3: a mean-shift
  clustering (flat kernel, bandwidth `bw` px) per image over all human fixations on that image (15
  subjects, both presentations, central start excluded); each cluster is a letter.
- Each sequence starts after the central start, is cut to the first N fixations (6, 30, 80), and its
  first fixation is dropped. This is the rule that reproduces all five Supplementary Figure 6 scores.
- Two sequences are compared on their first x letters, for every x where both have at least x letters
  (Supplementary text). Needleman-Wunsch with match 1, mismatch 0, gap 0 (= longest common
  subsequence), divided by the longer sequence (= x).
- A pair's score on an image is the mean over x; a subject's score is the mean over images (and over
  partners, model repetitions); bars are mean +- SEM over the 15 subjects. This follows the lab's
  later code (kreimanlab/RefixationModel, fcn_MMevalSSAcrossTime.m: nanmean over x, then over images).

Letters for fixations that are not human (IVSN, chance): `assign="nearest"` gives the nearest cluster
centre's letter; `assign="within"` gives it only within the bandwidth (Experiment 1: inside the slot's
box), otherwise a letter that matches nothing.
"""
import glob

import numpy as np
from scipy.io import loadmat

import exp2_paper_config as P
import exp3_waldo as X
import run_caffe as RC

L = lambda f: loadmat(f, squeeze_me=True, struct_as_record=False)
N = {1: 6, 2: 30, 3: 80}
NOMATCH_A, NOMATCH_B, PAD = -1, -2, -3          # letters that match nothing


# ---------------- clustering ----------------
def meanshift(pts, bw, iters=300):
    """Flat-kernel mean shift seeded at every point; centres closer than bw merged (as sklearn's MeanShift)."""
    pts = np.asarray(pts, float).reshape(-1, 2)
    if len(pts) == 0:                            # no human fixation after the start: no letters
        return pts
    c = pts.copy()
    for _ in range(iters):
        d = np.linalg.norm(c[:, None] - pts[None], axis=2) <= bw
        new = (d[:, :, None] * pts[None]).sum(1) / d.sum(1, keepdims=True)
        if np.abs(new - c).max() < 1e-3 * bw:
            c = new
            break
        c = new
    # merge: keep centres in order of support, drop those within bw of a kept one
    support = (np.linalg.norm(c[:, None] - pts[None], axis=2) <= bw).sum(1)
    kept = []
    for i in np.argsort(-support, kind="stable"):
        if all(np.linalg.norm(c[i] - c[k]) >= bw for k in kept):
            kept.append(i)
    return c[kept]


def letters(pts, centres, bw, within, nomatch):
    if len(pts) == 0:
        return np.zeros(0, int)
    if len(centres) == 0:
        return np.full(len(pts), nomatch)
    d = np.linalg.norm(np.asarray(pts, float).reshape(-1, 2)[:, None] - centres[None], axis=2)
    lab = d.argmin(1)
    if within:
        lab = np.where(d.min(1) <= bw, lab, nomatch)
    return lab


# ---------------- scoring ----------------
def pair_scores(A, B, N_):
    """A, B: lists of letter sequences (first fixation already dropped). Returns per-pair mean over x of
    LCS(A[:x], B[:x]) / x, for x up to min(len A, len B, N_); NaN where that is 0."""
    n = len(A)
    out = np.full(n, np.nan)
    if n == 0:
        return out
    a = np.full((n, N_), PAD, int); b = np.full((n, N_), PAD - 1, int)
    la = np.array([min(len(s), N_) for s in A]); lb = np.array([min(len(s), N_) for s in B])
    for k in range(n):
        a[k, :la[k]] = A[k][:N_]; b[k, :lb[k]] = B[k][:N_]
    a[a == NOMATCH_B] = NOMATCH_A                # non-matching letters stay distinct across sides
    b[b == NOMATCH_A] = NOMATCH_B
    m = np.minimum(la, lb)
    prev = np.zeros((n, N_ + 1), int)
    diag = np.zeros((n, N_ + 1))
    for i in range(1, N_ + 1):
        cur = np.zeros((n, N_ + 1), int)
        eq = a[:, i - 1:i] == b
        for j in range(1, N_ + 1):
            cur[:, j] = np.maximum(np.maximum(prev[:, j], cur[:, j - 1]), prev[:, j - 1] + eq[:, j - 1])
        diag[:, i] = cur[:, i] / i
        prev = cur
    valid = np.arange(N_ + 1)[None] <= m[:, None]
    valid[:, 0] = False
    s = np.where(valid, diag, 0).sum(1)
    ok = m > 0
    out[ok] = s[ok] / m[ok]
    return out


def prep(seq, N_, drop_first=True):
    """Cut to the first N fixations after the central start, then drop the first fixation."""
    seq = list(seq)[:N_]
    return seq[1:] if drop_first else seq


# ---------------- data ----------------
def humans(exp):
    """{subject: {image: (first, second)}} fixation lists (x, y) after the central start, cut at the find
    (oracle). Images are keys of the model scanpath dictionaries."""
    out = {}
    if exp == 1:
        ARR = RC.ARR
        files = sorted(f for f in glob.glob(ARR + "psy/ProcessScanpath_array/subj*_oracle.mat"))
        seq = L(ARR + "psy/array_seq.mat")["seq"].astype(int) - 1
        fix_row = np.argsort(seq)                # image-order row -> presentation-order row
        SLOT_AT = {(365, 988): 1, (90, 512): 2, (365, 36): 3, (915, 36): 4, (1190, 512): 5, (915, 988): 6}
        for f in files:
            s = L(f); fd, sm = s["FixData"], s["scoremat"]
            per = {}
            for n in range(300):
                pres = []
                for r in (n, n + 300):
                    xs, ys = np.atleast_1d(fd.Fix_posx[fix_row[r]]), np.atleast_1d(fd.Fix_posy[fix_row[r]])
                    sl = [SLOT_AT[(int(x), int(y))] for x, y in zip(xs[1:], ys[1:])]
                    hit = np.where(np.nan_to_num(sm[r]) == 1)[0]
                    sl = sl[:hit[0] + 1] if len(hit) else sl[:6]
                    pres.append((fix_row[r], sl))
                pres.sort()                          # earlier presentation first
                per[n] = (pres[0][1], pres[1][1])
            out[f] = per
        return out
    if exp == 2:
        psy = P.ND + "psy/"
        files = sorted(glob.glob(psy + "ProcessScanpath_naturaldesign/subj*_oracle.mat"))
        img = L(psy + "naturaldesign.mat")["MyData"].astype(int)[L(psy + "naturaldesign_seq.mat")["seq"].astype(int) - 1]
    else:
        psy = X.WD + "psy/"
        files = sorted(glob.glob(psy + "ProcessScanpath_waldo/subj*_oracle.mat"))
        md = L(psy + "waldo.mat")["MyData"]
        img = np.array([m.targetname for m in md])[L(psy + "waldo_seq.mat")["seq"].astype(int) - 1]
    assert len(files) == 15
    for f in files:
        fd = L(f)["FixData"]
        per = {}
        for t, i in enumerate(img):
            key = int(i) if exp == 2 else str(i)
            xs, ys = np.atleast_1d(fd.Fix_posx[t]).astype(float), np.atleast_1d(fd.Fix_posy[t]).astype(float)
            per.setdefault(key, []).append(list(zip(xs[1:], ys[1:])))
        assert all(len(v) == 2 for v in per.values())
        out[f] = {k: tuple(v) for k, v in per.items()}
    return out


def chance_paths(exp, key, rng, reps=100, model="location"):
    """Chance scanpaths for one image. model="location": a uniform random location per fixation with
    infinite IOR in the inhibition window, stopping when the window overlaps the target (Methods);
    Experiment 1: a uniform random point in the array image, stopping inside the target's box.
    model="order" (Experiment 1): a random ordering of the six slots, stopping at the target."""
    if exp == 1:
        global _SLOTS
        _SLOTS = _SLOTS if _SLOTS is not None else RC.target_slots()
        slots = _SLOTS
        tgt = slots[key]
        if model == "order":
            return [[int(s) for s in (lambda o: o[:list(o).index(tgt) + 1])(rng.permutation(6) + 1)] for _ in range(reps)]
        paths = []
        for _ in range(reps):
            p = []
            for _ in range(6):
                x, y = rng.uniform(0, RC.IMG_W), rng.uniform(0, RC.IMG_H)
                sl = next((k for k, (x0, y0, x1, y1) in RC.BOXES.items() if x0 <= x <= x1 and y0 <= y <= y1), NOMATCH_B)
                p.append(sl)
                if sl == tgt:
                    break
            paths.append(p)
        return paths
    H, W = 1024, 1280
    win = 200 if exp == 2 else 100
    bx0, by0, bx1, by1 = P.bbox(key) if exp == 2 else X.bbox(key)
    paths = []
    for _ in range(reps):
        free = np.ones((H, W), bool)
        p = []
        for _ in range(N[exp]):
            while True:
                y, x = rng.integers(H), rng.integers(W)
                if free[y, x]:
                    break
            p.append((float(x), float(y)))
            y0, y1 = max(y - win // 2 + 1, 0), min(y + win // 2, H - 1)
            x0, x1 = max(x - win // 2 + 1, 0), min(x + win // 2, W - 1)
            if not (x1 < bx0 or x0 > bx1 or y1 < by0 or y0 > by1):
                break
            free[y0:y1 + 1, x0:x1 + 1] = False
        paths.append(p)
    return paths


# ---------------- the four bars ----------------
_HUMANS, _SLOTS = {}, None


def ivsn_paths(exp):
    import pickle
    if exp == 1:
        with open("../results/Array/IVSN_rank_origcode.pkl", "rb") as fh:
            d = pickle.load(fh)
        return {n: list(o[:r]) for n, (o, r) in enumerate(zip(d["order"], d["rank"]))}
    f = "../results/NaturalDesign/" if exp == 2 else "../results/Waldo/"
    with open(f + "IVSN_scanpath_origcode_jpeg.pkl", "rb") as fh:
        return {k: [tuple(map(float, q)) for q in v] for k, v in pickle.load(fh).items()}


def bars(exp, bw=None, assign="within", drop_first=True, chance_model="location", reps=100, seed=0):
    """Per-subject scores (15,) for within-subject, between-subject, IVSN-human and chance-human."""
    if exp not in _HUMANS:
        _HUMANS[exp] = humans(exp)
    H = _HUMANS[exp]
    subj = sorted(H)
    keys = sorted(H[subj[0]])
    model = ivsn_paths(exp)
    rng = np.random.default_rng(seed)
    Nx = N[exp]
    lab_h, lab_m, lab_c = {}, {}, {}
    for k in keys:
        if exp == 1:
            lab_h[k] = {s: tuple(prep(p, Nx, drop_first) for p in H[s][k]) for s in subj}
            lab_m[k] = prep(model[k], Nx, drop_first)
            lab_c[k] = [prep(p, Nx, drop_first) for p in chance_paths(1, k, rng, reps, chance_model)]
            continue
        pts = np.array([q for s in subj for p in H[s][k] for q in p[:Nx]])
        cen = meanshift(pts, bw)
        lab_h[k] = {s: tuple(prep(letters(p, cen, bw, False, 0), Nx, drop_first) for p in H[s][k]) for s in subj}
        lab_m[k] = prep(letters(model[k], cen, bw, assign == "within", NOMATCH_B), Nx, drop_first)
        if chance_model == "location":
            cp = chance_paths(exp, k, rng, reps)
            lab_c[k] = [prep(letters(p, cen, bw, assign == "within", NOMATCH_B), Nx, drop_first) for p in cp]
        else:                                    # random ordering of this image's clusters
            lab_c[k] = [prep(list(rng.permutation(len(cen)))[:Nx], Nx, drop_first) for _ in range(reps)]
    out = {}
    A = [lab_h[k][s][0] for s in subj for k in keys]; B = [lab_h[k][s][1] for s in subj for k in keys]
    out["Human-Within"] = np.nanmean(pair_scores(A, B, Nx).reshape(len(subj), len(keys)), 1)
    A, B, who = [], [], []
    for i, s in enumerate(subj):
        for t in subj:
            if t != s:
                for k in keys:
                    A.append(lab_h[k][s][0]); B.append(lab_h[k][t][0]); who.append(i)
    sc, who = pair_scores(A, B, Nx), np.array(who)
    out["Human-Between"] = np.array([np.nanmean(sc[who == i]) for i in range(len(subj))])
    A = [lab_h[k][s][0] for s in subj for k in keys]; B = [lab_m[k] for s in subj for k in keys]
    out["IVSN"] = np.nanmean(pair_scores(A, B, Nx).reshape(len(subj), len(keys)), 1)
    A = [lab_h[k][s][0] for s in subj for k in keys for _ in range(reps)]
    B = [c for s in subj for k in keys for c in lab_c[k]]
    out["Chance"] = np.nanmean(pair_scores(A, B, Nx).reshape(len(subj), -1), 1)
    return out
