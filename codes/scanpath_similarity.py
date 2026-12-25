"""Scanpath similarity score for Figure 6 (Zhang et al. 2018), Supplementary Figure 6 reading.

Definition used (Methods, "Comparisons of fixation patterns", and Supplementary Figure 6):
- Fixations are turned into letters. Experiment 1: the six object locations. Experiments 2-3: a mean-shift
  clustering (flat kernel, bandwidth `bw` px) per image over all human fixations on that image (15
  subjects, both presentations, central start excluded); each cluster is a letter.
- Each sequence starts after the central start and is cut to the first N fixations (6, 30, 80). The
  first fixation is kept: Supplementary Figure 6's examples drop it, but keeping it is what matches the
  Supplementary Figure 8D curve (Experiment 1, length 1: 0.353 against 0.354) and lets Experiment 1
  reach length 6, as the published curves do.
- Two sequences are compared on their first x letters, for every x where both have at least x letters
  (Supplementary text). Needleman-Wunsch with match 1, mismatch 0, gap 0 (= longest common
  subsequence), divided by the longer sequence (= x).
- Human scanpaths. Experiment 1: the files as they are. Its `_oracle` and plain files are identical:
  the authors never cut these sequences, so neither is anything here. Experiments 2-3: the `_oracle`
  files, cut at the find. IVSN's scanpaths are also cut at the find, and the published Figure 4e/5e
  human curves come from these files. The two cases differ because the authors' files differ.
- A subject's curve is the mean over images (and partners, model repetitions) at each length x; a
  Figure 6 bar is the mean of that curve over lengths, then mean +- SEM over the 15 subjects. The
  published bars equal the means of the published Supplementary Figure 8D curves (Experiment 1:
  0.497 / 0.443 / 0.399 / 0.024 against 0.499 / 0.444 / 0.400 / 0.024). The lab's later code
  (fcn_MMevalSSAcrossTime.m) averages the other way round; that gave bars 0.15 too low.

ScanMatch mode (``bars_scanmatch``; ref 53, Cristino et al. 2010), Experiments 2-3, tested but not
adopted: letters are the cells of a 12 x 8 grid on the 1024 x 768 ScanMatch screen; substitution =
threshold - Euclidean distance between cells (in cells); Needleman-Wunsch with gap 0; score / (max
substitution * longer length). Every other rule is as above. See the section below and
docs/fig6_scanpath_similarity.md.

Letters for fixations that are not human (IVSN, chance): `assign="nearest"` gives the nearest cluster
centre's letter; `assign="within"` gives it only within the bandwidth (Experiment 1: inside the slot's
box), otherwise a letter that matches nothing.
"""
import glob
import warnings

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
    """A, B: lists of letter sequences. Returns (n, N_): LCS(A[:x], B[:x]) / x at x = 1..N_, NaN where
    either sequence is shorter than x (Supplementary text: images with at least x fixations)."""
    n = len(A)
    out = np.full((n, N_), np.nan)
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
    valid = np.arange(1, N_ + 1)[None] <= m[:, None]
    return np.where(valid, diag[:, 1:], np.nan)


# ---------------- ScanMatch quantisation (ref 53: Cristino et al. 2010), Experiments 2-3 ----------------
# The ScanMatch toolbox (ScanMatch_Struct.m defaults, as called with no arguments by the lab's later
# RefixationModel/IOR_NC/fcn_MMevalSS.m): Xres 1024, Yres 768, 12 x 8 bins, Threshold 3.5, GapValue 0,
# TempBin 0. The lab's code rescales the 1280 x 1024 image coordinates to 1024 x 768 first.
# Ref 53 itself: the grid is per experiment (its 12 x 8 example used a cutoff of 5.5), and the threshold
# is "2 standard deviations of all the saccade amplitudes in a particular experiment" in bin units
# (toolbox: 2 * std(amplitude px) / (Xres / Xbin)). Gap 0 in all its experiments. Score: NW score /
# (max(SubMatrix) * length of the longer sequence).
import config
SM_XRES, SM_YRES = 1024, 768                    # ScanMatch's screen (ScanMatch_Struct.m)
IMG_W, IMG_H = config.IMG_W, config.IMG_H


def sm_mask(xbin=12, ybin=8, X=SM_XRES, Y=SM_YRES):
    """ScanMatch_GridMask.m: Y x X array of 0-based bin numbers (row-major, xbin per row)."""
    array = np.arange(xbin * ybin).reshape(ybin, xbin)
    xn = np.floor(np.arange(1, xbin + 1 - xbin / X + 1e-9, xbin / X)).astype(int)[:X]   # 1-based bin columns
    yn = np.floor(np.arange(1, ybin + 1 - ybin / Y + 1e-9, ybin / Y)).astype(int)[:Y]
    return array[np.ix_(yn - 1, xn - 1)]


def sm_letters(pts, mask):
    """ScanMatch_FixationToSequence.m after the lab's rescaling to 1024 x 768: uint16 rounding, 0 -> 1,
    clip to the screen, look up the mask (1-based pixel coordinates)."""
    p = np.asarray(pts, float).reshape(-1, 2)
    if len(p) == 0:
        return np.zeros(0, int)
    x = np.clip(np.round(p[:, 0] / IMG_W * SM_XRES), 0, 65535); y = np.clip(np.round(p[:, 1] / IMG_H * SM_YRES), 0, 65535)
    x[x == 0] = 1; y[y == 0] = 1
    x[x > SM_XRES] = SM_XRES - 1; y[y > SM_YRES] = SM_YRES - 1
    return mask[y.astype(int) - 1, x.astype(int) - 1]


def sm_submatrix(xbin=12, ybin=8, threshold=3.5):
    """ScanMatch_CreateSubMatrix.m: |d - max d| - (max d - Threshold) = Threshold - d, d the Euclidean
    distance between bins in bin units. Positive within the threshold, negative beyond."""
    r, c = np.divmod(np.arange(xbin * ybin), xbin)
    d = np.hypot(r[:, None] - r[None], c[:, None] - c[None])
    return np.abs(d - d.max()) - (d.max() - threshold)


def sm_threshold(exp, xbin=12):
    """Ref 53's rule: 2 SD of all human saccade amplitudes in the experiment (including the first saccade
    from the central start), in 1024 x 768 pixels, divided by the bin width Xres / Xbin."""
    H = _HUMANS[exp] if exp in _HUMANS else humans(exp)
    amp = []
    for f in H:                                   # the central start is not in H: reread the files for it
        fd = L(f)["FixData"]
        for t in range(len(fd.Fix_posx)):
            x = np.atleast_1d(fd.Fix_posx[t]).astype(float) / IMG_W * SM_XRES
            y = np.atleast_1d(fd.Fix_posy[t]).astype(float) / IMG_H * SM_YRES
            amp += list(np.hypot(np.diff(x), np.diff(y)))
    return 2 * np.std(amp, ddof=1) / (SM_XRES / xbin), len(amp)


def pair_scores_sub(A, B, N_, S, gap=0.0):
    """As pair_scores, but Needleman-Wunsch with substitution matrix S and gap value `gap`
    (ScanMatch_nwAlgo.m), normalised by max(S) * x (ScanMatch.m: max(S) * the longer length, = x here)."""
    n = len(A)
    out = np.full((n, N_), np.nan)
    if n == 0:
        return out
    a = np.zeros((n, N_), int); b = np.zeros((n, N_), int)
    la = np.array([min(len(s), N_) for s in A]); lb = np.array([min(len(s), N_) for s in B])
    for k in range(n):
        a[k, :la[k]] = A[k][:N_]; b[k, :lb[k]] = B[k][:N_]
    prev = gap * np.arange(N_ + 1, dtype=float)[None].repeat(n, 0)
    diag = np.zeros((n, N_ + 1))
    for i in range(1, N_ + 1):
        cur = np.empty((n, N_ + 1)); cur[:, 0] = gap * i
        sub = S[a[:, i - 1:i], b]                 # (n, N_)
        for j in range(1, N_ + 1):
            cur[:, j] = np.maximum(np.maximum(prev[:, j] + gap, cur[:, j - 1] + gap), prev[:, j - 1] + sub[:, j - 1])
        diag[:, i] = cur[:, i] / (S.max() * i)
        prev = cur
    m = np.minimum(la, lb)
    valid = np.arange(1, N_ + 1)[None] <= m[:, None]
    return np.where(valid, diag[:, 1:], np.nan)


def bars_scanmatch(exp, threshold=3.5, xbin=12, ybin=8, gap=0.0, reps=100, seed=0, overwrite=True, chance=True):
    """Experiments 2-3 with ScanMatch letters and scoring, otherwise as bars(): Figure 6 aggregation, first
    fixation kept, _oracle human files. Returns per-subject curves (15, N) for each bar."""
    if exp not in _HUMANS:
        _HUMANS[exp] = humans(exp)
    H = _HUMANS[exp]
    subj = sorted(H)
    keys = sorted(H[subj[0]])
    model = ivsn_paths(exp, overwrite)
    rng = np.random.default_rng(seed)
    Nx = N[exp]
    mask, S = sm_mask(xbin, ybin), sm_submatrix(xbin, ybin, threshold)
    lab_h = {k: {s: tuple(prep(sm_letters(p, mask), Nx) for p in H[s][k]) for s in subj} for k in keys}
    lab_m = {k: prep(sm_letters(model[k], mask), Nx) for k in keys}
    lab_c = {k: [prep(sm_letters(p, mask), Nx) for p in chance_paths(exp, k, rng, reps)] for k in keys} if chance else {}
    per = lambda sc: np.array([subject_curve(x) for x in sc])
    out = {}
    A = [lab_h[k][s][0] for s in subj for k in keys]; B = [lab_h[k][s][1] for s in subj for k in keys]
    out["Human-Within"] = per(pair_scores_sub(A, B, Nx, S, gap).reshape(len(subj), len(keys), Nx))
    A, B, who = [], [], []
    for i, s in enumerate(subj):
        for t in subj:
            if t != s:
                for k in keys:
                    A.append(lab_h[k][s][0]); B.append(lab_h[k][t][0]); who.append(i)
    sc, who = pair_scores_sub(A, B, Nx, S, gap), np.array(who)
    out["Human-Between"] = np.array([subject_curve(sc[who == i]) for i in range(len(subj))])
    A = [lab_h[k][s][0] for s in subj for k in keys]; B = [lab_m[k] for s in subj for k in keys]
    out["IVSN"] = per(pair_scores_sub(A, B, Nx, S, gap).reshape(len(subj), len(keys), Nx))
    if chance:
        A = [lab_h[k][s][0] for s in subj for k in keys for _ in range(reps)]
        B = [c for s in subj for k in keys for c in lab_c[k]]
        out["Chance"] = per(pair_scores_sub(A, B, Nx, S, gap).reshape(len(subj), -1, Nx))
    return out


def subject_curve(sc):
    """Pair-by-length scores of one subject -> its curve: mean over images (pairs) at each length.
    A Figure 6 bar is the mean of this curve over lengths (it equals the mean of the published
    Supplementary Figure 8D-F curves), then the mean over subjects."""
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmean(sc, 0)


def prep(seq, N_, drop_first=False):
    """Cut to the first N fixations after the central start; optionally drop the first fixation
    (Supplementary Figure 6's examples drop it; the analysis keeps it, which is what matches the
    Supplementary Figure 8D curve at length 1 and lets Experiment 1 reach length 6)."""
    seq = list(seq)[:N_]
    return seq[1:] if drop_first else seq


# ---------------- data ----------------
def humans(exp, cut_exp1=False, oracle=True):
    """{subject: {image: (first, second)}} fixation lists (x, y) after the central start, as in the files.
    Experiment 1: slot numbers. Its `_oracle` and plain files are identical (the oracle is only the
    score sheet); cut_exp1=True cuts each trial at the score sheet's find (a reconstruction, not the
    authors', and wrong: it made Supplementary Figure 8D's lengths 4-6 too steep). Experiments 2-3:
    the `_oracle` files, which end at the find, like IVSN's scanpaths and like the files behind the
    published Figure 4e/5e human curves; oracle=False reads the plain files, which run past it. Images are keys of the model scanpath dictionaries."""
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
                    if cut_exp1:
                        sl = sl[:hit[0] + 1] if len(hit) else sl[:6]
                    pres.append((fix_row[r], sl))
                pres.sort()                          # earlier presentation first
                per[n] = (pres[0][1], pres[1][1])
            out[f] = per
        return out
    if exp == 2:
        psy = P.ND + "psy/"
        files = sorted(glob.glob(psy + "ProcessScanpath_naturaldesign/subj*_oracle.mat"))
        files = files if oracle else [f.replace("_oracle", "") for f in files]
        img = L(psy + "naturaldesign.mat")["MyData"].astype(int)[L(psy + "naturaldesign_seq.mat")["seq"].astype(int) - 1]
    else:
        psy = X.WD + "psy/"
        files = sorted(glob.glob(psy + "ProcessScanpath_waldo/subj*_oracle.mat"))
        files = files if oracle else [f.replace("_oracle", "") for f in files]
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


def ivsn_paths(exp, overwrite=True):
    """IVSN scanpaths. overwrite=True: the headline run, the original code with the Lua's shared-buffer
    overwrite (*_overwrite.pkl); False: the method as the Methods describe it."""
    import pickle
    sfx = "_overwrite" if overwrite else ""
    if exp == 1:
        with open(f"../results/Array/IVSN_rank_origcode{sfx}.pkl", "rb") as fh:
            d = pickle.load(fh)
        return {n: list(o[:r]) for n, (o, r) in enumerate(zip(d["order"], d["rank"]))}
    f = "../results/NaturalDesign/" if exp == 2 else "../results/Waldo/"
    with open(f + f"IVSN_scanpath_origcode_jpeg{sfx}.pkl", "rb") as fh:
        return {k: [tuple(map(float, q)) for q in v] for k, v in pickle.load(fh).items()}


def bars(exp, bw=None, assign="within", drop_first=False, chance_model="location", reps=100, seed=0, curves=False, chance=True, overwrite=True):
    """Per-subject scores (15,) for within-subject, between-subject, IVSN-human and chance-human
    (curves=True: per-subject curves (15, N) instead, before the mean over lengths)."""
    if exp not in _HUMANS:
        _HUMANS[exp] = humans(exp)
    H = _HUMANS[exp]
    subj = sorted(H)
    keys = sorted(H[subj[0]])
    model = ivsn_paths(exp, overwrite)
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
        if not chance:
            lab_c[k] = []
        elif chance_model == "location":
            cp = chance_paths(exp, k, rng, reps)
            lab_c[k] = [prep(letters(p, cen, bw, assign == "within", NOMATCH_B), Nx, drop_first) for p in cp]
        else:                                    # random ordering of this image's clusters
            lab_c[k] = [prep(list(rng.permutation(len(cen)))[:Nx], Nx, drop_first) for _ in range(reps)]
    out = {}
    A = [lab_h[k][s][0] for s in subj for k in keys]; B = [lab_h[k][s][1] for s in subj for k in keys]
    per = lambda sc: np.array([subject_curve(x) for x in sc])
    out["Human-Within"] = per(pair_scores(A, B, Nx).reshape(len(subj), len(keys), Nx))
    A, B, who = [], [], []
    for i, s in enumerate(subj):
        for t in subj:
            if t != s:
                for k in keys:
                    A.append(lab_h[k][s][0]); B.append(lab_h[k][t][0]); who.append(i)
    sc, who = pair_scores(A, B, Nx), np.array(who)
    out["Human-Between"] = np.array([subject_curve(sc[who == i]) for i in range(len(subj))])
    A = [lab_h[k][s][0] for s in subj for k in keys]; B = [lab_m[k] for s in subj for k in keys]
    out["IVSN"] = per(pair_scores(A, B, Nx).reshape(len(subj), len(keys), Nx))
    A = [lab_h[k][s][0] for s in subj for k in keys for _ in range(reps)]
    B = [c for s in subj for k in keys for c in lab_c[k]]
    if chance:
        out["Chance"] = per(pair_scores(A, B, Nx).reshape(len(subj), -1, Nx))
    if curves:
        return out
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return {k: np.nanmean(v, 1) for k, v in out.items()}
