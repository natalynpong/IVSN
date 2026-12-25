"""The committed results against the published figures, and reproducibility of the committed IVSN runs.

Headline = the original code, with the Lua's shared-buffer overwrite (*_overwrite.pkl). The same numbers
are in the README's side-by-side table."""
import glob
import pickle

import numpy as np
import pytest
from scipy.io import loadmat

from conftest import needs_caffe, needs_dataset

R = "../results/"
L = lambda f: pickle.load(open(f, "rb"))
cum = lambda r, n: np.array([(np.asarray(r) <= k).mean() for k in range(1, n + 1)])


def test_overwrite_run_matches_figure_3e_within_0p007_and_the_published_mean():
    r = np.array(L(R + "Array/IVSN_rank_origcode_overwrite.pkl")["rank"])
    assert np.abs(cum(r, 6) - [0.32, 0.52, 0.67, 0.80, 0.89, 1.00]).max() <= 0.0075
    assert (round(r.mean(), 2), round(r.std(ddof=1), 2)) == (2.80, 1.71)


def test_overwrite_run_matches_figure_4e_within_0p026_and_the_published_mean():
    import exp2_paper_config as P
    import fig4e_digitised as D
    r = np.array(L(R + "NaturalDesign/IVSN_res_origcode_jpeg_overwrite.pkl"))
    assert np.abs(cum(r, 30) - D.ivsn).max() <= 0.0265
    f = r[r < P.MAXFIX]
    assert abs(f.mean() - 8.3) < 0.1 and abs(f.std(ddof=1) - 7.5) < 0.1
    assert r[43] == 3                                       # Figure 4b: image 44, "3 fixations"


@needs_dataset
def test_overwrite_run_matches_figure_5e_within_0p026_and_the_published_mean():
    import exp3_waldo as X
    import fig5e_digitised as D
    w = L(R + "Waldo/IVSN_res_origcode_jpeg_overwrite.pkl")
    k = np.array([w[n] for n in X.NAMES])
    assert np.abs(cum(k, 80) - D.ivsn).max() <= 0.0265
    f = k[k <= 80]
    assert abs(f.mean() - 29.0) < 0.1 and abs(f.std(ddof=1) - 21.6) < 0.1
    assert w["cropped_2_5.jpg"] == 9                        # Figure 5a: "9 fixations"


@needs_dataset
def test_human_4e_curve_within_0p009_of_published():
    import config
    import fig4e_digitised as D
    files = sorted(glob.glob(config.ND + "psy/ProcessScanpath_naturaldesign/subj*_oracle.mat"))
    assert len(files) == 15
    c = []
    for f in files:      # MMScanpathPreprocess_subj01.m line 158: cumsum(nanmean(TargetFound(:,2:end)))
        tf = np.asarray(loadmat(f, squeeze_me=True, struct_as_record=False)["FixData"].TargetFound, float)
        c.append(np.cumsum(np.nanmean(tf[:, 1:], axis=0)))
    n = max(len(x) for x in c)
    human = np.array([np.pad(x, (0, n - len(x)), mode="edge") for x in c])[:, :30].mean(0)
    assert np.abs(np.array([human[x - 1] for x in D.fx]) - D.humans).max() <= 0.0095


@needs_dataset
def test_exp3_dataset_name_is_an_alias_of_config():
    import config
    import exp3_waldo as X
    assert X.WD is config.WD and (X.W, X.H) == (config.IMG_W, config.IMG_H)


@pytest.mark.slow
@needs_dataset
@needs_caffe
def test_pipeline_without_overwrite_reproduces_committed_results():
    """About 15 minutes: python -m pytest tests --runslow -k reproduces_committed"""
    import ivsn_pipeline as U
    net = U.nets()
    assert U.exp1(net, overwrite=False) == L(R + "Array/IVSN_rank_origcode.pkl")
    res, paths = U.exp2(net, overwrite=False)
    assert res == L(R + "NaturalDesign/IVSN_res_origcode_jpeg.pkl") and paths == L(R + "NaturalDesign/IVSN_scanpath_origcode_jpeg.pkl")
    res, paths = U.exp3(net, overwrite=False)
    assert res == L(R + "Waldo/IVSN_res_origcode_jpeg.pkl") and paths == L(R + "Waldo/IVSN_scanpath_origcode_jpeg.pkl")
