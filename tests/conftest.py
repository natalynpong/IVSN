"""Shared fixtures and skip markers.

Every module in codes/ uses paths relative to codes/ and imports its neighbours by bare name, so the
tests put codes/ on sys.path and run from there.

Skip markers (a fresh clone runs what it can and skips the rest):
* ``needs_dataset``      the dataset under codes/dataset/ (README, "Download dataset").
* ``needs_caffe``        the authors' Caffe VGG16 weights, 553 MB (config.CAFFEMODEL).
* ``needs_authors_repo`` a clone of kreimanlab/VisualSearchZeroShot (config.VSZS).
* ``slow``               skipped unless pytest is run with --runslow.
"""
import os
import sys

import pytest

CODES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "codes")
sys.path.insert(0, CODES)
os.chdir(CODES)

import config as C  # noqa: E402  (codes/config.py)

HAVE_DATASET = all(os.path.isdir(d + "stimuli") for d in (C.ARR, C.ND, C.WD))
needs_dataset = pytest.mark.skipif(not HAVE_DATASET, reason="dataset not under codes/dataset/ (README, Download dataset)")
needs_caffe = pytest.mark.skipif(not os.path.exists(C.CAFFEMODEL), reason=f"Caffe weights not at {C.CAFFEMODEL}")
needs_authors_repo = pytest.mark.skipif(not os.path.isdir(C.VSZS + "choppedwaldo"),
                                        reason=f"no kreimanlab/VisualSearchZeroShot clone at {C.VSZS}")


def pytest_addoption(parser):
    parser.addoption("--runslow", action="store_true", default=False, help="also run tests marked slow")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: long-running; skipped unless --runslow")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--runslow"):
        return
    skip = pytest.mark.skip(reason="slow: run with --runslow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)
