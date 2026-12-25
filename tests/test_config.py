"""config.py: the values, and that the old module names are the same objects."""
import config

EXPECTED = {"ARR": "dataset/datasets/array/", "ND": "dataset/naturaldesign/", "WD": "dataset/datasets/waldo/",
            "IMG_W": 1280, "IMG_H": 1024,
            "CAFFE_URL": "https://drive.google.com/open?id=1AEJse0liaT8uJoLmImqhyJN2y2_6mDsJ"}


def test_config_values_are_as_documented():
    for k, v in EXPECTED.items():
        assert getattr(config, k) == v, k
    import os
    assert config.CAFFEMODEL == os.environ.get("CAFFE_VGG16", os.path.expanduser("~/fyp/reference/caffevgg16/VGG_ILSVRC_16_layers.caffemodel"))
    assert config.VSZS.endswith("/")


def test_old_module_names_are_aliases_of_config():
    import caffe_vgg
    import exp2_paper_config as P
    import ivsn_pipeline as U
    import run_caffe as RC
    assert P.ND is U.ND is config.ND and RC.ARR is config.ARR
    assert caffe_vgg.CAFFEMODEL is config.CAFFEMODEL and caffe_vgg.CAFFE_URL is config.CAFFE_URL
    assert (P.W, P.H, U.W, U.H) == (config.IMG_W, config.IMG_H, config.IMG_W, config.IMG_H)
