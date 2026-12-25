"""Constants that are global to this replication: dataset locations, the Exp 2-3 stimulus size and the
external resources. Nothing else.

What is NOT here, on purpose:
* Per-experiment model settings stay in ``ivsn_pipeline.CONFIG``, next to their file:line evidence from
  the authors' scripts (tile rows, padding, Torch7 resize, tile JPEG, colour, inhibition window,
  the shared-buffer overwrite), as do the tile and target sizes they go with.
* The superseded runs keep their own constants (``exp2_paper_config``: TILE, TGT, WIN, MAXFIX), so a
  change here cannot silently alter a run kept for the record.
* Local facts stay with the code that uses them: Experiment 1's array geometry (``run_caffe``: IMG_W,
  IMG_H, BOXES), the per-experiment sequence lengths of Figure 6 (``scanpath_similarity.N``), ScanMatch's
  screen (``scanpath_similarity.SM_XRES``, ``SM_YRES``).
* The notebooks hard-code their dataset paths, independently of this module (a deliberate choice: they
  are not edited to import it; see the README, "Not verified").

The old module names still work and are the same objects: ``exp2_paper_config.ND``,
``ivsn_pipeline.ND``, ``exp3_waldo.WD``, ``run_caffe.ARR``, ``caffe_vgg.CAFFEMODEL`` ...

Each constant states its unit and where the value comes from:

``data``    a fact about the distributed dataset (kreimanlab/VisualSearchZeroShot), read from its files.
``code``    taken from the authors' code or README.
``ours``    a choice made for this repository (a location on this machine; overridable).

Paths are relative to ``codes/``: every module and notebook runs from there.
"""
import os

# ----------------------------------------------------------------------
# Dataset (paths relative to codes/; see the README, "Download dataset")
# ----------------------------------------------------------------------
# Experiment 1, object arrays: stimuli/, target/, psy/. data.
ARR: str = "dataset/datasets/array/"

# Experiment 2, natural design: stimuli/, target/, gt/, psy/. data.
ND: str = "dataset/naturaldesign/"

# Experiment 3, Waldo: stimuli/, target/, gt/, mask/, psy/. data.
WD: str = "dataset/datasets/waldo/"

# Width and height of the Experiment 2 and 3 display frame, px: the frame of the fixation coordinates
# in the psy files. data: all 240 naturaldesign/stimuli files are 1280 x 1024; the 67 waldo/stimuli
# files keep their native sizes (mostly about 1457 x 931, up to 5698 x 3646) and are resized to this
# frame for display and for the model. (Experiment 1's arrays are 676 x 756: run_caffe.IMG_W/H.)
IMG_W: int = 1280
IMG_H: int = 1024

# ----------------------------------------------------------------------
# External resources (not in the repository)
# ----------------------------------------------------------------------
# The authors' Caffe VGG16 weights, 553,432,081 bytes. code: the download link is the one in the
# README of kreimanlab/VisualSearchZeroShot. ours: the default location; the CAFFE_VGG16 environment
# variable overrides it.
CAFFEMODEL: str = os.environ.get(
    "CAFFE_VGG16", os.path.expanduser("~/fyp/reference/caffevgg16/VGG_ILSVRC_16_layers.caffemodel"))
CAFFE_URL: str = "https://drive.google.com/open?id=1AEJse0liaT8uJoLmImqhyJN2y2_6mDsJ"

# A clone of kreimanlab/VisualSearchZeroShot, for the authors' distributed raw maps
# (choppednaturaldesign/, choppedwaldo/, results/result_30_31_{1,2}.mat). ours: the default location;
# the VSZS environment variable overrides it. Used only by the tests.
VSZS: str = os.path.expanduser(os.environ.get("VSZS", "~/fyp/VisualSearchZeroShot")) + "/"
