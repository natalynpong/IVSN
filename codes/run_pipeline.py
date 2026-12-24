"""Run ivsn_pipeline.py (configured per experiment from the original scripts) and write, or verify,
its results. Existing files are verified against the rerun, never overwritten. Needs the Caffe weights.
Run from codes/.
  python run_pipeline.py              full CONFIG, including the Lua's shared-buffer overwrite:
      ../results/Array/IVSN_rank_origcode_overwrite.pkl                        {"rank", "order"}
      ../results/NaturalDesign/IVSN_{res,scanpath}_origcode_jpeg_overwrite.pkl
      ../results/Waldo/IVSN_{res,scanpath}_origcode_jpeg_overwrite.pkl
    This reproduces the original code (and the authors' distributed maps to about 1e-6).
  python run_pipeline.py nooverwrite  overwrite=False, the method as described in the Methods:
      ../results/Array/IVSN_rank_origcode.pkl, ../results/{NaturalDesign,Waldo}/IVSN_{res,scanpath}_origcode_jpeg.pkl
  python run_pipeline.py nojpeg       overwrite=False and tile_jpeg=None: the *_origcode.pkl files (commit 0daf8e3)
The *_pipeline.pkl files (commit 2d7bb2e) came from an earlier version whose Torch7 emulation
interpolated when shrinking instead of area-averaging; they are kept for the record.
"""
import sys

import ivsn_pipeline as U
import run_caffe as RC

MODES = {(): ({}, "origcode_overwrite", "origcode_jpeg_overwrite"),
         ("nooverwrite",): ({"overwrite": False}, "origcode", "origcode_jpeg"),
         ("nojpeg",): ({"overwrite": False, "tile_jpeg": None}, "origcode", "origcode")}

if __name__ == "__main__":
    over, tag1, tag = MODES[tuple(sys.argv[1:])]
    net = U.nets()
    RC.save_or_verify(U.exp1(net, **{k: v for k, v in over.items() if k != "tile_jpeg"}), f"../results/Array/IVSN_rank_{tag1}.pkl")
    res, paths = U.exp2(net, **over)
    RC.save_or_verify(res, f"../results/NaturalDesign/IVSN_res_{tag}.pkl")
    RC.save_or_verify(paths, f"../results/NaturalDesign/IVSN_scanpath_{tag}.pkl")
    res, paths = U.exp3(net, **over)
    RC.save_or_verify(res, f"../results/Waldo/IVSN_res_{tag}.pkl")
    RC.save_or_verify(paths, f"../results/Waldo/IVSN_scanpath_{tag}.pkl")
