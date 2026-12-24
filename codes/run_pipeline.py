"""Run ivsn_pipeline.py (configured per experiment from the original scripts) and write, or verify,
its results. Existing files are verified against the rerun, never overwritten. Needs the Caffe weights.
Run from codes/.
  ../results/Array/IVSN_rank_origcode.pkl                       {"rank", "order"}  (Exp 1 writes no tiles)
  ../results/NaturalDesign/IVSN_{res,scanpath}_origcode_jpeg.pkl  full CONFIG, tiles JPEG round-tripped
  ../results/Waldo/IVSN_{res,scanpath}_origcode_jpeg.pkl
  python run_pipeline.py nojpeg   ->  the *_origcode.pkl files (tile_jpeg=None; commit 0daf8e3)
The *_pipeline.pkl files (commit 2d7bb2e) came from an earlier version whose Torch7 emulation
interpolated when shrinking instead of area-averaging; they are kept for the record.
"""
import sys

import ivsn_pipeline as U
import run_caffe as RC

if __name__ == "__main__":
    net = U.nets()
    nojpeg = sys.argv[1:] == ["nojpeg"]
    over, tag = ({"tile_jpeg": None}, "origcode") if nojpeg else ({}, "origcode_jpeg")
    RC.save_or_verify(U.exp1(net), "../results/Array/IVSN_rank_origcode.pkl")
    res, paths = U.exp2(net, **over)
    RC.save_or_verify(res, f"../results/NaturalDesign/IVSN_res_{tag}.pkl")
    RC.save_or_verify(paths, f"../results/NaturalDesign/IVSN_scanpath_{tag}.pkl")
    res, paths = U.exp3(net, **over)
    RC.save_or_verify(res, f"../results/Waldo/IVSN_res_{tag}.pkl")
    RC.save_or_verify(paths, f"../results/Waldo/IVSN_scanpath_{tag}.pkl")
