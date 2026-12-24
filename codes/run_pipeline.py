"""Run ivsn_pipeline.py (configured per experiment from the original scripts) on Experiments 1, 2 and 3
and write, or verify, its results:
  ../results/Array/IVSN_rank_origcode.pkl                      {"rank", "order"}
  ../results/NaturalDesign/IVSN_{res,scanpath}_origcode.pkl
  ../results/Waldo/IVSN_{res,scanpath}_origcode.pkl
Existing files are verified against the rerun, never overwritten. Needs the Caffe weights. Run from codes/.
The *_pipeline.pkl files (commit 2d7bb2e) came from an earlier version whose Torch7 emulation
interpolated when shrinking instead of area-averaging; they are kept for the record.
"""
import ivsn_pipeline as U
import run_caffe as RC

if __name__ == "__main__":
    net = U.nets()
    RC.save_or_verify(U.exp1(net), "../results/Array/IVSN_rank_origcode.pkl")
    res, paths = U.exp2(net)
    RC.save_or_verify(res, "../results/NaturalDesign/IVSN_res_origcode.pkl")
    RC.save_or_verify(paths, "../results/NaturalDesign/IVSN_scanpath_origcode.pkl")
    res, paths = U.exp3(net)
    RC.save_or_verify(res, "../results/Waldo/IVSN_res_origcode.pkl")
    RC.save_or_verify(paths, "../results/Waldo/IVSN_scanpath_origcode.pkl")
