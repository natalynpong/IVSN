"""Run the one IVSN pipeline (ivsn_pipeline.py) on Experiments 1, 2 and 3 and write, or verify, its results:
  ../results/Array/IVSN_rank_pipeline.pkl                      {"rank", "order"}
  ../results/NaturalDesign/IVSN_{res,scanpath}_pipeline.pkl
  ../results/Waldo/IVSN_{res,scanpath}_paperconfig_caffe_nocentre.pkl  (the Exp 3 headline, unchanged)
Existing files are verified against the rerun, never overwritten. Needs the Caffe weights. Run from codes/.
"""
import ivsn_pipeline as U
import run_caffe as RC

if __name__ == "__main__":
    net = U.nets()
    RC.save_or_verify(U.exp1(net), "../results/Array/IVSN_rank_pipeline.pkl")
    res, paths = U.exp2(net)
    RC.save_or_verify(res, "../results/NaturalDesign/IVSN_res_pipeline.pkl")
    RC.save_or_verify(paths, "../results/NaturalDesign/IVSN_scanpath_pipeline.pkl")
    res, paths = U.exp3(net)
    RC.save_or_verify(res, "../results/Waldo/IVSN_res_paperconfig_caffe_nocentre.pkl")
    RC.save_or_verify(paths, "../results/Waldo/IVSN_scanpath_paperconfig_caffe_nocentre.pkl")
