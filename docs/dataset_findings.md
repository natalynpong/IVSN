# Findings about the distributed dataset

Undocumented upstream, and established here.

**Subject selection.** The paper reports 15 subjects per experiment. The data holds 15, 16 and 17 files. The published set is those with an `_oracle` file: arrays 15 of 15, natural design 15 of 16 excluding `subj01-mm`, Waldo 15 of 17 excluding `subj01-mm` and `subj17-ni`. The rule was derived from the natural-design `valid_paths_zhiwei` folder and applied unchanged to the others.

**Trial ordering differs between files, including within the same `.mat`.** Array `scoremat` rows are in image order. Natural-design and Waldo `FixData` rows are in shuffled presentation order, mapped back through `naturaldesign_seq.mat` and `array_seq.mat`. Pairing them incorrectly gives 19 per cent agreement against 99.7 per cent when correct. Always test the ordering.

**Array slot geometry is not in `readgt.m`.** That script loads `../psy/exp.mat`, which is absent from the download. The six positions were recovered by template matching across all 300 arrays, with match scores at or above 0.978: 156×156 boxes in a 676×756 image, hexagon, clockwise from lower-left, with the slot index equal to `find(arraycate == targetcate)`.

**Infinite inhibition of return is the default, not an option.** `searchProcess` in `utils.py` writes zeros into the window around each fixation and nothing restores them.

**A find is decided by window overlap, not by the fixation pixel.** The window size therefore serves as both suppression radius and hit tolerance.

**The original MATLAB repository cannot produce Figure 3 on its own.** It computes attention maps only, with no winner-take-all, inhibition of return, fixation counting or target test.
