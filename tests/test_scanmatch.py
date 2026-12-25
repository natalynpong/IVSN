"""scanpath_similarity's ScanMatch quantisation and scoring against the ScanMatch toolbox (ref 53,
Cristino et al. 2010) as the lab's later code calls it: ScanMatch_GridMask.m, ScanMatch_CreateSubMatrix.m,
ScanMatch_nwAlgo.m and ScanMatch.m's normalisation."""
import numpy as np
import pytest

from conftest import needs_dataset

pytestmark = needs_dataset          # scanpath_similarity imports exp3_waldo, which lists the dataset at import


def _nw_transcribed(s1, s2, M, gap):
    """ScanMatch_nwAlgo.m, line by line for one pair, then ScanMatch.m: score / (max(M) * longer length)."""
    m, n = len(s1), len(s2)
    F = np.zeros((n + 1, m + 1)); F[1:, 0] = gap * np.arange(1, n + 1); F[0, 1:] = gap * np.arange(1, m + 1)
    for o in range(1, m + 1):
        for i in range(1, n + 1):
            F[i, o] = max(F[i - 1, o] + gap, F[i, o - 1] + gap, F[i - 1, o - 1] + M[s2[i - 1], s1[o - 1]])
    return F[n, m] / (M.max() * max(m, n))


def test_grid_mask_matches_the_toolbox_bin_sizes():
    import scanpath_similarity as S
    mask = S.sm_mask()
    assert mask.shape == (768, 1024)
    assert set(np.unique([(mask[0] == c).sum() for c in range(12)])) <= {85, 86}
    assert set(np.unique([(mask[:, 0] == 12 * r).sum() for r in range(8)])) == {96}
    assert (mask.min(), mask.max()) == (0, 95)


def test_substitution_matrix_is_threshold_minus_bin_distance():
    import scanpath_similarity as S
    M = S.sm_submatrix(threshold=3.5)
    assert M[0, 0] == 3.5
    assert M[0, 1] == M[0, 12] == 2.5                 # one bin right, one bin down
    assert M[0, 13] == pytest.approx(3.5 - np.sqrt(2))
    assert M[0, 95] == pytest.approx(3.5 - np.hypot(11, 7))    # opposite corners: negative


@pytest.mark.parametrize("threshold", [3.5, 6.0])
def test_vectorised_nw_equals_scanmatch_nwAlgo(threshold):
    import scanpath_similarity as S
    rng = np.random.default_rng(1)
    A = [list(rng.integers(0, 96, rng.integers(1, 15))) for _ in range(200)]
    B = [list(rng.integers(0, 96, rng.integers(1, 15))) for _ in range(200)]
    M = S.sm_submatrix(threshold=threshold)
    V = S.pair_scores_sub(A, B, 14, M)
    for k in range(200):
        for x in range(1, min(len(A[k]), len(B[k])) + 1):
            assert V[k, x - 1] == pytest.approx(_nw_transcribed(A[k][:x], B[k][:x], M, 0.0), abs=1e-12)


def test_scanmatch_score_never_falls_below_zero_with_gap_zero():
    import scanpath_similarity as S
    rng = np.random.default_rng(2)
    A = [list(rng.integers(0, 96, 10)) for _ in range(500)]; B = [list(rng.integers(0, 96, 10)) for _ in range(500)]
    assert np.nanmin(S.pair_scores_sub(A, B, 10, S.sm_submatrix(threshold=3.5))) >= 0
