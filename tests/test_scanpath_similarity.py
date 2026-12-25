"""The binary scanpath similarity score (Supplementary Figure 6 reading): Needleman-Wunsch with match 1,
mismatch 0, gap 0, divided by the longer sequence."""
import numpy as np
import pytest

from conftest import needs_dataset


def _score(a, b):
    """Reference: longest common subsequence / longer length (= NW with match 1, mismatch 0, gap 0)."""
    L = np.zeros((len(a) + 1, len(b) + 1), int)
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            L[i, j] = L[i - 1, j - 1] + 1 if a[i - 1] == b[j - 1] else max(L[i - 1, j], L[i, j - 1])
    return L[-1, -1] / max(len(a), len(b))


@pytest.mark.parametrize("secondary, published", [("ABFDE", 0.75), ("ACDE", 0.75), ("FDBE", 0.50),
                                                  ("BCDAE", 0.75), ("DFBACE", 0.40)])
def test_supplementary_figure_6_examples_score_as_published_when_the_first_fixation_is_dropped(secondary, published):
    assert _score("ACBDE"[1:], secondary[1:]) == pytest.approx(published, abs=0.005)


@needs_dataset
def test_binary_score_is_lcs_over_the_longer_sequence():
    import scanpath_similarity as S
    rng = np.random.default_rng(0)
    A = [list(rng.integers(0, 6, rng.integers(1, 9))) for _ in range(300)]
    B = [list(rng.integers(0, 6, rng.integers(1, 9))) for _ in range(300)]
    V = S.pair_scores(A, B, 8)
    for k in range(300):
        for x in range(1, 9):
            if x <= min(len(A[k]), len(B[k])):
                assert V[k, x - 1] == pytest.approx(_score(A[k][:x], B[k][:x]))
            else:
                assert np.isnan(V[k, x - 1])       # images where either sequence is shorter than x are left out
