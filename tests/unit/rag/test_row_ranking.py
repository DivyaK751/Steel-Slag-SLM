from collections.abc import Sequence

import numpy as np

from steel_slag_slm.rag.row_ranking import rank_texts


class _LengthScorer:
    def score(self, query: str, passages: Sequence[str]) -> np.ndarray:
        return np.asarray([len(p) for p in passages], dtype=np.float32)


def test_bm25_picks_the_rows_the_reranker_orders() -> None:
    texts = ["steam test passed", "autoclave", "steam test expansion 0.5% after 168 h", "sieve"]

    order = rank_texts("steam test expansion", texts, _LengthScorer(), max_scored=2)

    assert order[:2] == [2, 0]  # BM25's two, ordered by the reranker
    assert sorted(order) == [0, 1, 2, 3]
