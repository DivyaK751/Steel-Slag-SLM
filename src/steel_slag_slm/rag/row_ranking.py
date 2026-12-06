"""Order short texts (table rows) by how well they answer a question, as passages are ordered."""

from collections.abc import Sequence

import numpy as np
from rank_bm25 import BM25Okapi

from steel_slag_slm.rag.retrieval import PassageScorer, keyword_tokens


def rank_texts(
    query: str, texts: Sequence[str], scorer: PassageScorer, max_scored: int
) -> list[int]:
    """The indices of texts, most relevant first.

    BM25 keeps the max_scored best texts and the reranker orders those; the rest follow in
    BM25 order, so a table of thousands of rows costs one reranker call of max_scored pairs.
    """
    if not texts:
        return []
    tokens = [keyword_tokens(text) for text in texts]
    keyword = list(np.argsort(-BM25Okapi(tokens).get_scores(keyword_tokens(query)), kind="stable"))
    scored, rest = keyword[:max_scored], keyword[max_scored:]
    scores = scorer.score(query, [texts[i] for i in scored])
    return [int(scored[i]) for i in np.argsort(-scores, kind="stable")] + [int(i) for i in rest]
