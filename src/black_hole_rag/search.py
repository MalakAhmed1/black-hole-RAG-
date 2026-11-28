import numpy as np
from rank_bm25 import BM25Okapi


def keywoard_search(query, chunks, k=3):
    tokenized_chunks = []
    for chunk in chunks:
        words = chunk.page_content.split()
        tokenized_chunks.append(words)
    query_tokenized = query.split()
    bm25 = BM25Okapi(tokenized_chunks)
    scores = bm25.get_scores(query_tokenized)

    top_indices = np.argsort(scores)[::-1][:k]
    result = [chunks[i] for i in top_indices]
    return result
