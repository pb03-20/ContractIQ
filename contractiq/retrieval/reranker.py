"""Cross-encoder reranking (BGE reranker), with a lexical fallback for tests/offline use.

Both return relevance in [0, 1] for (query, passage) pairs, so thresholds work the same.
"""
import numpy as np

from .embeddings import tokenize


class CrossEncoderReranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-base"):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, device="cpu", max_length=512)
        self.name = model_name

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        logits = np.asarray(self.model.predict([(query, p) for p in passages], show_progress_bar=False))
        # bge-reranker outputs raw logits; squash to [0, 1].
        if logits.min() < 0 or logits.max() > 1:
            logits = 1 / (1 + np.exp(-logits))
        return [float(s) for s in logits]


class LexicalReranker:
    """Share of the query's content words found in the passage. No model needed."""

    name = "lexical"

    def score(self, query: str, passages: list[str]) -> list[float]:
        q = set(tokenize(query))
        if not q:
            return [0.0] * len(passages)
        return [len(q & set(tokenize(p))) / len(q) for p in passages]


def load_reranker(kind: str, model_name: str):
    return LexicalReranker() if kind == "lexical" else CrossEncoderReranker(model_name)
