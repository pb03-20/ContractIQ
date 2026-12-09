"""Hybrid clause index: BM25 (keywords) + FAISS over BGE embeddings (meaning), fused with RRF."""
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from .embeddings import tokenize

RRF_K = 60  # standard reciprocal-rank-fusion constant


@dataclass
class Candidate:
    clause_id: str
    text: str
    contract_id: str
    rrf: float = 0.0
    bm25_rank: int | None = None
    dense_rank: int | None = None
    rerank_score: float | None = None
    extra: dict = field(default_factory=dict)


class HybridIndex:
    def __init__(self, embedder, index_dir: Path | None = None):
        self.embedder = embedder
        self.index_dir = Path(index_dir) if index_dir else None
        self.ids: list[str] = []
        self.texts: list[str] = []
        self.contracts: list[str] = []
        self.vectors = np.zeros((0, embedder.dim), dtype=np.float32)
        self._bm25: BM25Okapi | None = None
        self._faiss = None

    # ---------- building ----------
    def add(self, ids: list[str], texts: list[str], contract_ids: list[str]) -> None:
        if not ids:
            return
        vectors = self.embedder.encode(texts)
        self.ids += ids
        self.texts += texts
        self.contracts += contract_ids
        self.vectors = np.vstack([self.vectors, vectors]).astype(np.float32)
        self._rebuild()
        self.save()

    def _rebuild(self) -> None:
        self._bm25 = BM25Okapi([tokenize(t) or ["_"] for t in self.texts]) if self.texts else None
        try:
            import faiss

            self._faiss = faiss.IndexFlatIP(self.embedder.dim)  # cosine: vectors are normalized
            if len(self.vectors):
                self._faiss.add(self.vectors)
        except ImportError:  # numpy fallback keeps tests light
            self._faiss = None

    # ---------- persistence ----------
    def save(self) -> None:
        if not self.index_dir:
            return
        self.index_dir.mkdir(parents=True, exist_ok=True)
        np.save(self.index_dir / "vectors.npy", self.vectors)
        meta = {"embedder": self.embedder.name, "ids": self.ids, "texts": self.texts, "contracts": self.contracts}
        (self.index_dir / "meta.json").write_text(json.dumps(meta))

    def load(self) -> bool:
        meta_path = self.index_dir / "meta.json" if self.index_dir else None
        if not meta_path or not meta_path.exists():
            return False
        meta = json.loads(meta_path.read_text())
        if meta["embedder"] != self.embedder.name:
            raise RuntimeError(f"Index was built with {meta['embedder']}, not {self.embedder.name}; re-index.")
        self.ids, self.texts, self.contracts = meta["ids"], meta["texts"], meta["contracts"]
        self.vectors = np.load(self.index_dir / "vectors.npy")
        self._rebuild()
        return True

    # ---------- search ----------
    def _allowed(self, contract_ids: list[str] | None) -> np.ndarray:
        if not contract_ids:
            return np.ones(len(self.ids), dtype=bool)
        wanted = set(contract_ids)
        return np.array([c in wanted for c in self.contracts], dtype=bool)

    def bm25(self, query: str, k: int, allowed: np.ndarray) -> list[int]:
        if self._bm25 is None:
            return []
        scores = np.where(allowed, self._bm25.get_scores(tokenize(query) or ["_"]), -np.inf)
        order = np.argsort(-scores)[:k]
        return [int(i) for i in order if np.isfinite(scores[i]) and scores[i] > 0]

    def dense(self, query: str, k: int, allowed: np.ndarray) -> list[int]:
        if not self.ids:
            return []
        q = self.embedder.encode([query], is_query=True)
        if self._faiss is not None and allowed.all():
            _, idx = self._faiss.search(q, min(k, len(self.ids)))
            return [int(i) for i in idx[0] if i >= 0]
        scores = np.where(allowed, self.vectors @ q[0], -np.inf)
        return [int(i) for i in np.argsort(-scores)[:k] if np.isfinite(scores[i])]

    def search(self, query: str, bm25_k: int = 20, dense_k: int = 20, contract_ids: list[str] | None = None) -> list[Candidate]:
        allowed = self._allowed(contract_ids)
        fused: dict[int, Candidate] = {}
        for rank, i in enumerate(self.bm25(query, bm25_k, allowed), start=1):
            c = fused.setdefault(i, Candidate(self.ids[i], self.texts[i], self.contracts[i]))
            c.bm25_rank, c.rrf = rank, c.rrf + 1 / (RRF_K + rank)
        for rank, i in enumerate(self.dense(query, dense_k, allowed), start=1):
            c = fused.setdefault(i, Candidate(self.ids[i], self.texts[i], self.contracts[i]))
            c.dense_rank, c.rrf = rank, c.rrf + 1 / (RRF_K + rank)
        return sorted(fused.values(), key=lambda c: -c.rrf)
