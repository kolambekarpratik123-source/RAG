"""Dense (ChromaDB), sparse (BM25), RRF fusion and cross-encoder reranking."""
from __future__ import annotations

import hashlib
import re
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal, Protocol

import chromadb
import numpy as np
from chromadb.config import Settings as ChromaSettings
from rank_bm25 import BM25Okapi

from core.config import Settings
from core.llm_providers import content_tokens
from rag_engine.ingestion import Chunk

Mode = Literal["dense", "hybrid", "hybrid_rerank"]
RRF_K = 60


class Embedder(Protocol):
    def documents(self, texts: list[str]) -> list[list[float]]: ...
    def query(self, text: str) -> list[float]: ...


class HashEmbedder:
    """Deterministic bag-of-words vectors. Needs no download; used by the tests."""

    dim = 512

    def _vector(self, text: str) -> list[float]:
        v = np.zeros(self.dim)
        for token in content_tokens(text):
            v[int.from_bytes(hashlib.md5(token.encode()).digest()[:4], "big") % self.dim] += 1.0
        norm = np.linalg.norm(v)
        return (v / norm if norm else v + 1.0 / np.sqrt(self.dim)).tolist()

    def documents(self, texts):
        return [self._vector(t) for t in texts]

    def query(self, text):
        return self._vector(text)


class BGEEmbedder:
    PREFIX = "Represent this sentence for searching relevant passages: "  # bge asks for this on queries

    def __init__(self, model: str):
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model, device="cpu")

    def documents(self, texts):
        return self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()

    def query(self, text):
        return self.documents([self.PREFIX + text])[0]


class OverlapReranker:
    """Offline stand-in for the cross-encoder: share of query words found in the passage."""

    def scores(self, query: str, texts: list[str]) -> list[float]:
        want = content_tokens(query)
        return [len(want & content_tokens(t)) / max(1, len(want)) for t in texts]


class CrossEncoderReranker:
    def __init__(self, model: str):
        self._name, self._model = model, None

    def scores(self, query, texts):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self._name, device="cpu")
        return [float(s) for s in self._model.predict([(query, t) for t in texts], show_progress_bar=False)]


def make_models(settings: Settings):
    if settings.embedding_backend == "hash":
        return HashEmbedder(), OverlapReranker()
    return BGEEmbedder(settings.embedding_model), CrossEncoderReranker(settings.reranker_model)


@dataclass
class Hit:
    id: str
    text: str
    doc_id: str
    doc_name: str
    page_number: int
    is_redacted: bool
    injection_flagged: bool
    dense_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Retrieval:
    hits: list[Hit] = field(default_factory=list)
    best_dense: float = 0.0  # over everything considered, before the cut to top-K


def rrf(rankings: list[list[str]], k: int = RRF_K) -> dict[str, float]:
    """RRF(d) = sum over rankings of 1 / (k + rank), with rank starting at 1."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return scores


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())


class HybridRetriever:
    def __init__(self, path: Path | None, embedder: Embedder, reranker):
        options = ChromaSettings(anonymized_telemetry=False, allow_reset=False)
        if path is None:
            self._client = chromadb.EphemeralClient(options)
        else:
            path.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(str(path), options)
        self.embedder, self.reranker = embedder, reranker
        self._bm25: dict[str, tuple[BM25Okapi, list[str]] | None] = {}
        self._lock = threading.RLock()

    def _collection(self, cid: str):
        return self._client.get_or_create_collection(
            f"c_{cid}", metadata={"hnsw:space": "cosine"}, embedding_function=None)

    def add(self, cid: str, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        vectors = self.embedder.documents([c.text for c in chunks])
        with self._lock:
            self._collection(cid).add(ids=[c.id for c in chunks], documents=[c.text for c in chunks],
                                      embeddings=vectors, metadatas=[c.metadata() for c in chunks])
            self._rebuild(cid)

    def delete_document(self, cid: str, doc_id: str) -> None:
        with self._lock:
            self._collection(cid).delete(where={"doc_id": doc_id})
            self._rebuild(cid)

    def delete_collection(self, cid: str) -> None:
        with self._lock:
            self._collection(cid)
            self._client.delete_collection(f"c_{cid}")
            self._bm25.pop(cid, None)

    def chunks(self, cid: str, doc_id: str | None = None) -> list[dict]:
        got = self._collection(cid).get(where={"doc_id": doc_id} if doc_id else None,
                                        include=["documents", "metadatas"])
        rows = [{"id": i, "text": t, **m} for i, t, m in zip(got["ids"], got["documents"], got["metadatas"])]
        return sorted(rows, key=lambda r: (r["doc_name"], r["chunk_index"]))

    def _rebuild(self, cid: str) -> None:
        rows = self.chunks(cid)
        # A never-empty token list keeps BM25Okapi valid for chunks with no words.
        self._bm25[cid] = (BM25Okapi([tokenize(r["text"]) or ["_"] for r in rows]),
                           [r["id"] for r in rows]) if rows else None

    def _dense(self, cid: str, vector: list[float], n: int) -> list[Hit]:
        coll = self._collection(cid)
        count = coll.count()
        if not count:
            return []
        got = coll.query(query_embeddings=[vector], n_results=min(n, count),
                         where={"collection_id": cid}, include=["documents", "metadatas", "distances"])
        return [self._hit(i, t, m, dense=1.0 - d) for i, t, m, d in zip(
            got["ids"][0], got["documents"][0], got["metadatas"][0], got["distances"][0])]

    @staticmethod
    def _hit(cid, text, meta, dense=None) -> Hit:
        return Hit(cid, text, meta["doc_id"], meta["doc_name"], meta["page_number"], meta["is_redacted"],
                   meta["injection_flagged"], dense_score=dense)

    def _sparse(self, cid: str, query: str, n: int) -> list[tuple[str, float]]:
        with self._lock:
            if cid not in self._bm25:
                self._rebuild(cid)
            index = self._bm25[cid]
        if index is None:
            return []
        bm25, ids = index
        words = set(tokenize(query))
        scores = bm25.get_scores(list(words))
        # BM25Okapi can score a genuine match at or below 0 in tiny corpora, so filter on overlap instead.
        ranked = [(ids[i], float(scores[i])) for i in np.argsort(-scores, kind="stable")
                  if words & bm25.doc_freqs[i].keys()]
        return ranked[:n]

    def search(self, cid: str, query: str, mode: Mode = "hybrid_rerank", k: int = 5) -> Retrieval:
        if mode not in ("dense", "hybrid", "hybrid_rerank"):
            raise ValueError(f"Unknown retrieval mode: {mode}")
        if k < 1:
            raise ValueError("k must be at least 1")
        vector = self.embedder.query(query)
        dense = self._dense(cid, vector, k if mode == "dense" else 2 * k)
        best = max((h.dense_score for h in dense), default=0.0)
        if mode == "dense":
            return Retrieval(dense, best)

        sparse = self._sparse(cid, query, 2 * k)
        hits = {h.id: h for h in dense}
        missing = [i for i, _ in sparse if i not in hits]
        if missing:
            got = self._collection(cid).get(ids=missing, include=["documents", "metadatas", "embeddings"])
            for i, t, m, e in zip(got["ids"], got["documents"], got["metadatas"], got["embeddings"]):
                cos = float(np.dot(vector, e) / (np.linalg.norm(vector) * np.linalg.norm(e) or 1.0))
                hits[i] = self._hit(i, t, m, dense=cos)
        for i, s in sparse:
            hits[i].bm25_score = s
        for i, s in rrf([[h.id for h in dense], [i for i, _ in sparse]]).items():
            hits[i].rrf_score = s
        fused = sorted(hits.values(), key=lambda h: (-h.rrf_score, h.id))
        if mode == "hybrid":
            return Retrieval(fused[:k], best)

        candidates = fused[:2 * k]
        if candidates:
            for h, s in zip(candidates, self.reranker.scores(query, [h.text for h in candidates])):
                h.rerank_score = s
            candidates.sort(key=lambda h: (-h.rerank_score, -h.rrf_score, h.id))
        return Retrieval(candidates[:k], best)
