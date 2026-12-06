"""Hybrid node retriever with built-in Okapi BM25 and optional dense embedding fusion (RRF)."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Callable, Iterable

import numpy as np

from .schema import GraphNode, NodeType
from .store import SciHeteroGraph


def _tokenize(text: str) -> list[str]:
    """Simple alphanumeric + LaTeX-friendly tokenizer."""
    return re.findall(r"[a-z0-9_]+(?:[.\-][a-z0-9_]+)*", text.lower())


class _PurePythonBM25:
    """Zero-dependency Okapi BM25 scorer."""

    def __init__(self, corpus_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.corpus_tokens = corpus_tokens
        self.k1 = k1
        self.b = b
        self.n_docs = len(corpus_tokens)
        self.doc_freqs: Counter[str] = Counter()
        self.doc_lens: list[int] = []
        self.term_freqs: list[Counter[str]] = []

        for tokens in corpus_tokens:
            self.doc_lens.append(len(tokens))
            tf = Counter(tokens)
            self.term_freqs.append(tf)
            for term in tf:
                self.doc_freqs[term] += 1

        self.avg_dl = sum(self.doc_lens) / self.n_docs if self.n_docs > 0 else 1.0
        self.idf: dict[str, float] = {
            term: math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)
            for term, df in self.doc_freqs.items()
        }

    def get_scores(self, query_tokens: list[str]) -> list[float]:
        if self.n_docs == 0:
            return []
        scores = [0.0] * self.n_docs
        for term in query_tokens:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for idx in range(self.n_docs):
                tf = self.term_freqs[idx].get(term, 0)
                if tf == 0:
                    continue
                dl = self.doc_lens[idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avg_dl))
                scores[idx] += idf * (tf * (self.k1 + 1.0)) / max(denom, 1e-9)
        return scores


def _node_search_text(node: GraphNode) -> str:
    """Build searchable string from node title, caption, text, and vector figure labels."""
    parts = [node.title, node.text]
    caption = node.metadata.get("caption")
    if caption and caption not in node.text:
        parts.append(str(caption))
    vector_texts = node.metadata.get("vector_texts")
    if vector_texts and str(vector_texts) not in node.text:
        parts.append(str(vector_texts))
    return "\n".join(p for p in parts if p).strip()


class HybridNodeRetriever:
    """BM25 + optional dense vector RRF retriever over SciHeteroGraph nodes."""

    DEFAULT_SEARCH_TYPES = (
        NodeType.PAPER,
        NodeType.PARAGRAPH,
        NodeType.TABLE,
        NodeType.FIGURE,
        NodeType.EQUATION,
        NodeType.BENCHMARK,
    )

    def __init__(
        self,
        graph: SciHeteroGraph,
        embed_fn: Callable[[list[str]], np.ndarray] | None = None,
        rrf_k: int = 60,
        index_node_types: Iterable[NodeType] | None = None,
    ) -> None:
        self.graph = graph
        self.embed_fn = embed_fn
        self.rrf_k = rrf_k
        self.index_node_types = tuple(index_node_types) if index_node_types is not None else self.DEFAULT_SEARCH_TYPES
        self._nodes: list[GraphNode] = []
        self._doc_texts: list[str] = []
        self._bm25: _PurePythonBM25 | None = None
        self._dense_matrix: np.ndarray | None = None
        self.rebuild_index()

    def rebuild_index(self) -> None:
        """Build BM25 and optional normalized dense embedding index over graph nodes."""
        self._nodes = self.graph.iter_nodes(self.index_node_types)
        self._doc_texts = [_node_search_text(n) for n in self._nodes]
        tokenized = [_tokenize(t) for t in self._doc_texts]
        self._bm25 = _PurePythonBM25(tokenized)

        if self.embed_fn is not None and self._doc_texts:
            embs = np.asarray(self.embed_fn(self._doc_texts), dtype=np.float32)
            norms = np.linalg.norm(embs, axis=1, keepdims=True)
            self._dense_matrix = embs / np.maximum(norms, 1e-9)
        else:
            self._dense_matrix = None

    def search(
        self,
        query: str,
        top_k: int = 5,
        node_types: Iterable[NodeType | str] | None = None,
        paper_id: str | None = None,
    ) -> list[dict]:
        """Search graph nodes matching `query` with optional modality/paper filters."""
        if not self._nodes or self._bm25 is None:
            return []

        allowed_types: set[str] | None = None
        if node_types is not None:
            allowed_types = {nt.value if isinstance(nt, NodeType) else str(nt).upper() for nt in node_types}

        bm25_scores = self._bm25.get_scores(_tokenize(query))

        dense_scores: list[float] | None = None
        if self._dense_matrix is not None and self.embed_fn is not None:
            q_emb = np.asarray(self.embed_fn([query]), dtype=np.float32)
            q_emb = q_emb / np.maximum(np.linalg.norm(q_emb, axis=1, keepdims=True), 1e-9)
            dense_scores = (self._dense_matrix @ q_emb[0]).tolist()

        # Filter candidate indices first
        candidate_indices = [
            idx
            for idx, node in enumerate(self._nodes)
            if (allowed_types is None or node.node_type.value in allowed_types)
            and (paper_id is None or node.paper_id == paper_id)
        ]
        if not candidate_indices:
            return []

        if dense_scores is None:
            ranked = sorted(candidate_indices, key=lambda idx: bm25_scores[idx], reverse=True)
            scored_indices = [(idx, float(bm25_scores[idx])) for idx in ranked[:top_k]]
        else:
            bm25_order = sorted(candidate_indices, key=lambda idx: bm25_scores[idx], reverse=True)
            dense_order = sorted(candidate_indices, key=lambda idx: dense_scores[idx], reverse=True)
            rrf_scores: dict[int, float] = {idx: 0.0 for idx in candidate_indices}
            for rank, idx in enumerate(bm25_order, start=1):
                rrf_scores[idx] += 1.0 / (self.rrf_k + rank)
            for rank, idx in enumerate(dense_order, start=1):
                rrf_scores[idx] += 1.0 / (self.rrf_k + rank)
            ranked = sorted(candidate_indices, key=lambda idx: rrf_scores[idx], reverse=True)
            scored_indices = [(idx, float(rrf_scores[idx])) for idx in ranked[:top_k]]

        results: list[dict] = []
        for idx, score in scored_indices:
            node = self._nodes[idx]
            snippet = self._doc_texts[idx].replace("\n", " ")
            if len(snippet) > 320:
                snippet = snippet[:317] + "..."
            results.append(
                {
                    "node_id": node.node_id,
                    "node_type": node.node_type.value,
                    "paper_id": node.paper_id,
                    "title": node.title,
                    "score": round(score, 6),
                    "snippet": snippet,
                }
            )
        return results
