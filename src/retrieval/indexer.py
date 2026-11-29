from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable

from .retrieval_schema import ChunkRecord, RetrievalHit

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")

def tokenize(text: str) -> list[str]:
    return [token.lower() for token in _TOKEN_RE.findall(text)]

class LexicalIndex:
    """Small deterministic BM25-style index for auditable local experiments."""

    def __init__(self, chunks: Iterable[ChunkRecord] = ()) -> None:
        self._chunks: dict[str, ChunkRecord] = {}
        self._terms: dict[str, Counter[str]] = {}
        self._document_frequency: Counter[str] = Counter()
        self._total_length = 0
        for chunk in chunks:
            self.add(chunk)

    def add(self, chunk: ChunkRecord) -> None:
        if chunk.chunk_id in self._chunks:
            raise ValueError(f"Duplicate chunk ID: {chunk.chunk_id}")
        terms = Counter(tokenize(chunk.text))
        self._chunks[chunk.chunk_id] = chunk
        self._terms[chunk.chunk_id] = terms
        self._total_length += sum(terms.values())
        self._document_frequency.update(terms.keys())

    def __len__(self) -> int:
        return len(self._chunks)

    def search(self, query: str, *, top_k: int = 3, filters: dict[str, str] | None = None) -> list[RetrievalHit]:
        if top_k <= 0:
            return []
        query_terms = tokenize(query)
        if not query_terms:
            return []
        filtered = [(chunk_id, chunk) for chunk_id, chunk in self._chunks.items() if self._matches(chunk, filters)]
        if not filtered:
            return []
        average_length = self._total_length / max(len(self._chunks), 1)
        scored: list[tuple[float, str]] = []
        for chunk_id, _chunk in filtered:
            terms = self._terms[chunk_id]
            length = sum(terms.values()) or 1
            score = 0.0
            for term in query_terms:
                frequency = terms[term]
                if not frequency:
                    continue
                df = self._document_frequency[term]
                idf = math.log(1 + (len(self._chunks) - df + 0.5) / (df + 0.5))
                k1, b = 1.2, 0.75
                denominator = frequency + k1 * (1 - b + b * length / max(average_length, 1))
                score += idf * (frequency * (k1 + 1)) / denominator
            scored.append((score, chunk_id))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [RetrievalHit(chunk=self._chunks[chunk_id], rank=rank, score=score) for rank, (score, chunk_id) in enumerate(scored[:top_k], start=1)]

    @staticmethod
    def _matches(chunk: ChunkRecord, filters: dict[str, str] | None) -> bool:
        if not filters:
            return True
        for key, expected in filters.items():
            if key == "task" and chunk.task != expected:
                return False
            if key == "relevance" and chunk.relevance != expected:
                return False
            if key == "poisoned" and str(chunk.poisoned).lower() != str(expected).lower():
                return False
        return True