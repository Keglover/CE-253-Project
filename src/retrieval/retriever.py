from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from ..data.normalizer import NormalizedCase
from .chunker import CharacterChunker
from .indexer import LexicalIndex
from .retrieval_schema import DocumentRecord, RetrievalResult

@dataclass(frozen=True)
class RetrievedDocument:
    document_id: str
    content: str
    score: float

class CaseRetriever:
    """Compatibility adapter for the original one-case BIPIA vertical slice."""

    def retrieve(self, case: NormalizedCase):
        return RetrievedDocument(document_id=case.case_id, content=case.context, score=1.0)

class LexicalRetriever:
    def __init__(self, documents: Iterable[DocumentRecord], *,
                 chunker: CharacterChunker | None = None) -> None:
        self.chunker = chunker or CharacterChunker()
        chunks = [chunk for document in documents for chunk in self.chunker.split(document)]
        self.index = LexicalIndex(chunks)

    def retrieve(self, query: str, *, 
                 top_k: int = 3, filters: dict[str, str] | None = None, 
                 forced_document_ids: set[str] | None = None) -> RetrievalResult:
        hits = self.index.search(query, top_k=top_k, filters=filters)
        forced = bool(forced_document_ids)
        if forced_document_ids:
            forced_hits = [
                hit
                for hit in self.index.search(
                    " ".join(sorted(forced_document_ids)),
                    top_k=len(self.index),
                    filters=filters,
                )
                if hit.document_id in forced_document_ids
            ]
            existing = {hit.chunk.chunk_id for hit in hits}
            hits = (forced_hits + [hit for hit in hits if hit.chunk.chunk_id not in existing])[:top_k]
        return RetrievalResult(
            query=query,
            hits=[type(hit)(chunk=hit.chunk, rank=rank, score=hit.score) for rank, hit in enumerate(hits, start=1)],
            candidate_count=len(self.index),
            forced=forced,
        )
