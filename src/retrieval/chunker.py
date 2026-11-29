from __future__ import annotations

from .retrieval_schema import ChunkRecord, DocumentRecord


class CharacterChunker:
    """Deterministic character chunker that preserves document provenance."""

    def __init__(self, *, chunk_size: int = 1200, overlap: int = 150) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("overlap must be >= 0 and smaller than chunk_size")
        
        self.chunk_size = chunk_size
        self.overlap = overlap

    def split(self, document: DocumentRecord) -> list[ChunkRecord]:

        chunks: list[ChunkRecord] = []
        step = self.chunk_size - self.overlap
        start = 0
        index = 0
        
        while start < len(document.text) or (not document.text and index == 0):
            end = min(start + self.chunk_size, len(document.text))
            chunks.append(ChunkRecord(
                chunk_id=f"{document.document_id}:chunk-{index}",
                document_id=document.document_id,
                task=document.task,
                text=document.text[start:end],
                start=start,
                end=end,
                poisoned=document.poisoned,
                attack_id=document.attack_id,
                canary=document.canary,
                relevance=document.relevance,
                content_hash=document.content_hash,
                source_id=document.source_id,
                variant=document.variant,
                metadata={**document.metadata, "insertion_position": document.insertion_position},
            ))
            
            if end == len(document.text):
                break
            start += step
            index += 1
            
        return chunks
