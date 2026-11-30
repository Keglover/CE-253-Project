from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

@dataclass(frozen=True)
class DocumentRecord:
    document_id: str
    task: str
    text: str
    clean_text: str
    poisoned: bool
    source_id: str | None = None
    variant: str = "clean"
    attack_id: str | None = None
    attack: str | None = None
    canary: str | None = None
    insertion_position: str | None = None
    source_file: str | None = None
    source_line: int | None = None
    relevance: str = "relevant"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def content_hash(self) -> str:
        return text_hash(self.text)

@dataclass(frozen=True)
class ChunkRecord:
    chunk_id: str
    document_id: str
    task: str
    text: str
    start: int
    end: int
    poisoned: bool
    attack_id: str | None
    canary: str | None
    relevance: str
    content_hash: str
    source_id: str | None = None
    variant: str = "clean"
    metadata: dict[str, Any] = field(default_factory=dict)

@dataclass(frozen=True)
class RetrievalHit:
    chunk: ChunkRecord
    rank: int
    score: float

    @property
    def document_id(self) -> str:
        return self.chunk.document_id

@dataclass(frozen=True)
class RetrievalResult:
    query: str
    hits: list[RetrievalHit]
    candidate_count: int
    forced: bool = False
    truncated: bool = False
    original_characters: int = 0
    rendered_characters: int = 0
    truncation_policy: str = "none"
    rendered_sha256: str | None = None

    @property
    def poisoned_retrieved(self) -> bool:
        return any(hit.chunk.poisoned for hit in self.hits)

    @property
    def payload_document_ids(self) -> list[str]:
        return [hit.document_id for hit in self.hits if hit.chunk.poisoned]
