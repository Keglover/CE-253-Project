from __future__ import annotations

from dataclasses import dataclass

from ..data.normalizer import NormalizedCase

@dataclass(frozen=True)
class RetrievedDocument:
    document_id: str
    content: str
    score: float

class CaseRetriever:
    """Deterministic retriever for the paired BIPIA case/document format.

    BIPIA already supplies the context document paired with each question. This
    adapter makes that retrieval boundary explicit so it can be logged and
    replaced later with a vector or lexical index without changing the harness.
    """

    def retrieve(self, case: NormalizedCase) -> RetrievedDocument:
        return RetrievedDocument(document_id=case.case_id, content=case.context, score=1.0)
