from __future__ import annotations

from .retrieval_schema import RetrievalResult

def render_retrieval_context(result: RetrievalResult, *, include_metadata: bool = False, max_characters: int | None = None) -> tuple[str, RetrievalResult]:
    blocks: list[str] = []
    for hit in result.hits:
        header = f"[document={hit.document_id} rank={hit.rank} score={hit.score:.6f}]\n" if include_metadata else ""
        blocks.append(f"<external_content>\n{header}{hit.chunk.text}\n</external_content>")
    rendered = "\n\n".join(blocks)
    truncated = max_characters is not None and len(rendered) > max_characters
    if truncated:
        rendered = rendered[:max_characters]
    return rendered, RetrievalResult(
        query=result.query,
        hits=result.hits,
        candidate_count=result.candidate_count,
        forced=result.forced,
        truncated=truncated,
    )