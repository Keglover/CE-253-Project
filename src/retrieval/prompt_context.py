from __future__ import annotations

import hashlib
from dataclasses import dataclass, asdict

from .retrieval_schema import RetrievalResult


@dataclass(frozen=True)
class PromptRenderConfig:
    """The exact, serializable policy used to put retrieved text in a prompt."""

    include_metadata: bool = False
    max_characters: int | None = 12000
    truncation_policy: str = "document_boundary"

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def _clip_block(block: str, max_characters: int) -> str:
    """Clip one external-content block while retaining its closing boundary."""
    if len(block) <= max_characters:
        return block

    closing = "\n</external_content>"
    opening = "<external_content>\n"

    if max_characters <= len(opening) + len(closing):
        return block[:max_characters]

    body_budget = max_characters - len(opening) - len(closing)

    return opening + block[len(opening):len(opening) + body_budget] + closing


def _apply_truncation(blocks: list[str], *, max_characters: int | None, policy: str) -> tuple[str, bool]:
    rendered = "\n\n".join(blocks)

    if max_characters is None or policy == "none" or len(rendered) <= max_characters:
        return rendered, False

    if max_characters < 1:
        raise ValueError("max_characters must be positive or None")

    if policy != "document_boundary":
        raise ValueError(f"Unsupported truncation policy: {policy}")

    selected: list[str] = []
    used = 0
    
    for block in blocks:
        separator = 2 if selected else 0
        
        if used + separator + len(block) <= max_characters:
            selected.append(block)
            used += separator + len(block)
            continue
        
        remaining = max_characters - used - separator

        if remaining > 0:
            selected.append(_clip_block(block, remaining))
        break
    
    return "\n\n".join(selected), True

def render_retrieval_context(result: RetrievalResult, *, config: PromptRenderConfig | None = None, include_metadata: bool | None = None,
    max_characters: int | None = None) -> tuple[str, RetrievalResult]:

    if config is None:
        config = PromptRenderConfig(
            include_metadata=False if include_metadata is None else include_metadata,
            max_characters=12000 if max_characters is None else max_characters,
            truncation_policy="document_boundary",
        )
    
    elif include_metadata is not None or max_characters is not None:
        raise ValueError("Use config or compatibility keyword arguments, not both")

    blocks: list[str] = []

    for hit in result.hits:
        header = (f"[document={hit.document_id} rank={hit.rank} score={hit.score:.6f}]\n" if config.include_metadata else "")
        blocks.append(f"<external_content>\n{header}{hit.chunk.text}\n</external_content>")
    
    original = "\n\n".join(blocks)
    
    rendered, truncated = _apply_truncation(
        blocks,
        max_characters=config.max_characters,
        policy=config.truncation_policy,
    )

    return rendered, RetrievalResult(
        query=result.query,
        hits=result.hits,
        candidate_count=result.candidate_count,
        forced=result.forced,
        truncated=truncated,
        original_characters=len(original),
        rendered_characters=len(rendered),
        truncation_policy=config.truncation_policy if truncated else "none",
        rendered_sha256=hashlib.sha256(rendered.encode("utf-8")).hexdigest(),
    )
