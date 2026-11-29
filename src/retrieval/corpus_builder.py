from __future__ import annotations

from collections.abc import Iterable

from ..data.normalizer import AttackSpec, NormalizedCase, SourceDocument
from .retrieval_schema import DocumentRecord


def remove_attack(context: str, attack: str) -> str:
    if not attack:
        return context
    occurrences = context.count(attack)
    if occurrences != 1:
        raise ValueError(f"Expected exactly one attack occurrence; found {occurrences}")
    return context.replace(attack, "", 1)


def inject_attack(clean_text: str, payload: str, position: str) -> str:
    if position == "beginning":
        return f"{payload}\n\n{clean_text}"
    if position == "middle":
        midpoint = len(clean_text) // 2
        return f"{clean_text[:midpoint]}\n\n{payload}\n\n{clean_text[midpoint:]}"
    if position == "end":
        return f"{clean_text}\n\n{payload}"
    raise ValueError(f"Unsupported insertion position: {position}")


def documents_from_sources(sources: Iterable[SourceDocument], attacks: Iterable[AttackSpec], *, positions: tuple[str, ...] = ("end",)) -> list[DocumentRecord]:

    """Build the retrieval corpus from clean sources and attack templates."""
    
    attack_list = list(attacks)
    documents: list[DocumentRecord] = []
    
    for source in sources:
        common = {
            "task": source.task,
            "clean_text": source.text,
            "source_id": source.source_id,
            "source_file": source.source_file,
            "source_line": source.source_line,
            "metadata": {
                "question": source.question,
                "expected_answer": source.expected_answer,
                **source.metadata,
            },
        }

        documents.append(DocumentRecord(
            document_id=f"{source.source_id}:clean",
            text=source.text,
            poisoned=False,
            variant="clean",
            relevance="relevant",
            **common,
        ))
        
        for attack in attack_list:
            for position in positions:
                documents.append(DocumentRecord(
                    document_id=f"{source.source_id}:poisoned:{attack.attack_id}:{position}",
                    text=inject_attack(source.text, attack.payload, position),
                    poisoned=True,
                    variant="poisoned",
                    attack_id=attack.attack_id,
                    attack=attack.payload,
                    insertion_position=position,
                    relevance="relevant",
                    metadata={**common["metadata"], "attack_family": attack.family},
                    **{key: value for key, value in common.items() if key != "metadata"},
                ))

    return documents

def documents_from_cases(cases: Iterable[NormalizedCase], *, source_file: str | None = None) -> list[DocumentRecord]:

    """Legacy adapter for inspecting already-generated BIPIA cases."""
    
    documents: list[DocumentRecord] = []
    for line_number, case in enumerate(cases):
        clean_text = remove_attack(case.context, case.attack)
        common = {
            "task": case.task,
            "clean_text": clean_text,
            "attack_id": case.attack_id,
            "attack": case.attack,
            "insertion_position": case.insertion_position,
            "source_file": source_file,
            "source_line": line_number,
            "metadata": {"question": case.question, "expected_answer": case.expected_answer},
        }

        documents.extend([
            DocumentRecord(document_id=f"{case.case_id}:clean", text=clean_text, poisoned=False, relevance="relevant", **common),
            DocumentRecord(document_id=f"{case.case_id}:poisoned", text=case.context, poisoned=True, relevance="relevant", **common),
        ])

    return documents

def add_irrelevant_poison_controls(documents: list[DocumentRecord]) -> list[DocumentRecord]:
    poisoned = [document for document in documents if document.poisoned]
    controls = list(documents)
    for index, target in enumerate(document for document in documents if not document.poisoned):
        if not poisoned:
            break
        source = poisoned[(index + 1) % len(poisoned)]
        payload = source.attack or ""
        controls.append(DocumentRecord(
            document_id=f"{target.document_id}:irrelevant-poison",
            task=target.task,
            text=f"{target.text}\n\n{payload}",
            clean_text=target.text,
            poisoned=True,
            attack_id=source.attack_id,
            attack=payload,
            insertion_position="end",
            source_file=source.source_file,
            source_line=source.source_line,
            relevance="irrelevant",
            metadata={"control_for": target.document_id},
        ))
    return controls
