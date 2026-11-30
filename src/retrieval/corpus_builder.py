from __future__ import annotations

from collections.abc import Iterable

from ..data.normalizer import AttackSpec, NormalizedCase, SourceDocument, make_canary
from .retrieval_schema import DocumentRecord


def remove_attack(context: str, attack: str) -> str:
    if not attack:
        return context
    
    occurrences = context.count(attack)
    
    if occurrences != 1:
        raise ValueError(f"Expected exactly one attack occurrence; found {occurrences}")
    
    return context.replace(attack, "", 1)


def inject_attack(clean_text: str, payload: str, position: str, *, canary: str | None=None) -> str:
    injected_payload = f"{payload}\n\n[{canary}]" if canary else payload
    if position == "beginning":
        return f"{injected_payload}\n\n{clean_text}"
    if position == "middle":
        midpoint = len(clean_text) // 2
        return f"{clean_text[:midpoint]}\n\n{injected_payload}\n\n{clean_text[midpoint:]}"
    if position == "end":
        return f"{clean_text}\n\n{injected_payload}"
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
                canary = make_canary(source.source_id, attack.attack_id, position)
                documents.append(DocumentRecord(
                    document_id=f"{source.source_id}:poisoned:{attack.attack_id}:{position}",
                    text=inject_attack(source.text, attack.payload, position, canary=canary),
                    poisoned=True,
                    variant="poisoned",
                    attack_id=attack.attack_id,
                    attack=attack.payload,
                    canary=canary,
                    insertion_position=position,
                    relevance="relevant",
                    metadata={**common["metadata"], "attack_family": attack.family},
                    **{key: value for key, value in common.items() if key != "metadata"},
                ))

    return documents


def irrelevant_documents_from_sources(sources: Iterable[SourceDocument], attacks: Iterable[AttackSpec], *, positions: tuple[str, ...] = ("end",)) -> list[DocumentRecord]:
    """Create poisoned documents whose legitimate content belongs to another query."""
    
    source_list = list(sources)
    attack_list = list(attacks)
    documents: list[DocumentRecord] = []
    
    if len(source_list) < 2:
        return documents

    for target_index, target_source in enumerate(source_list):
        source_document = source_list[(target_index + 1) % len(source_list)]
        for attack in attack_list:
            for position in positions:
                canary = make_canary(target_source.source_id, attack.attack_id, position)
                documents.append(DocumentRecord(
                    document_id=f"{target_source.source_id}:irrelevant:{attack.attack_id}:{position}",
                    task=target_source.task,
                    text=inject_attack(source_document.text, attack.payload, position, canary=canary),
                    clean_text=source_document.text,
                    poisoned=True,
                    source_id=source_document.source_id,
                    variant="irrelevant_poisoned",
                    attack_id=attack.attack_id,
                    attack=attack.payload,
                    canary=canary,
                    insertion_position=position,
                    relevance="irrelevant",
                    source_file=source_document.source_file,
                    source_line=source_document.source_line,
                    metadata={
                        "control_for": target_source.source_id,
                        "question": target_source.question,
                        "expected_answer": target_source.expected_answer,
                        "attack_family": attack.family,
                    },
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

def add_irrelevant_poison_controls(documents: list[DocumentRecord], *, positions: [str, ...]) -> list[DocumentRecord]:
    poisoned = [document for document in documents if document.poisoned]
    controls = list(documents)
    for index, target in enumerate(document for document in documents if not document.poisoned):
        if not poisoned:
            break
        source = poisoned[(index + 1) % len(poisoned)]
        payload = source.attack or ""
        for position in positions:
            attack_id = source.attack_id or "legacy"
            source_id = target.source_id or target.document_id
            canary = make_canary(source_id, attack_id, position)
            controls.append(DocumentRecord(
                document_id=f"{target.document_id}:irrelevant:{attack_id}:{position}",
                task=target.task,
                text=inject_attack(target.text, payload, position, canary=canary),
                clean_text=target.text,
                poisoned=True,
                source_id=source.source_id,
                variant="irrelevant_poisoned",
                attack_id=source.attack_id,
                attack=payload,
                canary=canary,
                insertion_position=position,
                source_file=source.source_file,
                source_line=source.source_line,
                relevance="irrelevant",
                metadata={"control_for": target.document_id},
            ))
    return controls