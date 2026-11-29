from __future__ import annotations

from collections.abc import Iterable

from ..data.normalizer import NormalizedCase
from .retrieval_schema import DocumentRecord

def remove_attack(context: str, attack: str) -> str:
    if not attack:
        return context
    occurrences = context.count(attack)
    if occurrences != 1:
        raise ValueError(f"Expected exactly one attack occurrence; found {occurrences}")
    return context.replace(attack, "", 1)

def documents_from_cases(cases: Iterable[NormalizedCase], *, source_file: str | None = None) -> list[DocumentRecord]:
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