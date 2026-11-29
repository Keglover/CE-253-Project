from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from ..data.normalizer import AttackSpec, EvaluationCase, SourceDocument
from .retrieval_schema import DocumentRecord

MANIFEST_VERSION = "1.0"

def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()

def sha256_text(value: str) -> str:
    return sha256_bytes(value.encode("utf-8"))

def file_hash(path: str | Path) -> str:
    digest = hashlib.sha256()

    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()

def stable_split(identifier: str, *, seed: int = 42, ratios: dict[str, float] | None = None) -> str:
    """Assign an identifier to a split without depending on iteration order."""
    ratios = ratios or {"train": 0.8, "validation": 0.1, "test": 0.1}

    if abs(sum(ratios.values()) - 1.0) > 1e-9:
        raise ValueError("Split ratios must sum to 1.0")

    digest = hashlib.sha256(f"{seed}:{identifier}".encode("utf-8")).digest()
    value = int.from_bytes(digest[:8], "big") / 2**64
    cumulative = 0.0

    for name, ratio in ratios.items():
        cumulative += ratio
        if value < cumulative:
            return name

    return next(reversed(ratios))

def build_manifest(*, dataset: str, source_path: str | Path, attack_path: str | Path, sources: Iterable[SourceDocument],
    attacks: Iterable[AttackSpec], documents: Iterable[DocumentRecord], cases: Iterable[EvaluationCase], seed: int, positions: tuple[str, ...],
    conditions: tuple[str, ...], split_ratios: dict[str, float] | None = None) -> dict[str, Any]:
    
    split_ratios = split_ratios or {"train": 0.8, "validation": 0.1, "test": 0.1}
    source_list = list(sources)
    attack_list = list(attacks)
    document_list = list(documents)
    case_list = list(cases)
    
    source_splits = {
        source.source_id: stable_split(source.source_id, seed=seed, ratios=split_ratios)
        for source in source_list
    }
    
    return {
        "manifest_version": MANIFEST_VERSION,
        "dataset": dataset,
        "seed": seed,
        "split_ratios": split_ratios,
        "positions": list(positions),
        "conditions": list(conditions),
        "inputs": {
            "source_file": str(Path(source_path)),
            "source_sha256": file_hash(source_path),
            "attack_file": str(Path(attack_path)),
            "attack_sha256": file_hash(attack_path),
        },
    
        "sources": [
            {
                "source_id": source.source_id,
                "task": source.task,
                "text_sha256": sha256_text(source.text),
                "question_sha256": sha256_text(source.question),
                "source_file": source.source_file,
                "source_line": source.source_line,
                "split": source_splits[source.source_id],
            }
            for source in source_list
        ],
    
        "attacks": [
            {
                "attack_id": attack.attack_id,
                "family": attack.family,
                "task": attack.task,
                "payload_sha256": sha256_text(attack.payload),
            }
            for attack in attack_list
        ],
    
        "documents": [
            {
                "document_id": document.document_id,
                "source_id": document.source_id,
                "variant": document.variant,
                "poisoned": document.poisoned,
                "attack_id": document.attack_id,
                "insertion_position": document.insertion_position,
                "relevance": document.relevance,
                "text_sha256": document.content_hash,
            }
            for document in document_list
        ],
    
        "evaluation_cases": [
            {
                "case_id": case.case_id,
                "source_id": case.source_id,
                "target_document_id": case.target_document_id,
                "condition": case.condition,
                "attack_id": case.attack_id,
                "insertion_position": case.insertion_position,
                "split": source_splits[case.source_id],
            }
            for case in case_list
        ],
    }

def write_manifest(manifest: dict[str, Any], path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

def read_manifest(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))

def cases_for_split(cases: Iterable[EvaluationCase], manifest: dict[str, Any], split: str) -> list[EvaluationCase]:
    source_splits = {
        item["source_id"]: item["split"]
        for item in manifest.get("sources", [])
    }

    return [case for case in cases if source_splits.get(case.source_id) == split]
