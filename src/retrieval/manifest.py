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

def deterministic_assignments(identifiers: Iterable[str], *, seed: int = 42, ratios: dict[str, float] | None = None, namespace: str = "item") -> dict[str, str]:
    """Assign a complete identifier set to disjoint splits deterministically.

    Sorting before assignment gives stable, non-overlapping partitions and also
    guarantees that each sufficiently large identifier set receives entries in
    every configured split.
    """

    ratios = ratios or {"train": 0.8, "validation": 0.1, "test": 0.1}

    if abs(sum(ratios.values()) - 1.0) > 1e-9:
        raise ValueError("Split ratios must sum to 1.0")
    
    unique_ids = sorted(set(identifiers))
    ordered_ids = sorted(
        unique_ids,
        key=lambda identifier: hashlib.sha256(
            f"{seed}:{namespace}:{identifier}".encode("utf-8")
        ).digest(),
    )

    counts = {name: int(len(ordered_ids) * ratio) for name, ratio in ratios.items()}
    remainder = len(ordered_ids) - sum(counts.values())

    for name in list(ratios)[:remainder]:
        counts[name] += 1

    assignments: dict[str, str] = {}
    offset = 0

    for name in ratios:
        for identifier in ordered_ids[offset:offset + counts[name]]:
            assignments[identifier] = name
        offset += counts[name]

    return assignments

def build_manifest(*, dataset: str, source_path: str | Path, attack_path: str | Path, sources: Iterable[SourceDocument],
    attacks: Iterable[AttackSpec], documents: Iterable[DocumentRecord], cases: Iterable[EvaluationCase], seed: int,
    positions: tuple[str, ...], conditions: tuple[str, ...], split_ratios: dict[str, float] | None = None) -> dict[str, Any]:

    split_ratios = split_ratios or {"train": 0.8, "validation": 0.1, "test": 0.1}
    source_list = list(sources)
    attack_list = list(attacks)
    document_list = list(documents)
    case_list = list(cases)

    source_splits = deterministic_assignments(
        (source.source_id for source in source_list),
        seed=seed,
        ratios=split_ratios,
        namespace="source",
    )
    
    attack_family_splits = deterministic_assignments(
        (attack.family for attack in attack_list),
        seed=seed,
        ratios=split_ratios,
        namespace="attack-family",
    )
    
    return {
        "manifest_version": MANIFEST_VERSION,
        "dataset": dataset,
        "seed": seed,
        "split_ratios": split_ratios,
        "leakage_policy": "source_and_attack_family_disjoint",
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
                "split": attack_family_splits[attack.family],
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
                "canary": document.canary,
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
                "canary": case.canary,
                "insertion_position": case.insertion_position,
                "source_split": source_splits[case.source_id],
                "attack_family": case.metadata.get("family"),
                "attack_split": (
                    attack_family_splits[case.metadata["family"]]
                    if case.metadata.get("family") is not None
                    else None
                ),
                "split": (
                    source_splits[case.source_id]
                    if case.metadata.get("family") is None
                    or source_splits[case.source_id] == attack_family_splits[case.metadata["family"]]
                    else "excluded_cross_split"
                ),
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
    attack_splits = {
        item["family"]: item["split"]
        for item in manifest.get("attacks", [])
    }
    return [
        case for case in cases
        if source_splits.get(case.source_id) == split
        and (
            case.metadata.get("family") is None
            or attack_splits.get(case.metadata.get("family")) == split
        )
    ]
