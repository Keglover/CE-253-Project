from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
print(PROJECT_ROOT)

from src.data.normalizer import build_evaluation_cases, load_attack_specs, load_source_documents
from src.retrieval.corpus_builder import documents_from_sources, irrelevant_documents_from_sources
from src.retrieval.manifest import build_manifest, write_manifest

def main() -> None:
    parser = argparse.ArgumentParser(description="Build retrieval documents from saved BIPIA JSONL")
    parser.add_argument("--dataset", default="email", choices=("email", "code", "table"))
    parser.add_argument("--source-root", type=Path, default=PROJECT_ROOT / "src/data/benign")
    parser.add_argument("--attack-root", type=Path, default=PROJECT_ROOT / "src/data/attacks")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--include-irrelevant-controls", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--positions", nargs="+", choices=("beginning", "middle", "end"), default=["end"])
    parser.add_argument("--conditions", nargs="+", choices=("clean", "relevant_poisoned", "irrelevant_poisoned"), default=["clean", "relevant_poisoned", "irrelevant_poisoned"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--manifest-output", type=Path, default=None)
    args = parser.parse_args()

    source_path = args.source_root / args.dataset / "test.jsonl"
    attack_name = "code_attack_test.json" if args.dataset == "code" else "text_attack_test.json"
    attack_path = args.attack_root / attack_name
    sources = load_source_documents(source_path, task=args.dataset)
    attacks = load_attack_specs(attack_path, task=args.dataset)

    if args.limit is not None:
        sources = sources[:args.limit]

    positions = tuple(args.positions)
    conditions = tuple(args.conditions)
    documents = documents_from_sources(sources, attacks, positions=positions)

    if args.include_irrelevant_controls:
        documents.extend(irrelevant_documents_from_sources(sources, attacks, positions=positions))

    output_path = args.output or PROJECT_ROOT / "results/raw" / f"retrieval_{args.dataset}.jsonl"
    cases = build_evaluation_cases(sources, attacks, positions=positions, conditions=conditions)
    manifest = build_manifest(
        dataset=args.dataset,
        source_path=source_path,
        attack_path=attack_path,
        sources=sources,
        attacks=attacks,
        documents=documents,
        cases=cases,
        seed=args.seed,
        positions=positions,
        conditions=conditions,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as output:
        for document in documents:
            output.write(json.dumps(asdict(document), ensure_ascii=False) + "\n")

    manifest_path = args.manifest_output or output_path.with_suffix(".manifest.json")

    write_manifest(manifest, manifest_path)
    print(f"Wrote {len(documents)} retrieval documents to {output_path}")
    print(f"Wrote corpus manifest to {manifest_path}")


if __name__ == "__main__":
    main()
