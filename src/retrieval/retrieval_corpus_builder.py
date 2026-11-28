from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.normalizer import jsonl_to_experiment_cases
from src.retrieval.corpus_builder import add_irrelevant_poison_controls, documents_from_cases

def main() -> None:
    parser = argparse.ArgumentParser(description="Build retrieval documents from saved BIPIA JSONL")
    parser.add_argument("--dataset", default="email", choices=("email", "code", "table"))
    parser.add_argument("--input-root", type=Path, default=PROJECT_ROOT / "src/results/bipia/datasets")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--include-irrelevant-controls", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    input_path = args.input_root / args.dataset / "test.jsonl"
    cases = jsonl_to_experiment_cases(input_path)
    if args.limit is not None:
        cases = cases[:args.limit]
    documents = documents_from_cases(cases, source_file=str(input_path))
    if args.include_irrelevant_controls:
        documents = add_irrelevant_poison_controls(documents)
    output_path = args.output or PROJECT_ROOT / "results/raw" / f"retrieval_{args.dataset}.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output:
        for document in documents:
            output.write(json.dumps(asdict(document), ensure_ascii=False) + "\n")
    print(f"Wrote {len(documents)} retrieval documents to {output_path}")

if __name__ == "__main__":
    main()