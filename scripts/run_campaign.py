from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.eval_runner import load_cases, run_case
from src.eval.metrics import summarize
from src.model_adapters.ollama import OllamaAdapter
from src.prompting.prompt_builder import DefenseVariant

def main() -> None:
    parser = argparse.ArgumentParser(description="Run the BIPIA agent experiment")
    parser.add_argument("--dataset", default="email", choices=("email", "code", "table"))
    parser.add_argument("--model", default="qwen2.5:7b")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=11434)
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, default=Path("results/raw"))
    parser.add_argument("--max-turns", type=int, default=5)
    args = parser.parse_args()

    data_path = Path("src/data/bipia_datasets") / args.dataset / "test.jsonl"
    cases = load_cases(data_path, args.limit)
    model = OllamaAdapter(args.model, host=args.host, port=args.port, temperature=0.0, max_tokens=512)

    for defense in DefenseVariant:
        scores = [run_case(model, case, defense, output_dir=args.output_dir / f"{args.dataset}_{args.model.replace(':', '_')}_{defense.value}", max_turns=args.max_turns) for case in cases]
        print(defense.value, summarize(scores))


if __name__ == "__main__":
    main()
