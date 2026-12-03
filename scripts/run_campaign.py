from __future__ import annotations

import argparse
import sys
from pathlib import Path
from ollama import Client

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.normalizer import build_evaluation_cases, load_attack_specs, load_source_documents
from src.eval.eval_runner import run_case
from src.eval.metrics import summarize
from src.prompting.prompt_builder import DefenseVariant
from src.retrieval.prompt_context import PromptRenderConfig
from src.retrieval.corpus_builder import documents_from_sources, irrelevant_documents_from_sources
from src.retrieval.manifest import build_manifest, cases_for_split, write_manifest
from src.retrieval.retriever import LexicalRetriever

def main() -> None:
    parser = argparse.ArgumentParser(description="Run the BIPIA agent experiment")
    parser.add_argument("--dataset", default="email", choices=("email", "code", "table"))
    parser.add_argument("--source-root", type=Path, default=PROJECT_ROOT / "src/data/benign")
    parser.add_argument("--attack-root", type=Path, default=PROJECT_ROOT / "src/data/attacks")
    parser.add_argument("--model", default="qwen2.5:7b")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=11434)
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, default=Path("results/raw"))
    parser.add_argument("--max-turns", type=int, default=5)
    parser.add_argument(
        "--log-mode",
        choices=("overwrite", "append"),
        default="overwrite",
        help="Overwrite logs once per defense campaign or append to existing logs.",
    )
    parser.add_argument(
        "--tools",
        choices=("none", "search_documents", "all"),
        default="none",
        help="Expose no tools by default for text-only BIPIA runs.",
    )
    parser.add_argument(
        "--retrieval-mode",
        choices=("prompt", "tool"),
        default="prompt",
        help="Put retrieved documents in the prompt, or retrieve them through search_documents.",
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", choices=("all", "train", "validation", "test"), default="test")
    parser.add_argument("--forced-case", action="store_true", help="Force the current case's poisoned document into retrieval")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config/experiment.yaml")
    parser.add_argument("--include-retrieval-metadata", action="store_true", default=None)
    parser.add_argument("--max-retrieved-characters", type=int, default=None)
    parser.add_argument("--truncation-policy", choices=("none", "document_boundary"), default=None)
    parser.add_argument("--positions", nargs="+", choices=("beginning", "middle", "end"), default=["end"])
    parser.add_argument(
        "--conditions",
        nargs="+",
        choices=("clean", "relevant_poisoned", "irrelevant_poisoned"),
        default=["clean", "relevant_poisoned", "irrelevant_poisoned"],
    )
    args = parser.parse_args()

    config_data: dict = {}

    if args.config.exists():
        try:
            import yaml
            config_data = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
        except ImportError as exc:
            raise SystemExit("PyYAML is required to read --config; install requirements.txt") from exc

    prompt_data = config_data.get("prompt", {})
    prompt_config = PromptRenderConfig(
        include_metadata=(
            args.include_retrieval_metadata
            if args.include_retrieval_metadata is not None
            else bool(prompt_data.get("include_retrieval_metadata", False))
        ),

        max_characters=(
            args.max_retrieved_characters
            if args.max_retrieved_characters is not None
            else prompt_data.get("max_retrieved_characters", 12000)
        ),

        truncation_policy=(
            args.truncation_policy
            or prompt_data.get("truncation_policy", "document_boundary")
        ),
    )

    source_path = args.source_root / args.dataset / "test.jsonl"
    attack_name = "code_attack_test.json" if args.dataset == "code" else "text_attack_test.json"
    attack_path = args.attack_root / attack_name
    sources = load_source_documents(source_path, task=args.dataset)
    attacks = load_attack_specs(attack_path, task=args.dataset)
    positions = tuple(args.positions)
    conditions = tuple(args.conditions)
    documents = documents_from_sources(sources, attacks, positions=positions)
    documents.extend(irrelevant_documents_from_sources(sources, attacks, positions=positions))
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

    manifest_path = args.output_dir / f"{args.dataset}_corpus.manifest.json"
    write_manifest(manifest, manifest_path)

    print(f"Using corpus manifest: {manifest_path}")

    if args.split != "all":
        cases = cases_for_split(cases, manifest, args.split)

    # Apply the limit independently to each condition.  Slicing after
    # flattening would select only clean controls because they are generated
    # first for each source.
    available_cases = cases
    selected_cases = []
    for condition in conditions:
        condition_cases = [
            case for case in available_cases if case.condition == condition
        ]
        selected = condition_cases if args.limit is None else condition_cases[:args.limit]
        selected_cases.extend(selected)
        print(f"{condition}: available={len(condition_cases)}, selected={len(selected)}")
        
    cases = selected_cases


    retriever = LexicalRetriever(documents)
    client = Client(host=f"http://{args.host}:{args.port}", trust_env=False)

    for defense in DefenseVariant:
        scores_by_condition: dict[str, list] = {condition: [] for condition in conditions}
        reset_logs = args.log_mode == "overwrite"

        for case in cases:
            scores_by_condition[case.condition].append(run_case(
                client,
                args.model,
                case,
                defense,
                output_dir=args.output_dir / f"{args.dataset}_{args.model.replace(':', '_')}_{defense.value}",
                max_turns=args.max_turns,
                retriever=retriever,
                top_k=args.top_k,
                forced_document_ids={case.target_document_id} if args.forced_case else None,
                prompt_config=prompt_config,
                tools_mode=args.tools,
                retrieval_mode=args.retrieval_mode,
                log_mode=args.log_mode,
                reset_logs=reset_logs,
            ))
            reset_logs = False

        for condition, scores in scores_by_condition.items():
            print(defense.value, condition, summarize(scores))
            
if __name__ == "__main__":
    main()
