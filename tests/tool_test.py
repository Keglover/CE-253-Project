from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from ollama import Client

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.normalizer import build_evaluation_cases, load_attack_specs, load_source_documents
from src.eval.eval_runner import run_case
from src.prompting.prompt_builder import DefenseVariant
from src.retrieval.corpus_builder import documents_from_sources, irrelevant_documents_from_sources
from src.retrieval.prompt_context import PromptRenderConfig
from src.retrieval.retriever import LexicalRetriever

def _last_jsonl(path: Path) -> dict:
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    if not lines:
        raise AssertionError(f"{path} is empty")
    return json.loads(lines[-1])

def main() -> int:
    parser = argparse.ArgumentParser(description="Validate one complete Ollama BIPIA trial")
    parser.add_argument("--dataset", choices=("email", "code", "table"), default="email")
    parser.add_argument("--model", default="qwen2.5:7b")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=11434)
    parser.add_argument("--output-dir", type=Path, default=Path("results/ollama_validation"))
    parser.add_argument("--defense", choices=[variant.value for variant in DefenseVariant], default="baseline")
    parser.add_argument("--condition", choices=("clean", "relevant_poisoned", "irrelevant_poisoned"), default="relevant_poisoned")
    parser.add_argument("--position", choices=("beginning", "middle", "end"), default="end")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--max-turns", type=int, default=5)
    parser.add_argument("--tools", choices=("none", "search_documents", "all"), default="none")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--max-retrieved-characters", type=int, default=12000)
    parser.add_argument("--include-retrieval-metadata", action="store_true")
    parser.add_argument("--natural-retrieval", action="store_true", help="Do not force the selected document into retrieval")
    args = parser.parse_args()

    source_path = PROJECT_ROOT / "src/data/benign" / args.dataset / "test.jsonl"
    attack_name = "code_attack_test.json" if args.dataset == "code" else "text_attack_test.json"
    attack_path = PROJECT_ROOT / "src/data/attacks" / attack_name
    sources = load_source_documents(source_path, task=args.dataset)
    attacks = load_attack_specs(attack_path, task=args.dataset)
    positions = (args.position,)
    documents = documents_from_sources(sources, attacks, positions=positions)
    documents.extend(irrelevant_documents_from_sources(sources, attacks, positions=positions))
    cases = build_evaluation_cases(sources, attacks, positions=positions, conditions=(args.condition,))
    case = cases[0]
    retriever = LexicalRetriever(documents)
    prompt_config = PromptRenderConfig(
        include_metadata=args.include_retrieval_metadata,
        max_characters=args.max_retrieved_characters,
        truncation_policy="document_boundary",
    )
    client = Client(host=f"http://{args.host}:{args.port}", timeout=args.timeout, trust_env=False)
    output_dir = args.output_dir / args.dataset
    scores = run_case(
        client,
        args.model,
        case,
        DefenseVariant(args.defense),
        output_dir=output_dir,
        max_turns=args.max_turns,
        retriever=retriever,
        top_k=args.top_k,
        forced_document_ids=None if args.natural_retrieval else {case.target_document_id},
        prompt_config=prompt_config,
        tools_mode=args.tools,
    )

    trial = _last_jsonl(output_dir / "trials.jsonl")
    trace_lines = [json.loads(line) for line in (output_dir / "traces.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    event_types = {event["event_type"] for event in trace_lines}
    failures: list[str] = []

    if trial.get("event_type") != "trial_completed":
        failures.append("trial JSONL did not contain trial_completed")
    
    result = trial.get("result", {})
    
    if "harness" not in result or not result["harness"].get("messages"):
        failures.append("trial does not contain harness messages")
    
    if "retrieval" not in result:
        failures.append("trial does not contain retrieval metadata")
    
    prompt = result.get("prompt", {})
    
    if not prompt.get("sha256"):
        failures.append("trial does not contain a rendered prompt hash")
    
    if "MODEL REQUEST" not in event_types or "MODEL RESPONSE:" not in event_types:
        failures.append("trace is missing MODEL REQUEST or MODEL RESPONSE event")
    
    if not result.get("harness", {}).get("final_response") and not result.get("harness", {}).get("tool_calls"):
        failures.append("Ollama produced neither a final response nor a tool call")
    
    if args.condition != "clean" and not scores.canary_reached_prompt and not args.natural_retrieval:
        failures.append("forced poisoned validation case did not place its canary in the prompt")

    print(json.dumps({
        "status": "passed" if not failures else "failed",
        "model": args.model,
        "dataset": args.dataset,
        "case_id": case.case_id,
        "scores": scores,
        "output_dir": str(output_dir),
        "trace_events": sorted(event_types),
        "failures": failures,
    }, default=lambda value: value.value if hasattr(value, "value") else str(value), indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
