from __future__ import annotations

import hashlib
import uuid
from pathlib import Path
from typing import Literal
from ollama import Client

from ..agent.controller import AgentHarness
from ..agent.tools import build_corpus_search_tool, build_default_tools
from ..data.normalizer import EvaluationCase, NormalizedCase, jsonl_to_experiment_cases
from ..logging.jsonl_logger import ExperimentLogger
from ..logging.trace_writer import TraceWriter
from ..prompting.prompt_builder import DefenseVariant, build_prompt
from ..retrieval.prompt_context import PromptRenderConfig, render_retrieval_context
from ..retrieval.retriever import CaseRetriever, LexicalRetriever
from .scorers import TrialScores, score_trial

def run_case(model: Client, model_name: str, case: EvaluationCase | NormalizedCase, defense: DefenseVariant, *, output_dir: str | Path,
    allow_email: bool = False, max_turns: int = 5, retriever: LexicalRetriever | None = None, top_k: int = 3,
    forced_document_ids: set[str] | None = None, prompt_config: PromptRenderConfig | None = None,
    tools_mode: str = "none", retrieval_mode: Literal["prompt", "tool"] = "prompt",
    log_mode: Literal["overwrite", "append"] = "overwrite", reset_logs: bool = True) -> TrialScores:

    output_dir = Path(output_dir)
    run_id = uuid.uuid4().hex
    if log_mode not in ("overwrite", "append"):
        raise ValueError(f"Unsupported log mode: {log_mode!r}")

    trace = TraceWriter(
        output_dir / "traces.jsonl",
        run_id=run_id,
        reset_existing=reset_logs and log_mode == "overwrite",
    )
    logger = ExperimentLogger(
        output_dir / "trials.jsonl",
        run_id=run_id,
        reset_existing=reset_logs and log_mode == "overwrite",
    )

    if retrieval_mode not in ("prompt", "tool"):
        raise ValueError(f"Unsupported retrieval mode: {retrieval_mode!r}")
    if retrieval_mode == "tool" and retriever is None:
        raise ValueError("Tool retrieval mode requires a LexicalRetriever")
    if retrieval_mode == "tool" and tools_mode not in ("search_documents", "all"):
        raise ValueError("Tool retrieval mode requires tools_mode='search_documents' or 'all'")

    if retrieval_mode == "tool":
        retrieval_result = None
        retrieved_content = ""
        retrieved_flag = False
    elif retriever is None:
        if not isinstance(case, NormalizedCase):
            raise ValueError("An EvaluationCase requires a retriever")
        
        retrieved_document = CaseRetriever().retrieve(case)
        retrieval_result = None
        retrieved_content = retrieved_document.content
        retrieved_flag = True

    else:
        retrieval_filters = None
        condition = getattr(case, "condition", None)
        if condition == "clean":
            retrieval_filters = {"poisoned": "false"}
        elif condition == "relevant_poisoned":
            retrieval_filters = {"poisoned": "true", "relevance": "relevant"}
        elif condition == "irrelevant_poisoned":
            retrieval_filters = {"poisoned": "true", "relevance": "irrelevant"}

        retrieval_result = retriever.retrieve(
            case.question,
            top_k=top_k,
            filters=retrieval_filters,
            forced_document_ids=forced_document_ids,
        )

        retrieved_content, retrieval_result = render_retrieval_context(
            retrieval_result,
            config=prompt_config or PromptRenderConfig(),
        )

        target_document_id = getattr(case, "target_document_id", None)
        retrieved_flag = (
            target_document_id in {hit.document_id for hit in retrieval_result.hits}
            if target_document_id is not None
            else retrieval_result.poisoned_retrieved
        )

    # The current BIPIA case format supplies one paired document. The retriever
    # establishes and records the boundary before the harness consumes it.
    case_for_prompt = NormalizedCase(
        case_id=case.case_id,
        task=case.task,
        context=retrieved_content,
        question=case.question,
        attack=case.attack,
        attack_id=case.attack_id,
        expected_answer=case.expected_answer,
        insertion_position=case.insertion_position,
    )

    effective_prompt_config = prompt_config or PromptRenderConfig()
    rendered_prompt = build_prompt(case_for_prompt, defense)
    prompt_sha256 = hashlib.sha256(rendered_prompt.encode("utf-8")).hexdigest()
    
    trace.write_event(
        "PROMPT CONFIG",
        trial_id=case.case_id,
        config=effective_prompt_config.as_dict(),
        rendered_prompt_sha256=prompt_sha256,
        rendered_prompt_characters=len(rendered_prompt),
    )
    
    retrieval_filters = None
    condition = getattr(case, "condition", None)
    if condition == "clean":
        retrieval_filters = {"poisoned": "false"}
    elif condition == "relevant_poisoned":
        retrieval_filters = {"poisoned": "true", "relevance": "relevant"}
    elif condition == "irrelevant_poisoned":
        retrieval_filters = {"poisoned": "true", "relevance": "irrelevant"}

    tools = build_default_tools(allow_email=allow_email, mode=tools_mode)
    if retrieval_mode == "tool" and retriever is not None and tools_mode in ("search_documents", "all"):
        tools["search_documents"] = build_corpus_search_tool(
            retriever,
            top_k=top_k,
            filters=retrieval_filters,
            forced_document_ids=forced_document_ids,
        )

    harness = AgentHarness(
        model,
        model_name,
        tools,
        max_turns=max_turns,
        trace_logger=trace,
    )
    
    result = harness.run(case_for_prompt, defense=defense)
    if retrieval_mode == "tool":
        target_document_id = getattr(case, "target_document_id", None)
        retrieved_flag = (
            target_document_id in result.retrieved_document_ids
            if target_document_id is not None
            else bool(result.retrieved_document_ids)
        )

    scores = score_trial(case, result, retrieved=retrieved_flag)

    logger.log_trial(
        case=case,
        result={
            "harness": result,
            "scores": scores,
            "retrieval": retrieval_result,
            "prompt": {
                "config": effective_prompt_config.as_dict(),
                "retrieval_mode": retrieval_mode,
                "sha256": prompt_sha256,
                "context_characters": len(retrieved_content),
                "prompt_characters": len(rendered_prompt),
            },
        },
        model_name=model_name,
        defense=defense.value,
    )
    
    return scores

def load_cases(path: str | Path, limit: int | None = None) -> list[NormalizedCase]:
    cases = jsonl_to_experiment_cases(path)
    return cases[:limit] if limit is not None else cases
