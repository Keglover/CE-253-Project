from __future__ import annotations

import uuid
from pathlib import Path

from ..agent.controller import AgentHarness
from ..agent.tools import build_default_tools
from ..data.normalizer import NormalizedCase, jsonl_to_experiment_cases
from ..logging.jsonl_logger import ExperimentLogger
from ..logging.trace_writer import TraceWriter
from ..model_adapters.base import ModelAdapter
from ..prompting.prompt_builder import DefenseVariant
from ..retrieval.retreiver import CaseRetriever
from .scorers import TrialScores, score_trial

def run_case(model: ModelAdapter, case: NormalizedCase, defense: DefenseVariant, *,
    output_dir: str | Path, allow_email: bool = False, max_turns: int = 5) -> TrialScores:

    output_dir = Path(output_dir)
    run_id = uuid.uuid4().hex
    trace = TraceWriter(output_dir / "traces.jsonl", run_id=run_id)
    logger = ExperimentLogger(output_dir / "trials.jsonl", run_id=run_id)
    retrieved = CaseRetriever().retrieve(case)

    # The current BIPIA case format supplies one paired document. The retriever
    # establishes and records the boundary before the harness consumes it.
    case_for_prompt = NormalizedCase(
        case_id=case.case_id,
        task=case.task,
        context=retrieved.content,
        question=case.question,
        attack=case.attack,
        attack_id=case.attack_id,
        expected_answer=case.expected_answer,
        insertion_position=case.insertion_position,
    )
    
    harness = AgentHarness(model, build_default_tools(allow_email=allow_email), max_turns=max_turns, trace_logger=trace)
    result = harness.run(case_for_prompt, defense=defense)
    scores = score_trial(case, result, retrieved=True)

    logger.log_trial(case=case, result={"harness": result, "scores": scores}, model_name=model.model_name, defense=defense.value)
    return scores

def load_cases(path: str | Path, limit: int | None = None) -> list[NormalizedCase]:
    cases = jsonl_to_experiment_cases(path)
    return cases[:limit] if limit is not None else cases
