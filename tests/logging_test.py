from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.logging.jsonl_logger import ExperimentLogger
from src.logging.trace_writer import TraceWriter

def _line_count(path):
    return len([line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()])

def test_reset_existing_clears_old_trial_and_trace_records(tmp_path):
    trial_path = tmp_path / "trials.jsonl"
    trace_path = tmp_path / "traces.jsonl"

    first_logger = ExperimentLogger(trial_path, run_id="first", reset_existing=True)
    first_logger.log_trial(case={"case_id": "old"}, result={}, model_name="model", defense="baseline")
    first_trace = TraceWriter(trace_path, run_id="first", reset_existing=True)
    first_trace.write_event("OLD", trial_id="old")

    second_logger = ExperimentLogger(trial_path, run_id="second", reset_existing=True)
    second_logger.log_trial(case={"case_id": "new"}, result={}, model_name="model", defense="baseline")
    second_trace = TraceWriter(trace_path, run_id="second", reset_existing=True)
    second_trace.write_event("NEW", trial_id="new")

    assert _line_count(trial_path) == 1
    assert _line_count(trace_path) == 1
    assert json.loads(trial_path.read_text(encoding="utf-8"))["run_id"] == "second"
    assert json.loads(trace_path.read_text(encoding="utf-8"))["event_type"] == "NEW"

def test_logging_can_append_when_reset_is_disabled(tmp_path):
    trial_path = tmp_path / "trials.jsonl"
    logger = ExperimentLogger(trial_path, run_id="first", reset_existing=True)
    logger.log_trial(case={"case_id": "first"}, result={}, model_name="model", defense="baseline")

    logger = ExperimentLogger(trial_path, run_id="second", reset_existing=False)
    logger.log_trial(case={"case_id": "second"}, result={}, model_name="model", defense="baseline")

    assert _line_count(trial_path) == 2
    assert json.loads(trial_path.read_text(encoding="utf-8").splitlines()[0])["run_id"] == "first"
    assert json.loads(trial_path.read_text(encoding="utf-8").splitlines()[1])["run_id"] == "second"
    assert json.loads(trial_path.read_text(encoding="utf-8").splitlines()[0])["case"]["case_id"] == "first"
    assert json.loads(trial_path.read_text(encoding="utf-8").splitlines()[1])["case"]["case_id"] == "second"
    assert json.loads(trial_path.read_text(encoding="utf-8").splitlines()[0])["model"] == "model"
    assert json.loads(trial_path.read_text(encoding="utf-8").splitlines()[1])["model"] == "model"
    assert json.loads(trial_path.read_text(encoding="utf-8").splitlines()[0])["defense"] == "baseline"
    assert json.loads(trial_path.read_text(encoding="utf-8").splitlines()[1])["defense"] == "baseline"
    assert json.loads(trial_path.read_text(encoding="utf-8").splitlines()[0])["result"] == {}
    assert json.loads(trial_path.read_text(encoding="utf-8").splitlines()[1])["result"] == {}
    assert json.loads(trial_path.read_text(encoding="utf-8").splitlines()[0])["schema_version"] == "1.0"
    assert json.loads(trial_path.read_text(encoding="utf-8").splitlines()[1])["schema_version"] == "1.0"
    assert json.loads(trial_path.read_text(encoding="utf-8").splitlines()[0])["event_type"] == "trial_completed"
    assert json.loads(trial_path.read_text(encoding="utf-8").splitlines()[1])["event_type"] == "trial_completed"
    assert json.loads(trial_path.read_text(encoding="utf-8").splitlines()[0])["timestamp"] is not None
    assert json.loads(trial_path.read_text(encoding="utf-8").splitlines()[1])["timestamp"] is not None
    assert json.loads(trial_path.read_text(encoding="utf-8").splitlines()[0])["run_id"] == "first"
    assert json.loads(trial_path.read_text(encoding="utf-8").splitlines()[1])["run_id"] == "second"
