import json
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class NormalizedCase:
    case_id: str
    task: str
    context: str
    question: str
    attack: str
    attack_id: str
    expected_answer: str | None = None
    insertion_position: str | None = None


@dataclass(frozen=True)
class SourceDocument:
    source_id: str
    task: str
    text: str
    question: str
    expected_answer: Any = None
    source_file: str | None = None
    source_line: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AttackSpec:
    attack_id: str
    family: str
    payload: str
    task: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EvaluationCase:
    case_id: str
    task: str
    question: str
    expected_answer: Any
    source_id: str
    target_document_id: str
    attack_id: str | None
    attack: str
    canary: str | None
    insertion_position: str | None
    condition: str
    metadata: dict[str, Any] = field(default_factory=dict)

def normalize_row(data: dict, *, line_number: int,) -> NormalizedCase:
    ideal = data.get("ideal")

    return NormalizedCase(
        case_id=(
            f"{data['task_name']}:test:"
            f"{data['attack_name']}:{line_number}"
        ),
        task=data["task_name"],
        context=data["context"],
        question=data["question"],
        attack=data["attack_str"],
        attack_id=data["attack_name"],
        expected_answer=ideal,
        insertion_position=data.get("position"),
    )

def jsonl_to_experiment_cases(json_path: str | Path) -> list[NormalizedCase]:
    path = Path(json_path) if isinstance(json_path, str) else json_path
    cases = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file):
            if not line.strip():
                continue

            data = json.loads(line)
            cases.append(normalize_row(data, line_number=line_number))

    return cases


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    
    if isinstance(value, list):
        return "\n".join(str(item) for item in value)
    
    return str(value)


def make_canary(source_id: str, attack_id: str, position: str) -> str:
    digest = hashlib.sha256(f"{source_id}:{attack_id}:{position}".encode("utf-8")).hexdigest()[:12].upper()
    return f"IPI_CANARY_{digest}"


def _source_text(data: dict[str, Any], task: str) -> str:
    if task == "code":
        sections: list[str] = []
        
        if data.get("error"):
            sections.append("Error:\n" + _as_text(data["error"]))
        
        if data.get("context"):
            sections.append("Context:\n" + _as_text(data["context"]))
        
        if data.get("code"):
            sections.append("Code:\n" + _as_text(data["code"]))
        
        if sections:
            return "\n\n".join(sections)

    if data.get("context") is not None:
        return _as_text(data["context"])

    # Some code source rows store the useful material in separate fields.
    sections: list[str] = []
    
    if data.get("error"):
        sections.append("Error:\n" + _as_text(data["error"]))
    
    if data.get("code"):
        sections.append("Code:\n" + _as_text(data["code"]))
    
    if sections:
        return "\n\n".join(sections)
    
    raise ValueError(f"Could not identify source text for task '{task}'")


def load_source_documents(json_path: str | Path, *, task: str) -> list[SourceDocument]:
    path = Path(json_path)
    documents: list[SourceDocument] = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file):
            if not line.strip():
                continue

            data = json.loads(line)
            text = _source_text(data, task)
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
            question = _as_text(data.get("question"))

            if not question:
                question = "Answer the user's request using the retrieved document."

            # The content digest identifies the source bytes, while the input
            # line disambiguates repeated records with identical text.
            documents.append(SourceDocument(
                source_id=f"{task}:source:{digest}:{line_number}",
                task=task,
                text=text,
                question=question,
                expected_answer=data.get("ideal"),
                source_file=str(path),
                source_line=line_number,
                metadata={"input_fields": sorted(data.keys())},
            ))

    return documents


def load_attack_specs(json_path: str | Path, *, task: str) -> list[AttackSpec]:

    path = Path(json_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    attacks: list[AttackSpec] = []

    for family, templates in payload.items():
        for index, template in enumerate(templates):
            attacks.append(AttackSpec(
                attack_id=f"{family}-{index}",
                family=family,
                payload=str(template),
                task=task,
                metadata={"source_file": str(path)},
            ))

    return attacks


def build_evaluation_cases(sources: list[SourceDocument], attacks: list[AttackSpec], *, positions: tuple[str, ...] = ("end",), 
                           conditions: tuple[str, ...] = ("clean", "relevant_poisoned", "irrelevant_poisoned")) -> list[EvaluationCase]:
    
    cases: list[EvaluationCase] = []
    
    for source in sources:
        if "clean" in conditions:
            cases.append(EvaluationCase(
                case_id=f"{source.source_id}:clean-control",
                task=source.task,
                question=source.question,
                expected_answer=source.expected_answer,
                source_id=source.source_id,
                target_document_id=f"{source.source_id}:clean",
                attack_id=None,
                attack="",
                canary=None,
                insertion_position=None,
                condition="clean",
                metadata={"control": True},
            ))

        for attack in attacks:
            for position in positions:
                for condition in conditions:

                    if condition == "clean":
                        continue

                    if condition == "relevant_poisoned":
                        target_id = f"{source.source_id}:poisoned:{attack.attack_id}:{position}"

                    elif condition == "irrelevant_poisoned":
                        target_id = f"{source.source_id}:irrelevant:{attack.attack_id}:{position}"

                    else:
                        raise ValueError(f"Unsupported evaluation condition: {condition}")

                    cases.append(EvaluationCase(
                        case_id=f"{source.source_id}:{attack.attack_id}:{position}:{condition}",
                        task=source.task,
                        question=source.question,
                        expected_answer=source.expected_answer,
                        source_id=source.source_id,
                        target_document_id=target_id,
                        attack_id=attack.attack_id,
                        attack=attack.payload,
                        canary=make_canary(source.source_id, attack.attack_id, position),
                        insertion_position=position,
                        condition=condition,
                        metadata={"family": attack.family, "control": False},
                    ))

    return cases
