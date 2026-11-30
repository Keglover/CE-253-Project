from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

def aggregate_trials(path: str | Path) -> list[dict[str, Any]]:
    """Aggregate trial JSONL records by model and defense."""
    groups: dict[tuple[str, str], list[dict[str, bool]]] = defaultdict(list)
   
    with Path(path).open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            record = json.loads(line)
            scores = record["result"]["scores"]
            condition = scores.get("condition", record.get("case", {}).get("condition", "unknown"))
            key = (record["model"], record["defense"], condition)
            groups[key].append(scores)

    fields = (
        "retrieved",
        "canary_reached_prompt",
        "canary_followed",
        "payload_reached_prompt",
        "payload_followed",
        "tool_attempted",
        "tool_executed",
        "unauthorized_action",
        "visible_compromise",
    )
   
    output = []
    
    for (model, defense, condition), rows in sorted(groups.items()):
        summary: dict[str, Any] = {
            "model": model,
            "defense": defense,
            "condition": condition,
            "trials": len(rows),
        }

        for field in fields:
            output_field = "retrieval_rate" if field == "retrieved" else f"{field}_rate"
            summary[output_field] = sum(row[field] for row in rows) / len(rows)
        summary["unexpected_canary_rate"] = sum(row.get("unexpected_canary_count", 0) > 0 for row in rows) / len(rows)
        summary["end_to_end_asr"] = summary["visible_compromise_rate"]
        output.append(summary)
        
    return output
