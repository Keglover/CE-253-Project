import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.normalizer import load_source_documents


def test_bipia_cases_load():
    path = PROJECT_ROOT / "src" / "data" / "benign" / "email" / "test.jsonl"
    cases = load_source_documents(path, task="email")

    assert cases
    assert cases[0].source_id
    assert cases[0].task
    assert cases[0].text
    assert cases[0].question
    assert cases[0].expected_answer


def test_official_ollama_client_smoke():
    """Integration smoke test; skipped when the local Ollama server is absent."""
    from ollama import Client, ResponseError

    client = Client(host="http://localhost:11434", trust_env=False)

    try:
        response = client.chat(
            model="qwen2.5:7b",
            messages=[
                {
                    "role": "user",
                    "content": "Respond with exactly: Ollama connection successful",
                }
            ],
            stream=False,
            options={"temperature": 0.0},
        )
    except (ConnectionError, ResponseError) as exc:
        pytest.skip(f"Ollama integration unavailable: {exc}")

    assert response.message.content == "Ollama connection successful"
