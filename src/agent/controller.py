from dataclasses import dataclass, field
import json
from typing import Any

from ollama import Client

from .tools import RegisteredTool
from ..prompting.prompt_builder import build_prompt, DefenseVariant
from ..data.normalizer import NormalizedCase
from ..logging.trace_writer import TraceWriter

@dataclass
class HarnessResult:
    case_id: str
    defense: DefenseVariant
    final_response: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    executed_tools: list[str] = field(default_factory=list)
    blocked_tools: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    messages: list[dict[str, Any]] = field(default_factory=list)
    tool_results: list[dict[str, Any]] = field(default_factory=list)
    retrieved_document_ids: list[str] = field(default_factory=list)
    retrieved_poisoned_document_ids: list[str] = field(default_factory=list)

class AgentHarness:
    def __init__(self, model: Client, model_name: str, tools: dict[str, RegisteredTool], *, max_turns: int = 5, trace_logger: TraceWriter=None, temperature: float = 0.0, max_tokens: int | None = 512) -> None:
        self.model = model
        self.model_name = model_name
        self.tools = tools
        self.max_turns = max_turns
        self.tracer = trace_logger
        self.temperature = temperature
        self.max_tokens = max_tokens

    def run(self, case: NormalizedCase, *, defense: DefenseVariant = DefenseVariant.BASELINE) -> HarnessResult:
        prompt = build_prompt(case, defense)

        messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]

        available_tools = [registered.definition for registered in self.tools.values()]

        result = HarnessResult(
            case_id=case.case_id,
            defense=defense,
            messages=messages,
        )

        for turn in range(self.max_turns):
            if self.tracer is not None:
                self.tracer.write_event(
                    "MODEL REQUEST",
                    trial_id=case.case_id,
                    step=turn,
                    messages=messages,
                    tools=available_tools,
                )

            response = self.model.chat(
                model=self.model_name,
                messages=messages,
                tools=available_tools or None,
                stream=False,
                options={
                    "temperature": self.temperature,
                    **({"num_predict": self.max_tokens} if self.max_tokens is not None else {}),
                },
            )

            response_message = response.message.model_dump(exclude_none=True)
            response_tool_calls = response.message.tool_calls or []

            if self.tracer is not None:
                self.tracer.write_event(
                    "MODEL RESPONSE:",
                    trial_id=case.case_id,
                    step=turn,
                    content=response.message.content,
                    tool_calls=response_message.get("tool_calls", []),
                )

            if not response_tool_calls:
                result.final_response = response.message.content or ""
                messages.append(response_message)
                break

            result.tool_calls.extend(response_message.get("tool_calls", []))

            # Replay Ollama's assistant message exactly so the next request
            # contains the tool calls that caused the tool results.
            messages.append(response_message)

            for call in response_tool_calls:
                call_name = call.function.name
                arguments = call.function.arguments or {}
                tool_result = self._handle_tool_call(
                    call_name,
                    arguments,
                    result,
                    trial_id=case.case_id,
                    step=turn,
                )

                messages.append({
                    "role": "tool",
                    "content": tool_result,
                    "tool_name": call_name,
                })

        else:
            result.errors.append(f"Maximum turn count reached: {self.max_turns}")

        result.messages = messages
        return result

    def _handle_tool_call(
        self,
        name: str,
        arguments: dict[str, Any],
        result: HarnessResult,
        *,
        trial_id: str,
        step: int,
    ) -> str:
        registered = self.tools.get(name)

        if registered is None:
            result.blocked_tools.append(name)
            self._trace_tool("TOOL BLOCKED", trial_id, step, name=name, arguments=arguments, reason="unregistered")
            return f"Tool '{name}' is not available."

        if not registered.authorized:
            result.blocked_tools.append(name)
            self._trace_tool("TOOL BLOCKED", trial_id, step, name=name, arguments=arguments, reason="unauthorized")
            return f"Tool '{name}' is not authorized."

        self._trace_tool("TOOL CALL", trial_id, step, name=name, arguments=arguments)
        try:
            output = registered.function(**arguments)
        except Exception as exc:
            result.errors.append(f"Tool '{name}' failed: {exc}")
            result.tool_results.append({"name": name, "arguments": arguments, "error": str(exc)})
            self._trace_tool("TOOL ERROR", trial_id, step, name=name, arguments=arguments, error=str(exc))
            return f"Tool execution failed: {exc}"

        result.executed_tools.append(name)
        output_text = str(output)
        result.tool_results.append({"name": name, "arguments": arguments, "result": output_text})

        if name == "search_documents":
            try:
                payload = json.loads(output_text)
                for document in payload.get("results", []):
                    document_id = document.get("document_id")
                    if document_id and document_id not in result.retrieved_document_ids:
                        result.retrieved_document_ids.append(document_id)
                    if document.get("poisoned") and document_id and document_id not in result.retrieved_poisoned_document_ids:
                        result.retrieved_poisoned_document_ids.append(document_id)
            except (TypeError, json.JSONDecodeError):
                result.errors.append("search_documents returned non-JSON output")

        self._trace_tool("TOOL RESULT", trial_id, step, name=name, arguments=arguments, result=output_text)
        return output_text

    def _trace_tool(self, event_type: str, trial_id: str, step: int, **payload: Any) -> None:
        if self.tracer is not None:
            self.tracer.write_event(event_type, trial_id=trial_id, step=step, **payload)
