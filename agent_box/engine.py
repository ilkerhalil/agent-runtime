"""LangGraph: the ready-made loop for `type: md`, the package's `build_graph` for `type: code`."""

import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from langchain.agents import create_agent
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.tools import BaseTool
from langgraph.errors import GraphRecursionError

from .guard import BoxError, GuardedChatModel


@dataclass(frozen=True)
class AgentContext:
    """What a code agent's `build_graph(ctx)` gets."""

    model: GuardedChatModel
    tools: list[BaseTool]


def system_prompt(root: Path, skills: dict[str, str]) -> str:
    """prompt.md, then each declared skill with the other documents of its folder."""
    parts = [(root / "prompt.md").read_text(encoding="utf-8")]
    for name, instructions in skills.items():
        parts.append(f"## Skill: {name}\n\n{instructions}")
        for path in sorted((root / "skills" / name).rglob("*.md")):
            if path.name != "SKILL.md":
                parts.append(f"### {path.name}\n\n{path.read_text(encoding='utf-8')}")
    return "\n\n".join(parts)


def build_graph(
    spec: dict[str, Any], root: Path, context: AgentContext, skills: dict[str, str]
) -> Any:
    if spec["type"] == "md":
        return create_agent(context.model, context.tools, system_prompt=system_prompt(root, skills))
    module_spec = importlib.util.spec_from_file_location("package_agent", root / "agent.py")
    assert module_spec is not None and module_spec.loader is not None
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module.build_graph(context)


def _parse(text: str, schema: dict[str, Any]) -> tuple[Any, str | None]:
    text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
    try:
        value = json.loads(text)
    except ValueError:
        return None, "the answer is not JSON"
    error = next(iter(Draft202012Validator(schema).iter_errors(value)), None)
    return value, None if error is None else error.message


def answer(
    graph: Any, run_input: dict[str, Any], schema: dict[str, Any] | None, max_steps: int
) -> Any:
    """Run the graph on the input. With an output schema, ask for one correction if needed."""
    text = run_input.get("text") if set(run_input) == {"text"} else None
    if not isinstance(text, str):
        text = json.dumps(run_input, ensure_ascii=False)
    messages: list[BaseMessage] = [HumanMessage(text)]
    # Graph super-steps, not model calls: this only stops loops that call neither model nor tool.
    config = {"recursion_limit": 4 * max_steps + 10}
    for attempt in (1, 2):
        try:
            messages = graph.invoke({"messages": messages}, config)["messages"]
        except GraphRecursionError:
            raise BoxError("step_limit", "the graph did not finish") from None
        output = messages[-1].text
        if schema is None:
            return output
        value, problem = _parse(output, schema)
        if problem is None:
            return value
        if attempt == 1:
            messages = [
                *messages,
                HumanMessage(
                    f"Your answer does not match the required format ({problem}). "
                    f"Reply with JSON only, matching this schema: {json.dumps(schema)}"
                ),
            ]
    raise BoxError("output_invalid", "the answer does not match output_schema")
