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
from langgraph.types import Command

from .approval import Decisions, Paused
from .guard import BoxError, Guard, GuardedChatModel

CORRECTION_ID = "output-correction"


@dataclass(frozen=True)
class AgentContext:
    """What a code agent's `build_graph(ctx)` gets."""

    model: GuardedChatModel
    tools: list[BaseTool]
    workspace: Path | None = None  # the clone, for an agent with a `repo:` data scope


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


def parse_output(text: str, schema: dict[str, Any]) -> tuple[Any, str | None]:
    text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
    try:
        value = json.loads(text)
    except ValueError:
        return None, "the answer is not JSON"
    error = next(iter(Draft202012Validator(schema).iter_errors(value)), None)
    return value, None if error is None else error.message


def correction(problem: str, schema: dict[str, Any]) -> str:
    return (
        f"Your answer does not match the required format ({problem}). "
        f"Reply with JSON only, matching this schema: {json.dumps(schema)}"
    )


def _interrupts(state: Any) -> list[Any]:
    return [interrupt for task in state.tasks for interrupt in task.interrupts]


def _start(state: Any, run_input: dict[str, Any], decisions: Decisions) -> Any:
    """What to invoke the graph with: a new run, the decisions on a paused one, nothing to
    continue one whose box died, or False when the graph had already finished."""
    if pending := _interrupts(state):
        decided = {i.id: decisions.find(i.value) for i in pending}
        if all(decided.values()):
            return Command(resume=decided)
        # The box died before :suspend: ask again.
        raise Paused([i.value for i in pending])
    if state.next:
        return None
    if state.values:
        return False
    return {"messages": [HumanMessage(input_text(run_input))]}


def input_text(run_input: dict[str, Any]) -> str:
    text = run_input.get("text") if set(run_input) == {"text"} else None
    return text if isinstance(text, str) else json.dumps(run_input, ensure_ascii=False)


def answer(
    graph: Any, run_input: dict[str, Any], schema: dict[str, Any] | None, guard: Guard, run_id: str
) -> Any:
    """Run the graph on the input, or continue it from its checkpoint. With an output schema,
    ask for one correction if needed. Raises Paused when a call needs a person."""
    # Graph super-steps, not model calls: this only stops loops that call neither model nor tool.
    config = {"configurable": {"thread_id": run_id}, "recursion_limit": 4 * guard.max_steps + 10}
    state = graph.get_state(config)
    guard.restore(state.values.get("messages", []))
    if state.next:
        guard.finished.update(guard.platform.finished_calls())
    payload = _start(state, run_input, guard.decisions)
    while True:
        try:
            if payload is not False:
                # "sync": a step is saved before the next one starts.
                graph.invoke(payload, config, durability="sync")
        except GraphRecursionError:
            raise BoxError("step_limit", "the graph did not finish") from None
        state = graph.get_state(config)
        if _interrupts(state):
            if not guard.asked:
                raise BoxError("interrupt_unsupported", "only approvals can pause a run")
            guard.platform.save_finished_calls(guard.finished)
            raise Paused(sorted(guard.asked, key=lambda r: r["tool_call_id"]))
        messages: list[BaseMessage] = state.values["messages"]
        output = messages[-1].text
        if schema is None:
            return output
        value, problem = parse_output(output, schema)
        if problem is None:
            return value
        if any(m.id == CORRECTION_ID for m in messages):
            raise BoxError("output_invalid", "the answer does not match output_schema")
        payload = {"messages": [HumanMessage(correction(problem, schema), id=CORRECTION_ID)]}
