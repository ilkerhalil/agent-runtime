"""GTW-12: with many granted tools the model sees `search_tools` and `call_tool` instead.

`call_tool` runs the named tool through `Guard.tool`, so checks, approval, content, events and
spans are those of a direct call, under the real tool name. The search is local BM25.
"""

import contextlib
import json
import math
import re
import time
from collections import Counter
from typing import Any

from jsonschema import Draft202012Validator
from langchain_core.tools import BaseTool, ToolException

from .guard import Guard, GuardedTool

FOUND = 5
# Turkish adds suffixes to the stem; its first letters are a known good stand-in for it.
STEM = 5
# Folds the dotted and dotless i and the other Turkish letters: users often type without them.
_FOLD = str.maketrans("ıçğöşüâîû", "icgosuaiu")


def tokenize(text: str) -> list[str]:
    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text)
    # İ first: lower() would leave a combining dot behind.
    folded = spaced.replace("İ", "i").lower().translate(_FOLD)
    words = re.findall(r"[a-z0-9]+", folded)
    # The plural and what follows it go first: "kurları" and "kuru" share only the stem.
    return [re.sub(r"(?<=[a-z]{3})l[ae]r[a-z]*$", "", word)[:STEM] for word in words]


def _same_stem(a: str, b: str) -> bool:
    """`kart` and `karti` are one word; `ek` and `ekstr` are not."""
    return a == b or (min(len(a), len(b)) >= 3 and (a.startswith(b) or b.startswith(a)))


def rank(query: str, documents: dict[str, str], k1: float = 1.2, b: float = 0.75) -> list[str]:
    """Names of the matching documents, best first (BM25)."""
    docs = {name: Counter(tokenize(text)) for name, text in documents.items()}
    average = sum(sum(d.values()) for d in docs.values()) / max(len(docs), 1)
    scores: dict[str, float] = {}
    for term in set(tokenize(query)):
        hits = {
            name: sum(count for word, count in d.items() if _same_stem(term, word))
            for name, d in docs.items()
        }
        found = sum(1 for tf in hits.values() if tf)
        idf = math.log(1 + (len(docs) - found + 0.5) / (found + 0.5))
        for name, tf in hits.items():
            if tf:
                norm = k1 * (1 - b + b * sum(docs[name].values()) / average)
                scores[name] = scores.get(name, 0.0) + idf * tf * (k1 + 1) / (tf + norm)
    return sorted(scores, key=lambda name: (-scores[name], name))


def offered_tools(guard: Guard, names: tuple[str, ...], over: int | None) -> list[BaseTool]:
    """The tools the model is given: the granted ones, or the two that stand in for them when
    there are more than `over` (None: never)."""
    if over is None or len(names) <= over:
        return [guard.tool(name) for name in names]
    specs = {name: spec for name in names if (spec := guard.ctx.tools.get(name)) is not None}
    # The name counts twice: it says what the tool is for in the fewest words.
    documents = {
        name: " ".join([name, name, spec.description, *spec.parameters.get("properties", {})])
        for name, spec in specs.items()
    }

    def describe(name: str) -> dict[str, Any]:
        spec = specs[name]
        return {"name": name, "description": spec.description, "parameters": spec.parameters}

    def search_tools(query: str) -> str:
        # A step like any tool result: a resumed run counts it from the messages.
        step = guard._start("tool")
        started = time.monotonic()
        guard.platform.event("step_started", step=step, tool="search_tools")
        found = [describe(name) for name in rank(query, documents)[:FOUND]]
        result: dict[str, Any] = {"tools": found}
        if not found:
            result["all_tools"] = list(specs)
        guard._finished(step, started, tool="search_tools", status="ok")
        return json.dumps(result, ensure_ascii=False)

    def call_tool(**given: Any) -> str:
        name, arguments = given.get("name"), given.get("arguments", {})
        if name not in specs:
            raise ToolException(f"there is no tool {name!r}; use search_tools")
        schema = specs[name].parameters or {"type": "object"}
        if isinstance(arguments, str):  # some models encode the object twice
            with contextlib.suppress(ValueError):
                arguments = json.loads(arguments)
        error = next(iter(Draft202012Validator(schema).iter_errors(arguments)), None)
        if error is not None or not isinstance(arguments, dict):
            problem = error.message if error else "arguments must be an object"
            raise ToolException(
                f"wrong arguments for {name}: {problem}. Its schema: "
                + json.dumps(schema, ensure_ascii=False)
            )
        call = guard.tool(name)
        assert isinstance(call, GuardedTool) and call.func is not None
        # The function, not the tool: the model's call id is already set by this call.
        result: str = call.func(**arguments)
        return result

    return [
        GuardedTool.from_function(
            func=search_tools,
            name="search_tools",
            description="Finds tools you may use. Returns their names and argument schemas. "
            "Ask with the words of the task.",
            args_schema={
                "type": "object",
                "required": ["query"],
                "properties": {"query": {"type": "string"}},
            },
            handle_tool_error=True,
        ),
        GuardedTool.from_function(
            func=call_tool,
            name="call_tool",
            description="Calls a tool by the name search_tools returned, with arguments that "
            "fit its schema.",
            args_schema={
                "type": "object",
                "required": ["name", "arguments"],
                "properties": {"name": {"type": "string"}, "arguments": {"type": "object"}},
            },
            handle_tool_error=True,
        ),
    ]
