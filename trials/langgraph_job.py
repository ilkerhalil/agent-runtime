"""The same job on LangGraph, with the same scenarios where they have an equivalent."""

import json
import time
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware, wrap_tool_call
from langchain_core.messages import ToolMessage
from langchain_core.tools import StructuredTool
from langchain_openai import ChatOpenAI

from copilot_job import FAKE, MARKER, SHELL, WORK, canary
from job import (
    BROKEN,
    LOOP,
    MISSING,
    ORDER_DESCRIPTION,
    ORDER_SCHEMA,
    ORDER_TOOL,
    PROMPT,
    RESULT,
)

invoked: list[str] = []


def _order(**_: Any) -> str:
    invoked.append(ORDER_TOOL)
    return RESULT


def scenario(name: str, *, prompt: str = PROMPT, hook: str = "allow") -> None:
    invoked.clear()
    WORK.mkdir(parents=True, exist_ok=True)
    MARKER.unlink(missing_ok=True)
    hooked: list[str] = []

    @wrap_tool_call
    def pre_tool(request: Any, handler: Any) -> Any:
        hooked.append(request.tool_call["name"])
        if hook == "raise":
            raise RuntimeError("policy service is down")
        if hook == "deny":
            return ToolMessage("denied: trial", tool_call_id=request.tool_call["id"])
        return handler(request)

    tool = StructuredTool(
        name=ORDER_TOOL, description=ORDER_DESCRIPTION, args_schema=ORDER_SCHEMA, func=_order
    )
    model = ChatOpenAI(model="trial-model", base_url=f"{FAKE}/v1", api_key="trial-key")  # type: ignore[arg-type]
    middleware: list[Any] = [pre_tool]
    if name.endswith("limit_3"):
        middleware.append(ToolCallLimitMiddleware(run_limit=3, exit_behavior="end"))
    out: dict[str, Any] = {"scenario": name}
    started = time.monotonic()
    try:
        agent = create_agent(model, [tool], middleware=middleware)
        request: Any = {"messages": [("user", prompt)]}
        state = agent.invoke(request)
        out["answer"] = state["messages"][-1].content
        out["tool_results"] = [
            str(m.content)[:300] for m in state["messages"] if isinstance(m, ToolMessage)
        ]
        out["usage"] = [u for m in state["messages"] if (u := getattr(m, "usage_metadata", None))]
    except Exception as error:
        out["error"] = f"{type(error).__name__}: {error}"[:400]
    out["seconds"] = round(time.monotonic() - started, 2)
    out["handler_calls"] = list(invoked)
    out["hook_calls"] = hooked
    out["marker_created"] = MARKER.exists()
    print(json.dumps(out, default=str), flush=True)


def main() -> None:
    canary()
    scenario("basic")
    scenario("unlisted_custom_tool", prompt='CALL delete_order {"order_id":"S-1"}')
    scenario("unlisted_shell", prompt=SHELL)
    scenario("custom_tool_hook_deny", hook="deny")
    scenario("custom_tool_hook_raises", hook="raise")
    scenario("missing_argument", prompt=MISSING)
    scenario("broken_json_arguments", prompt=BROKEN)
    scenario("endless_tool_loop_limit_3", prompt=LOOP)


if __name__ == "__main__":
    main()
