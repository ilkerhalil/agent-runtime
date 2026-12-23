"""Pause and resume: the first client dies with a tool call open, a second one, with its own
runtime process and a copy of the session files, supplies the result."""

import asyncio
import json
import shutil
from typing import Any

from copilot import CopilotClient, RuntimeConnection, ToolSet
from copilot.rpc import HandlePendingToolCallRequest
from copilot.tools import Tool, ToolInvocation, ToolResult

from copilot_job import FAKE, WORK
from job import ORDER_DESCRIPTION, ORDER_SCHEMA, ORDER_TOOL, PROMPT


def client(home: str) -> CopilotClient:
    return CopilotClient(
        mode="empty",
        runtime=RuntimeConnection.for_spawned_stdio(base_directory=home),
        github={"use_logged_in_user": False},
    )


def options(tool: Tool, events: list[Any]) -> dict[str, Any]:
    return {
        "model": "litellm/trial-model",
        "tools": {"definitions": [tool], "available_tools": ToolSet().add_custom(ORDER_TOOL)},
        "inference": {
            "providers": [
                {
                    "name": "litellm",
                    "type": "openai",
                    "wire_api": "completions",
                    "base_url": f"{FAKE}/v1",
                    "api_key": "trial-key",
                }
            ],
            "models": [{"id": "trial-model", "provider": "litellm"}],
        },
        "github": {"capi": {"enabled": False}},
        "hooks": {"handlers": {"on_pre_tool_use": lambda *_: {"permissionDecision": "allow"}}},
        "events": {"on_event": events.append},
    }


async def until(events: list[Any], kind: str) -> Any:
    async with asyncio.timeout(30):
        while True:
            for event in events:
                if event.type.value == kind:
                    return event
            await asyncio.sleep(0.05)


async def main() -> None:
    called = 0

    async def never(_: ToolInvocation) -> ToolResult:
        nonlocal called
        called += 1
        await asyncio.Event().wait()
        raise AssertionError

    def tool(handler: Any) -> Tool:
        return Tool(ORDER_TOOL, ORDER_DESCRIPTION, handler, ORDER_SCHEMA)

    out: dict[str, Any] = {"scenario": "pause_resume"}
    first_events: list[Any] = []
    events: list[Any] = []
    try:
        first = client(str(WORK / "first"))
        await first.start()
        session = await first.create_session(**options(tool(never), first_events))
        await session.send(PROMPT)
        request = (await until(first_events, "external_tool.requested")).data.request_id
        session_id = session.session_id
        await asyncio.sleep(1)  # let the runtime write the pending call down
        await first.force_stop()
        shutil.copytree(WORK / "first", WORK / "second")
        shutil.rmtree(WORK / "first")

        second = client(str(WORK / "second"))
        await second.start()
        resumed = await second.resume_session(
            session_id, continue_pending_work=True, **options(tool(None), events)
        )
        answered = await resumed.rpc.tools.handle_pending_tool_call(
            HandlePendingToolCallRequest(request_id=request, result="S-1001: approved and shipped")
        )
        out["result_accepted"] = answered.success
        await until(events, "session.idle")
        out["answer"] = [e.data.content for e in events if e.type.value == "assistant.message"][-1]
        await second.stop()
    except Exception as error:
        out["error"] = f"{type(error).__name__}: {error}"[:400]
    out["handler_calls"] = called
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
