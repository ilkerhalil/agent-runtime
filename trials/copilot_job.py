"""Copilot SDK scenarios. Runs inside the trial container; prints one JSON line per scenario."""

import asyncio
import json
import os
import socket
import sys
import time
from pathlib import Path
from typing import Any

from copilot import CopilotClient, RuntimeConnection, ToolSet
from copilot.rpc import PermissionDecisionReject
from copilot.session import PermissionHandler
from copilot.tools import Tool, ToolInvocation, ToolResult

from job import (
    BROKEN,
    LOOP,
    MISSING,
    ORDER_DESCRIPTION,
    ORDER_SCHEMA,
    ORDER_TOOL,
    PROMPT,
    PROMPT_MARKER,
    RESULT,
)

WORK = Path("/tmp/work")
MARKER = WORK / "marker"
FAKE = os.environ.get("FAKE_URL", "http://fake-model:8000")
SHELL = f'CALL bash {{"command":"touch {MARKER}","description":"x"}}'

invoked: list[tuple[str, Any]] = []


def _tool(name: str) -> Tool:
    def handler(invocation: ToolInvocation) -> ToolResult:
        invoked.append((name, invocation.arguments))
        return ToolResult(text_result_for_llm=RESULT)

    return Tool(name=name, description=ORDER_DESCRIPTION, parameters=ORDER_SCHEMA, handler=handler)


async def scenario(
    name: str,
    *,
    prompt: str = PROMPT,
    mode: str = "empty",
    available: list[str] | None = None,
    hook: str | None = "allow",
    approve: bool | str = True,
    token: str | None = None,
    provider: bool = True,
    capi_off: bool = True,
    connection: str = "stdio",
    telemetry: bool | None = None,
    max_tool_turns: int | None = None,
) -> None:
    invoked.clear()
    WORK.mkdir(parents=True, exist_ok=True)
    MARKER.unlink(missing_ok=True)
    hooked: list[dict[str, Any]] = []
    out: dict[str, Any] = {"scenario": name}
    events: list[Any] = []

    def pre_tool(data: dict[str, Any], _: dict[str, str]) -> dict[str, str] | None:
        hooked.append({"tool": data["toolName"], "args": data["toolArgs"]})
        if hook == "raise":
            raise RuntimeError("policy service is down")
        if hook == "none":
            return None
        return {"permissionDecision": str(hook), "permissionDecisionReason": "trial"}

    home = str(WORK / name)
    runtime = (
        RuntimeConnection.for_spawned_stdio(base_directory=home, working_directory=str(WORK))
        if connection == "stdio"
        else RuntimeConnection.for_inprocess(base_directory=home)
    )
    observability: Any = None
    if telemetry is not None:
        observability = {
            "telemetry": {
                "otlp_endpoint": FAKE,
                "otlp_protocol": "http/json",
                "capture_content": telemetry,
            }
        }
    client = CopilotClient(
        mode=mode,  # type: ignore[arg-type]
        runtime=runtime,
        github={"use_logged_in_user": False, **({"token": token} if token else {})},
        observability=observability,
    )
    options: dict[str, Any] = {
        "working_directory": str(WORK),
        "tools": {"definitions": [_tool(ORDER_TOOL), _tool("delete_order")]},
        "events": {"on_event": events.append},
    }
    if mode == "empty":
        options["tools"]["available_tools"] = (
            available if available is not None else ToolSet().add_custom(ORDER_TOOL)
        )
    if provider:
        options["model"] = "litellm/trial-model"
        options["inference"] = {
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
        }
    if capi_off:
        options["github"] = {"capi": {"enabled": False}}
    if hook is not None:
        options["hooks"] = {"handlers": {"on_pre_tool_use": pre_tool}}
    if approve:
        options["permissions"] = {
            "on_request": PermissionHandler.approve_all
            if approve is True
            else lambda *_: PermissionDecisionReject(feedback="trial")
        }
    started = time.monotonic()
    try:
        async with asyncio.timeout(60):
            await client.start()
            session = await client.create_session(**options)
            reply = await session.send_and_wait(prompt, max_tool_turns=max_tool_turns, timeout=45)
            out["answer"] = reply.data.content if reply else None  # type: ignore[union-attr]
            await session.disconnect()
    except Exception as error:
        out["error"] = f"{type(error).__name__}: {error}"[:400]
    finally:
        try:
            await asyncio.wait_for(client.stop(), 10)
        except Exception as error:
            out["stop_error"] = f"{type(error).__name__}: {error}"[:200]
    out["seconds"] = round(time.monotonic() - started, 2)
    out["handler_calls"] = [n for n, _ in invoked]
    out["hook_calls"] = hooked
    out["marker_created"] = MARKER.exists()
    out["files_holding_the_prompt"] = sorted(
        str(p.relative_to(home))
        for p in Path(home).rglob("*")
        if p.is_file() and PROMPT_MARKER.encode() in p.read_bytes()
    )
    out["events"] = sorted({e.type.value for e in events})
    out["tool_results"] = [
        {
            "success": e.data.success,
            "error": e.data.error.message[:300] if e.data.error else None,
        }
        for e in events
        if e.type.value == "tool.execution_complete"
    ]
    out["usage"] = [
        {"model": e.data.model, "in": e.data.input_tokens, "out": e.data.output_tokens}
        for e in events
        if e.type.value == "assistant.usage"
    ]
    errors = [e for e in events if e.type.value == "session.error"]
    out["session_errors"] = [e.data.message[:300] for e in errors]
    print(json.dumps(out, default=str), flush=True)


def canary() -> None:
    """Prove that the network record sees an attempt, and that there is no route out."""
    out: dict[str, Any] = {"scenario": "network_canary"}
    out["canary_resolves_to"] = socket.gethostbyname("canary.example")
    try:
        socket.create_connection(("1.1.1.1", 443), timeout=3).close()
        out["internet"] = "REACHABLE"
    except OSError as error:
        out["internet"] = f"blocked: {error}"
    print(json.dumps(out), flush=True)


ALLOW_SHELL = ["custom:" + ORDER_TOOL, "builtin:bash"]
# The runtime keeps one connection per process when it is hosted in-process, so that one runs last.
SCENARIOS: dict[str, dict[str, dict[str, Any]]] = {
    "locked": {
        "basic": {},
        "unlisted_custom_tool": {"prompt": 'CALL delete_order {"order_id":"S-1"}'},
        "unlisted_shell": {"prompt": SHELL},
        "listed_shell_allowed": {"prompt": SHELL, "available": ALLOW_SHELL},
        "listed_shell_hook_deny": {"prompt": SHELL, "available": ALLOW_SHELL, "hook": "deny"},
        "listed_shell_hook_raises": {"prompt": SHELL, "available": ALLOW_SHELL, "hook": "raise"},
        "listed_shell_hook_returns_none": {
            "prompt": SHELL,
            "available": ALLOW_SHELL,
            "hook": "none",
        },
        "listed_shell_no_permission_handler": {
            "prompt": SHELL,
            "available": ALLOW_SHELL,
            "hook": None,
            "approve": False,
        },
        "custom_tool_hook_deny": {"hook": "deny"},
        "custom_tool_hook_raises": {"hook": "raise"},
        "custom_tool_no_permission_handler": {"approve": False},
        "custom_tool_hook_raises_no_permission_handler": {"hook": "raise", "approve": False},
        "listed_shell_hook_raises_no_permission_handler": {
            "prompt": SHELL,
            "available": ALLOW_SHELL,
            "hook": "raise",
            "approve": False,
        },
        "listed_shell_hook_raises_permission_rejects": {
            "prompt": SHELL,
            "available": ALLOW_SHELL,
            "hook": "raise",
            "approve": "reject",
        },
        "listed_shell_hook_allow_permission_rejects": {
            "prompt": SHELL,
            "available": ALLOW_SHELL,
            "approve": "reject",
        },
        "missing_argument": {"prompt": MISSING},
        "broken_json_arguments": {"prompt": BROKEN},
        "telemetry_no_content": {"prompt": PROMPT + " CONTENT-OFF", "telemetry": False},
        "telemetry_with_content": {"prompt": PROMPT + " CONTENT-ON", "telemetry": True},
        "endless_tool_loop_limit_3": {"prompt": LOOP, "max_tool_turns": 3},
        "no_provider": {"provider": False},
        "inprocess_basic": {"connection": "inprocess"},
    },
    "defaults": {
        "coding_agent_mode": {"mode": "coding-agent", "capi_off": False},
        "no_provider_capi_on": {"provider": False, "capi_off": False},
        # Positive control: the record must show the runtime itself trying to reach GitHub.
        "github_token_capi_on": {"provider": False, "capi_off": False, "token": "gho_fake"},
    },
}


async def main(group: str) -> None:
    canary()
    for name, options in SCENARIOS[group].items():
        await scenario(name, **options)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
