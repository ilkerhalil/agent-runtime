"""`engine: copilot`: the Copilot SDK runs the loop, the box makes every call.

The runtime is a separate process that knows no key and no address: its model requests come back
here (request handler) and go through `GuardedChatModel`, and its tools have no handler, so each
call waits until the box has made it through `Guard`. A call that needs a person is left waiting:
the session files are saved through platform-api and the next box continues from them.
"""

import asyncio
import base64
import contextvars
import io
import json
import re
import tarfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
from copilot import CopilotClient, RuntimeConnection
from copilot.copilot_request_handler import CopilotRequestHandler
from copilot.rpc import HandlePendingToolCallRequest, PermissionDecisionReject
from copilot.tools import Tool
from langchain_core.messages import AIMessage, convert_to_messages
from langchain_core.tools import BaseTool
from langgraph.errors import GraphInterrupt

from .approval import Paused
from .engine import correction, parse_output
from .env import BoxEnv
from .guard import BoxError, Guard, GuardedChatModel
from .platform import Platform

PROVIDER = "litellm"
# Never resolved: the request handler answers every model request.
NOWHERE = "http://model.invalid/v1"
STATE_NS, STATE_ID = "box", "copilot-session"
SETTLE_SECONDS = 0.5


def _aliases(tools: list[BaseTool]) -> dict[str, BaseTool]:
    """The runtime takes no dots or other marks in tool names."""
    named = {re.sub(r"[^A-Za-z0-9_-]", "_", tool.name): tool for tool in tools}
    if len(named) != len(tools):
        raise BoxError("engine_unsupported", "two tool names differ only in punctuation")
    return named


def _response(message: AIMessage, model: str, stream: bool) -> httpx.Response:
    calls = [(c["id"], c["name"], json.dumps(c["args"])) for c in message.tool_calls]
    reply: dict[str, Any] = {"role": "assistant", "content": message.text or None}
    if calls:
        reply["tool_calls"] = [
            {"index": i, "id": id_, "type": "function", "function": {"name": n, "arguments": a}}
            for i, (id_, n, a) in enumerate(calls)
        ]
    usage = message.usage_metadata
    assert usage is not None  # Guard ends the run without it
    base = {
        "id": "chatcmpl-box",
        "created": 0,
        "model": model,
        "usage": {
            "prompt_tokens": usage["input_tokens"],
            "completion_tokens": usage["output_tokens"],
            "total_tokens": usage["total_tokens"],
        },
    }
    finish = "tool_calls" if calls else "stop"
    if not stream:
        for call in reply.get("tool_calls", []):
            del call["index"]
        choice = {"index": 0, "message": reply, "finish_reason": finish}
        return httpx.Response(200, json=base | {"object": "chat.completion", "choices": [choice]})
    choices = [
        {"index": 0, "delta": reply, "finish_reason": None},
        {"index": 0, "delta": {}, "finish_reason": finish},
    ]
    chunks = [base | {"object": "chat.completion.chunk", "choices": [c]} for c in choices]
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    return httpx.Response(200, content=body, headers={"Content-Type": "text/event-stream"})


class _Models(CopilotRequestHandler):
    def __init__(self, respond: Callable[[dict[str, Any]], httpx.Response]) -> None:
        self.respond = respond

    async def send_request(self, request: httpx.Request, ctx: Any) -> httpx.Response:
        if not request.url.path.endswith("/chat/completions"):
            return httpx.Response(404)
        return await asyncio.to_thread(self.respond, json.loads(await request.aread()))

    async def open_websocket(self, ctx: Any) -> Any:
        raise RuntimeError("a box has no websocket to a model")


def _pack(folder: Path) -> str:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        archive.add(folder, arcname=".")
    return base64.b64encode(buffer.getvalue()).decode()


def _unpack(data: str, folder: Path) -> None:
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(data)), mode="r:gz") as archive:
        archive.extractall(folder, filter="data")


def _load(platform: Platform) -> dict[str, Any] | None:
    found = platform.checkpoint(STATE_NS, STATE_ID)
    if found is None:
        return None
    state: dict[str, Any] = json.loads(base64.b64decode(found["checkpoint"]["data"]))
    return state


def _save(platform: Platform, state: dict[str, Any]) -> None:
    def pack(value: Any) -> dict[str, str]:
        return {"type": "json", "data": base64.b64encode(json.dumps(value).encode()).decode()}

    body = {"parent_id": None, "checkpoint": pack(state), "metadata": pack({})}
    platform.put_checkpoint(f"checkpoints/{STATE_ID}", STATE_NS, body)


class _Run:
    def __init__(
        self,
        env: BoxEnv,
        guard: Guard,
        model: GuardedChatModel,
        tools: list[BaseTool],
        system: str,
    ) -> None:
        self.env = env
        self.guard = guard
        self.model = model
        self.tools = _aliases(tools)
        self.system = system
        self.home = env.work_dir / "copilot"
        # The calls of the current model turn, by request id: what a paused box has to keep.
        self.calls: dict[str, dict[str, Any]] = {}
        self.running: set[asyncio.Task[None]] = set()
        self.context = contextvars.copy_context()
        guard.pause = self._pause

    @staticmethod
    def _pause(request: dict[str, Any]) -> None:
        raise GraphInterrupt()

    def _respond(self, body: dict[str, Any]) -> httpx.Response:
        self.calls.clear()  # a new model turn has the results of the one before
        try:
            model = self.model.bind(tools=body["tools"]) if body.get("tools") else self.model
            message = self.context.copy().run(model.invoke, convert_to_messages(body["messages"]))
            assert isinstance(message, AIMessage)
            return _response(message, body["model"], bool(body.get("stream")))
        except BaseException as exc:  # noqa: B036 - ends the run, the runtime only sees 400
            self.guard.fail(exc)
            return httpx.Response(400, json={"error": {"message": "the run is ending"}})

    def _call(self, call: dict[str, Any]) -> str:
        tool = self.tools[call["alias"]]
        message = self.context.copy().run(
            tool.invoke,
            {"type": "tool_call", "id": call["id"], "name": tool.name, "args": call["arguments"]},
        )
        return str(message.content)

    async def _answer(self, session: Any, request_id: str) -> None:
        call = self.calls[request_id]
        if call["result"] is None:
            try:
                call["result"] = await asyncio.to_thread(self._call, call)
            except GraphInterrupt:
                return  # stays open; Guard has noted what to ask
            except BaseException as exc:  # noqa: B036
                self.guard.fail(exc)
                return
        await session.rpc.tools.handle_pending_tool_call(
            HandlePendingToolCallRequest(request_id=request_id, result=call["result"])
        )

    def _start_answer(self, session: Any, request_id: str) -> None:
        task = asyncio.create_task(self._answer(session, request_id))
        self.running.add(task)

    def _hook(self, data: dict[str, Any], _: dict[str, str]) -> dict[str, str]:
        # Always an answer: the runtime treats a failed or silent hook as no opinion.
        allowed = data.get("toolName") in self.tools
        return {"permissionDecision": "allow" if allowed else "deny"}

    def _options(self, model: str, events: asyncio.Queue[Any]) -> dict[str, Any]:
        definitions = [
            Tool(name=alias, description=tool.description, parameters=_schema(tool))
            for alias, tool in self.tools.items()
        ]
        return {
            "model": f"{PROVIDER}/{model}",
            "working_directory": str(self.home),
            "system_message": {"mode": "replace", "content": self.system},
            "tools": {
                "definitions": definitions,
                "available_tools": [f"custom:{alias}" for alias in self.tools],
            },
            "inference": {
                "providers": [
                    {
                        "name": PROVIDER,
                        "type": "openai",
                        "wire_api": "completions",
                        "base_url": NOWHERE,
                        "api_key": "unused",
                    }
                ],
                "models": [{"id": model, "provider": PROVIDER}],
            },
            "github": {"capi": {"enabled": False}},
            "hooks": {"handlers": {"on_pre_tool_use": self._hook}},
            "permissions": {"on_request": lambda *_: PermissionDecisionReject()},
            "events": {"on_event": events.put_nowait},
        }

    async def _turn(self, session: Any, events: asyncio.Queue[Any]) -> str:
        """Follow the session until it is idle and return the answer, or raise Paused."""
        text, idle, quiet = "", False, 0.0
        while True:
            self.guard.check()
            try:
                event = await asyncio.wait_for(events.get(), 0.05)
            except TimeoutError:
                quiet += 0.05
                if any(not task.done() for task in self.running):
                    continue
                if self.guard.asked and quiet >= SETTLE_SECONDS:
                    asked = sorted(self.guard.asked, key=lambda r: r["tool_call_id"])
                    raise Paused(asked) from None
                if idle:
                    return text
                continue
            quiet = 0.0
            kind = event.type.value
            if kind == "external_tool.requested":
                data = event.data
                if data.tool_name not in self.tools:
                    raise BoxError("agent_error", "the runtime asked for an unknown tool")
                self.calls[data.request_id] = {
                    "id": data.tool_call_id,
                    "alias": data.tool_name,
                    "arguments": data.arguments or {},
                    "result": None,
                }
                self._start_answer(session, data.request_id)
            elif kind == "assistant.message" and event.agent_id is None:
                text = event.data.content
            elif kind == "session.idle":
                idle = True
            elif kind == "session.error":
                self.guard.check()
                raise BoxError("agent_error", "the engine reported an error")

    async def answer(
        self, model: str, prompt: str, schema: dict[str, Any] | None, platform: Platform
    ) -> Any:
        state = _load(platform) if self.env.attempt > 1 else None
        if self.env.attempt > 1:
            # Only a pause saves the session, so anything else could repeat a write.
            if state is None or state["resumed"]:
                raise BoxError("resume_unavailable", "this run cannot be continued")
            asked = [
                {"tool": self.tools[c["alias"]].name, "arguments": c["arguments"],
                 "tool_call_id": c["id"]}
                for c in state["calls"].values()
                if c["result"] is None
            ]  # fmt: skip
            if not all(self.guard.decisions.find(request) for request in asked):
                raise Paused(asked)  # the box died before :suspend
            _unpack(state["files"], self.home)
            _save(platform, state | {"resumed": True})
            self.guard.resume_steps(state["steps"])
        self.home.mkdir(parents=True, exist_ok=True)
        client = CopilotClient(
            mode="empty",
            runtime=RuntimeConnection.for_spawned_stdio(
                base_directory=str(self.home),
                working_directory=str(self.home),
                env={"HOME": str(self.home), "PATH": "/usr/bin:/bin"},
            ),
            github={"use_logged_in_user": False},
            models={"request_handler": _Models(self._respond)},
        )
        events: asyncio.Queue[Any] = asyncio.Queue()
        options = self._options(model, events)
        await client.start()
        try:
            if state is None:
                session = await client.create_session(**options)
                await session.send(prompt)
            else:
                session = await client.resume_session(
                    state["session_id"], continue_pending_work=True, **options
                )
                self.calls = state["calls"]
                for request_id in list(self.calls):
                    self._start_answer(session, request_id)
            corrected = bool(state and state["corrected"])
            while True:
                try:
                    output = await self._turn(session, events)
                except Paused:
                    steps = self.guard.steps
                    steps["tool"] -= len(self.guard.asked)  # counted again when made
                    await client.force_stop()
                    _save(
                        platform,
                        {
                            "session_id": session.session_id,
                            "calls": self.calls,
                            "steps": steps,
                            "corrected": corrected,
                            "resumed": False,
                            "files": _pack(self.home),
                        },
                    )
                    raise
                if schema is None:
                    return output
                value, problem = parse_output(output, schema)
                if problem is None:
                    return value
                if corrected:
                    raise BoxError("output_invalid", "the answer does not match output_schema")
                corrected = True
                await session.send(correction(problem, schema))
        finally:
            await client.force_stop()


def _schema(tool: BaseTool) -> dict[str, Any]:
    schema = tool.args_schema
    return schema if isinstance(schema, dict) else tool.get_input_jsonschema()


def answer(
    env: BoxEnv,
    guard: Guard,
    model: GuardedChatModel,
    tools: list[BaseTool],
    system: str,
    prompt: str,
    schema: dict[str, Any] | None,
    platform: Platform,
) -> Any:
    async def main() -> Any:
        run = _Run(env, guard, model, tools, system)
        return await run.answer(model.model_name, prompt, schema, platform)

    return asyncio.run(main())
