"""The only way to the model and the tools: every call goes through agent-runner's checks.

`GuardedChatModel` and the tools carry the checks themselves, so the md loop and a code agent's
own graph get the same ones. The first failure that must end the run is remembered: agent code
that catches it cannot make another call, and the run still ends with it.
"""

import asyncio
import contextvars
import functools
import json
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any

from docket.runtime import AgentFrozen
from docket_runner import (
    McpError,
    McpForbidden,
    McpFrozen,
    McpRefused,
    McpUnavailable,
    RunContext,
    RunnerError,
    Usage,
    trace_headers,
)
from jsonschema import Draft202012Validator
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    ToolMessage,
    convert_to_openai_messages,
)
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from langchain_core.tools import BaseTool, StructuredTool, ToolException
from langchain_openai import ChatOpenAI
from langgraph.errors import GraphInterrupt
from langgraph.types import interrupt
from platform_contracts import args_digest
from pydantic import PrivateAttr

from .approval import SPENT, Decisions, needs_approval
from .content import Content
from .platform import Platform

_CALL_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar("call_id", default=None)

UNREADABLE = (
    "Your last tool call was not made: its arguments were not a valid JSON object. "
    "Make the call again with valid JSON."
)

# Step status of a tool call the gateway refused (HTTP 403, 423, 503).
REFUSALS: dict[type[McpRefused], str] = {
    McpForbidden: "denied",
    McpFrozen: "frozen",
    McpUnavailable: "unavailable",
}


class BoxError(RunnerError):
    """A limit or rule of the box; `code` is reported as the run error."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class Guard:
    def __init__(
        self,
        ctx: RunContext,
        max_steps: int,
        platform: Platform,
        content: Content,
        decisions: Decisions,
    ) -> None:
        self.ctx = ctx
        self.content = content
        self.decisions = decisions
        # Calls of this run that need a person, and results by call of the calls made; a
        # resumed node that holds several calls runs again as a whole.
        self.asked: list[dict[str, Any]] = []
        self.finished: dict[str, str] = {}
        self.max_steps = max_steps
        self.platform = platform
        # How a call that needs a person stops the engine; it must not return an answer.
        self.pause: Callable[[dict[str, Any]], Any] = interrupt
        self.failure: BaseException | None = None
        self._steps = {"model": 0, "tool": 0}
        self._lock = threading.Lock()

    def fail(self, exc: BaseException) -> BaseException:
        with self._lock:
            self.failure = self.failure or exc
            return self.failure

    def check(self) -> None:
        if self.failure is not None:
            raise self.failure

    def _start(self, kind: str) -> int:
        self.check()
        with self._lock:
            self._steps[kind] += 1
            count = self._steps[kind]
        if count > self.max_steps:
            raise self.fail(BoxError("step_limit", f"more than {self.max_steps} {kind} calls"))
        return sum(self._steps.values())

    def model_call(
        self,
        call: Callable[[], ChatResult],
        messages: list[BaseMessage],
        tools: list[dict[str, Any]],
    ) -> ChatResult:
        step = self._start("model")
        try:
            self.ctx.before_model()
        except (RunnerError, AgentFrozen) as exc:
            raise self.fail(exc) from None
        self.platform.event("step_started", step=step, name="model")
        started, status = time.monotonic(), "error"
        try:
            with self.content.step(step, self.ctx.model.name) as stored:
                stored.put("input", convert_to_openai_messages(messages))
                if tools:
                    stored.put("tools", tools)
                result = call()
                message = result.generations[0].message
                stored.put("output", [convert_to_openai_messages(message)])
                self._charge(message)
            status = "ok"
            self.check()
            return result
        finally:
            self._finished(step, started, status=status, name="model")

    def _charge(self, message: BaseMessage) -> None:
        usage = message.usage_metadata if isinstance(message, AIMessage) else None
        if not usage:
            raise self.fail(BoxError("usage_missing", "the model reported no token usage"))
        try:
            self.ctx.record_usage(Usage(usage["input_tokens"], usage["output_tokens"]))
        except RunnerError as exc:
            raise self.fail(exc) from None

    def restore(self, messages: list[BaseMessage]) -> None:
        """Count the steps of the earlier attempts: max_steps is per run."""
        with self._lock:
            self._steps["model"] = sum(isinstance(m, AIMessage) for m in messages)
            self._steps["tool"] = sum(isinstance(m, ToolMessage) for m in messages)

    @property
    def steps(self) -> dict[str, int]:
        return dict(self._steps)

    def resume_steps(self, steps: dict[str, int]) -> None:
        with self._lock:
            self._steps.update(steps)

    def tool_call(self, name: str, args: dict[str, Any], call_id: str | None) -> str:
        step = self._start("tool")
        # A turn, its call id and the arguments: models reuse ids from one turn to the next.
        key = f"{self._steps['model']}:{call_id}:{args_digest(name, args)}"
        if call_id is not None and key in self.finished:
            return self.finished[key]
        self.platform.event("step_started", step=step, tool=name)
        started, outcome = time.monotonic(), {"status": "error"}
        try:
            with self.content.step(step, name) as stored:
                stored.put("arguments", [args])
                result = self._approved_call(name, args, call_id, outcome)
        except GraphInterrupt:
            outcome["status"] = "waiting_approval"
            raise
        finally:
            self._finished(step, started, tool=name, **outcome)
        self.check()
        self.finished[key] = result
        return result

    def _approved_call(
        self, name: str, args: dict[str, Any], call_id: str | None, outcome: dict[str, str]
    ) -> str:
        """Call the tool; a call that needs a person pauses the graph here, and the box that
        continues the run has the answer."""
        request = {"tool": name, "arguments": args, "tool_call_id": call_id}
        decision = None if call_id is None else self.decisions.take(request)
        if decision is None:
            # The model may correct itself; a person must not be asked about a broken call.
            spec = self.ctx.tools.get(name)
            schema = (spec.parameters if spec else None) or {}
            if error := next(iter(Draft202012Validator(schema).iter_errors(args)), None):
                outcome["summary"] = "invalid_arguments"
                raise ToolException(f"wrong arguments, the call was not made: {error.message}")
            result = self._invoke(name, args, outcome)
            if result is not None:
                return result
            if call_id is None:  # nothing to resume by
                raise self.fail(BoxError("approval_required", f"{name} needs an approval"))
            self.asked.append(request)
            # Ends the node. A node that was resumed once still holds that resume value,
            # which was for another call: ask past it.
            while True:
                self.pause(request)
        if decision["status"] != "approved":
            outcome["status"] = "denied"
            return f"A person denied this call, so it was not made. Reason: {decision['reason']}"
        result = self._invoke(name, args, outcome)
        if result is None:
            raise ToolException(SPENT)
        return result

    def _invoke(self, name: str, args: dict[str, Any], outcome: dict[str, str]) -> str | None:
        """One call through the gateway. None if it needs an approval."""
        try:
            result = self.ctx.call_tool(name, args)
        except McpRefused as exc:
            outcome["status"] = REFUSALS.get(type(exc), "error")
            # The gateway's code and rule only, never its message, the arguments or the output.
            if said := " ".join(str(part) for part in (exc.reason, exc.rule) if part):
                outcome["summary"] = said[:200]
            if exc.reason in ("tool_frozen", "writes_frozen"):
                raise ToolException("the tool is closed for now; do not call it again") from None
            if not isinstance(exc, McpForbidden):
                raise self.fail(exc) from None
            if needs_approval(exc):
                return None
            raise ToolException("the call was denied by policy") from None
        except McpError:
            raise ToolException(
                "the tool failed; if it changes anything, its outcome is unknown: "
                "do not report it as not done"
            ) from None
        except AgentFrozen as exc:
            outcome["status"] = "frozen"
            raise self.fail(exc) from None
        except RunnerError as exc:
            raise self.fail(exc) from None
        outcome["status"] = "ok"
        return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)

    def _finished(self, step: int, started: float, **data: str) -> None:
        duration = int((time.monotonic() - started) * 1000)
        self.platform.event("step_finished", step=step, duration_ms=duration, **data)

    def tool(self, name: str) -> BaseTool:
        spec = self.ctx.tools.get(name)
        assert spec is not None

        def call(**args: Any) -> str:
            return self.tool_call(name, args, _CALL_ID.get())

        return GuardedTool.from_function(
            func=call,
            name=name,
            description=spec.description,
            args_schema=spec.parameters or {"type": "object", "properties": {}},
            handle_tool_error=True,
        )


class GuardedTool(StructuredTool):
    """Hands the model's tool call id to the guard: an approval belongs to one call."""

    def run(self, *args: Any, **kwargs: Any) -> Any:
        token = _CALL_ID.set(kwargs.get("tool_call_id"))
        try:
            return super().run(*args, **kwargs)
        finally:
            _CALL_ID.reset(token)


class GuardedChatModel(ChatOpenAI):
    """ChatOpenAI whose every public way of calling (invoke, batch, stream, async, structured
    output) ends in one guarded `_generate`; streaming is off."""

    _guard: Guard = PrivateAttr()

    def __init__(self, guard: Guard, **kwargs: Any) -> None:
        super().__init__(disable_streaming=True, use_responses_api=False, **kwargs)
        self._guard = guard

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        kwargs["extra_headers"] = {**kwargs.get("extra_headers", {}), **trace_headers()}
        for asked in (messages, [*messages, HumanMessage(UNREADABLE)]):
            call = functools.partial(super()._generate, asked, stop, run_manager, **kwargs)
            result = self._guard.model_call(call, asked, kwargs.get("tools") or [])
            message = result.generations[0].message
            if not (isinstance(message, AIMessage) and message.invalid_tool_calls):
                return result
        # LangGraph takes such an answer for the last one: the run would end well, with no text.
        raise self._guard.fail(BoxError("output_invalid", "the model's tool calls are unreadable"))

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        context = contextvars.copy_context()
        call = functools.partial(context.run, self._generate, messages, stop, None, **kwargs)
        return await asyncio.get_running_loop().run_in_executor(None, call)

    def _stream(self, *args: Any, **kwargs: Any) -> Iterator[ChatGenerationChunk]:
        raise NotImplementedError("streaming is not available in a box")

    def _astream(self, *args: Any, **kwargs: Any) -> AsyncIterator[ChatGenerationChunk]:
        raise NotImplementedError("streaming is not available in a box")
