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
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from langchain_core.tools import BaseTool, StructuredTool, ToolException
from langchain_openai import ChatOpenAI
from pydantic import PrivateAttr

from .platform import Platform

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
    def __init__(self, ctx: RunContext, max_steps: int, platform: Platform) -> None:
        self.ctx = ctx
        self.max_steps = max_steps
        self.platform = platform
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

    def model_call(self, call: Callable[[], ChatResult]) -> ChatResult:
        step = self._start("model")
        try:
            self.ctx.before_model()
        except (RunnerError, AgentFrozen) as exc:
            raise self.fail(exc) from None
        self.platform.event("step_started", step=step, name="model")
        started, status = time.monotonic(), "error"
        try:
            result = call()
            message = result.generations[0].message
            usage = message.usage_metadata if isinstance(message, AIMessage) else None
            if not usage:
                raise self.fail(BoxError("usage_missing", "the model reported no token usage"))
            try:
                self.ctx.record_usage(Usage(usage["input_tokens"], usage["output_tokens"]))
            except RunnerError as exc:
                raise self.fail(exc) from None
            status = "ok"
            self.check()
            return result
        finally:
            self._finished(step, started, status, name="model")

    def tool_call(self, name: str, args: dict[str, Any]) -> str:
        step = self._start("tool")
        self.platform.event("step_started", step=step, tool=name)
        started, status, why = time.monotonic(), "error", {}
        try:
            result = self.ctx.call_tool(name, args)
            status = "ok"
        except McpRefused as exc:
            status = REFUSALS.get(type(exc), "error")
            # The gateway's code and rule only, never its message, the arguments or the output.
            if said := " ".join(str(part) for part in (exc.reason, exc.rule) if part):
                why = {"summary": said[:200]}
            if not isinstance(exc, McpForbidden):
                raise self.fail(exc) from None
            if exc.decision == "approval_required":
                # Pause and resume is phase 2: the run cannot wait for an approval yet.
                error = BoxError("approval_required", f"{name} needs an approval")
                raise self.fail(error) from None
            raise ToolException("the call was denied by policy") from None
        except McpError:
            raise ToolException("the tool failed") from None
        except AgentFrozen as exc:
            status = "frozen"
            raise self.fail(exc) from None
        except RunnerError as exc:
            raise self.fail(exc) from None
        finally:
            self._finished(step, started, status, tool=name, **why)
        self.check()
        return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)

    def _finished(self, step: int, started: float, status: str, **data: str) -> None:
        duration = int((time.monotonic() - started) * 1000)
        self.platform.event("step_finished", step=step, status=status, duration_ms=duration, **data)

    def tool(self, name: str) -> BaseTool:
        spec = self.ctx.tools.get(name)
        assert spec is not None

        def call(**args: Any) -> str:
            return self.tool_call(name, args)

        return StructuredTool.from_function(
            func=call,
            name=name,
            description=spec.description,
            args_schema=spec.parameters or {"type": "object", "properties": {}},
            handle_tool_error=True,
        )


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
        call = functools.partial(super()._generate, messages, stop, run_manager, **kwargs)
        return self._guard.model_call(call)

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
