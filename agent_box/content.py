"""Messages, arguments and results go to the content store, their addresses into the spans
(CONTRACTS.md "Content").

Writing happens on one background thread, so it neither slows nor stops a run. A span gets a
`*_ref` only for a write that succeeded: the exporter, which also runs in the background, adds
the addresses when it sends the span.
"""

import contextlib
import contextvars
import queue
import sys
import threading
import time
import uuid
from collections.abc import Iterator, Sequence
from concurrent.futures import Future, TimeoutError
from typing import Any

from opentelemetry.context import Context
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from platform_content_client import ContentClient, Part

PENDING_WRITES = 200
FLUSH_SECONDS = 15.0
REFS = {
    "input": "gen_ai.input.messages_ref",
    "output": "gen_ai.output.messages_ref",
    "arguments": "gen_ai.tool.call.arguments_ref",
    "result": "gen_ai.tool.call.result_ref",
}

Writes = list[tuple[str, "Future[str | None]"]]


class Step:
    """The content of one model or tool call."""

    def __init__(self, content: "Content", number: int, name: str) -> None:
        # Unique also after a resume, where the numbers of the lost box repeat.
        self.id = f"{number:03d}-{uuid.uuid4().hex[:12]}"
        self.name = name
        self.writes: Writes = []
        self._content = content

    def put(self, part: Part, items: Sequence[Any]) -> None:
        written = self._content.write(self.id, part, items, self.name)
        if part in REFS:  # the trace contract has no attribute for `tools`
            self.writes.append((REFS[part], written))


_STEP: contextvars.ContextVar[Step | None] = contextvars.ContextVar("content_step", default=None)


class Content:
    def __init__(self, client: ContentClient) -> None:
        self._client = client
        self._queue: queue.Queue[tuple[Any, ...]] = queue.Queue(PENDING_WRITES)
        self._failed = False
        threading.Thread(target=self._send, daemon=True).start()

    @contextlib.contextmanager
    def step(self, number: int, name: str) -> Iterator[Step]:
        """Spans that start in here are of this step."""
        step = Step(self, number, name)
        token = _STEP.set(step)
        try:
            yield step
        finally:
            _STEP.reset(token)

    def result(self, value: Any) -> None:
        """For a tool handler, which runs inside its step."""
        if step := _STEP.get():
            step.put("result", [value])

    def write(
        self, step_id: str, part: Part, items: Sequence[Any], name: str
    ) -> "Future[str | None]":
        """Queue one write. The future holds the address, or None if it was not written."""
        written: Future[str | None] = Future()
        try:
            self._queue.put_nowait((written, step_id, part, items, name))
        except queue.Full:
            self._lost("too many writes are waiting")
            written.set_result(None)
        return written

    def _lost(self, why: str) -> None:
        if not self._failed:  # once: a store that is down would fill the log
            self._failed = True
            print(f"content not stored: {why}", file=sys.stderr)

    def _send(self) -> None:
        while True:
            written, step_id, part, items, name = self._queue.get()
            try:
                written.set_result(self._client.put(step_id, part, items, name))
            except Exception as exc:  # noqa: BLE001 - a run never fails because of this
                self._lost(type(exc).__name__)
                written.set_result(None)
            finally:
                self._queue.task_done()

    def flush(self, timeout: float = FLUSH_SECONDS) -> None:
        """Wait for the queued writes: before the box ends and before the run token does."""
        deadline = time.monotonic() + timeout
        while self._queue.unfinished_tasks and time.monotonic() < deadline:
            time.sleep(0.02)


class Refs(SpanProcessor):
    """Put before the exporting processor, whose exporter is `self.exporter(...)`."""

    def __init__(self) -> None:
        self._writes: dict[int, Writes] = {}

    def on_start(self, span: Span, parent_context: Context | None = None) -> None:
        step = _STEP.get()
        context = span.get_span_context()
        if step is not None and context is not None and span.name in ("chat", "execute_tool"):
            self._writes[context.span_id] = step.writes

    def exporter(self, inner: SpanExporter) -> SpanExporter:
        return _RefExporter(self._writes, inner)


class _RefExporter(SpanExporter):
    def __init__(self, writes: dict[int, Writes], inner: SpanExporter) -> None:
        self._writes = writes
        self._inner = inner

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        deadline = time.monotonic() + FLUSH_SECONDS
        return self._inner.export([self._with_refs(span, deadline) for span in spans])

    def _with_refs(self, span: ReadableSpan, deadline: float) -> ReadableSpan:
        writes = self._writes.pop(span.context.span_id, None) if span.context else None
        refs = {}
        for attribute, written in writes or []:
            with contextlib.suppress(TimeoutError):
                if ref := written.result(max(0, deadline - time.monotonic())):
                    refs[attribute] = ref
        if not refs:
            return span
        return ReadableSpan(
            name=span.name,
            context=span.context,
            parent=span.parent,
            resource=span.resource,
            attributes={**(span.attributes or {}), **refs},
            events=span.events,
            links=span.links,
            kind=span.kind,
            status=span.status,
            start_time=span.start_time,
            end_time=span.end_time,
            instrumentation_scope=span.instrumentation_scope,
        )

    def shutdown(self) -> None:
        self._inner.shutdown()
