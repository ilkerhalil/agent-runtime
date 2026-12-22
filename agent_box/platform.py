"""platform-api through the gateway: input, events with heartbeat, and the result."""

import contextlib
import queue
import threading
import time
from datetime import UTC, datetime
from typing import Any

import httpx

HEARTBEAT_SECONDS = 20.0
RESULT_ATTEMPTS = 3


class PlatformError(Exception):
    code = "platform_unavailable"


class Platform:
    def __init__(
        self, gateway_url: str, run_id: str, run_token: str, heartbeat: float = HEARTBEAT_SECONDS
    ) -> None:
        self._http = httpx.Client(
            base_url=f"{gateway_url}/platform/v1/runs/{run_id}/",
            headers={"Authorization": f"Bearer {run_token}"},
            timeout=10,
        )
        self._heartbeat = heartbeat
        self._events: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._sender = threading.Thread(target=self._send, daemon=True)
        self._sender.start()

    def input(self) -> dict[str, Any]:
        try:
            value = self._http.get("input").raise_for_status().json()["input"]
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            raise PlatformError("the run input cannot be read") from exc
        if not isinstance(value, dict):
            raise PlatformError("the run input is not an object")
        return value

    def event(self, type_: str, **data: Any) -> None:
        self._events.put({"type": type_, "ts": datetime.now(UTC).isoformat(), "data": data})

    def _send(self) -> None:
        while True:
            try:
                batch = [self._events.get(timeout=self._heartbeat)]
            except queue.Empty:
                # platform-api has no heartbeat endpoint; any event marks the run alive.
                self.event("message_delta", name="heartbeat")
                continue
            while len(batch) < 100 and not self._events.empty():
                batch.append(self._events.get())
            events = [event for event in batch if event is not None]
            if events:
                # Events are best effort; the result is not.
                with contextlib.suppress(httpx.HTTPError):
                    self._http.post("events", json={"events": events})
            if len(events) < len(batch):
                return

    def result(
        self, status: str, result: Any, error: dict[str, str] | None, cost_usd: float
    ) -> bool:
        """Send the queued events, then the result. False if platform-api never answered."""
        self._events.put(None)
        self._sender.join(timeout=5)
        body = {"status": status, "result": result, "error": error, "cost_usd": cost_usd}
        for attempt in range(RESULT_ATTEMPTS):
            try:
                code = self._http.post("result", json=body).status_code
            except httpx.HTTPError:
                code = 0
            # A 4xx is final: for example the run was already closed by a cancel.
            if 200 <= code < 500 and code != 429:
                return True
            time.sleep(attempt + 1)
        return False
