"""platform-api through the gateway: input, events with heartbeat, and the result."""

import base64
import contextlib
import json
import queue
import threading
import time
from datetime import UTC, datetime
from typing import Any

import httpx

HEARTBEAT_SECONDS = 20.0
ATTEMPTS = 3
# Tool results of a paused turn, next to LangGraph's checkpoints and under no node's namespace.
FINISHED_NS, FINISHED_ID = "box", "finished-calls"


class PlatformError(Exception):
    code = "platform_unavailable"


class CheckpointTooLarge(PlatformError):
    code = "checkpoint_too_large"


class Platform:
    def __init__(
        self, gateway_url: str, run_id: str, run_token: str, heartbeat: float = HEARTBEAT_SECONDS
    ) -> None:
        self._run = f"{gateway_url}/platform/v1/runs/{run_id}"
        self._http = httpx.Client(
            headers={"Authorization": f"Bearer {run_token}"},
            timeout=10,
        )
        self._heartbeat = heartbeat
        self._events: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._sender = threading.Thread(target=self._send, daemon=True)
        self._sender.start()

    def input(self) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """The run input, and what was decided if this box continues a paused run."""
        try:
            body = self._request("GET", "input").json()
            value, resume = body["input"], body.get("resume")
        except (PlatformError, ValueError, KeyError) as exc:
            raise PlatformError("the run input cannot be read") from exc
        if not isinstance(value, dict):
            raise PlatformError("the run input is not an object")
        return value, resume

    def checkpoint(self, ns: str, checkpoint_id: str | None) -> dict[str, Any] | None:
        params = {"ns": ns} | ({"checkpoint_id": checkpoint_id} if checkpoint_id else {})
        response = self._request("GET", "checkpoints", params=params)
        if response.status_code == 404:
            return None
        found: dict[str, Any] = response.json()
        return found

    def put_checkpoint(self, path: str, ns: str, body: dict[str, Any]) -> None:
        self._request("PUT", path, params={"ns": ns}, json=body)

    def finished_calls(self) -> dict[str, str]:
        """What the paused box saved with `save_finished_calls`."""
        found = self.checkpoint(FINISHED_NS, FINISHED_ID)
        if found is None:
            return {}
        calls: dict[str, str] = json.loads(base64.b64decode(found["checkpoint"]["data"]))
        return calls

    def save_finished_calls(self, calls: dict[str, str]) -> None:
        def pack(value: Any) -> dict[str, str]:
            return {"type": "json", "data": base64.b64encode(json.dumps(value).encode()).decode()}

        body = {"parent_id": None, "checkpoint": pack(calls), "metadata": pack({})}
        self.put_checkpoint(f"checkpoints/{FINISHED_ID}", FINISHED_NS, body)

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        """Retried when platform-api did not answer; only for calls that may be repeated."""
        for attempt in range(ATTEMPTS):
            try:
                response = self._http.request(method, f"{self._run}/{path}", **kwargs)
            except httpx.HTTPError:
                response = None
            if response is not None and response.status_code < 500:
                if response.is_success or (method == "GET" and response.status_code == 404):
                    return response
                break
            time.sleep(attempt + 1)
        if response is not None and response.status_code == 413:
            raise CheckpointTooLarge("the run state is too large to be saved")
        raise PlatformError("the run state cannot be saved or read")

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
                    self._http.post(f"{self._run}/events", json={"events": events})
            if len(events) < len(batch):
                return

    def _flush(self) -> None:
        self._events.put(None)
        self._sender.join(timeout=5)

    def _post_final(self, url: str, body: dict[str, Any]) -> int:
        """The last word of the box, retried. 0 if platform-api never answered."""
        for attempt in range(ATTEMPTS):
            try:
                code = self._http.post(url, json=body).status_code
            except httpx.HTTPError:
                code = 0
            # A 4xx is final: for example the run was already closed by a cancel.
            if 200 <= code < 500 and code != 429:
                return code
            time.sleep(attempt + 1)
        return 0

    def suspend(self, approvals: list[dict[str, Any]], cost_usd: float) -> int:
        """Send the queued events, then ask for the approvals. The HTTP status, or 0."""
        self._flush()
        return self._post_final(
            f"{self._run}:suspend", {"approvals": approvals, "cost_usd": cost_usd}
        )

    def result(
        self, status: str, result: Any, error: dict[str, str] | None, cost_usd: float
    ) -> bool:
        """Send the queued events, then the result. False if platform-api never answered."""
        self._flush()
        body = {"status": status, "result": result, "error": error, "cost_usd": cost_usd}
        return self._post_final(f"{self._run}/result", body) != 0
