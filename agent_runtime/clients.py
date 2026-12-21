"""HTTP clients used by a run. The only tool/model egress is the gateway."""

from __future__ import annotations

from typing import Any

import httpx


class GatewayError(Exception):
    def __init__(self, status_code: int, body: dict[str, Any]):
        self.status_code = status_code
        self.body = body
        super().__init__(f"gateway {status_code}: {body.get('message', body)}")


class GatewayClient:
    def __init__(self, base_url: str, timeout: float = 20.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        with httpx.Client(timeout=self.timeout) as client:
            res = client.post(self.base_url + path, json=payload)
        try:
            body = res.json()
        except ValueError:
            body = {"message": res.text[:300]}
        if res.status_code >= 400:
            raise GatewayError(res.status_code, body)
        return body

    def complete(
        self, trace_id: str, agent: str, manifest: dict[str, Any], messages: list[dict[str, Any]]
    ) -> dict[str, Any]:
        return self._post(
            "/v1/model/complete",
            {"trace_id": trace_id, "agent": agent, "manifest": manifest, "messages": messages},
        )

    def call_tool(
        self,
        trace_id: str,
        agent: str,
        manifest: dict[str, Any],
        tool: str,
        args: dict[str, Any],
        context: dict[str, Any],
        approval_id: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "trace_id": trace_id,
            "agent": agent,
            "manifest": manifest,
            "tool": tool,
            "args": args,
            "context": context,
        }
        if approval_id:
            payload["approval_id"] = approval_id
        return self._post("/v1/tools/call", payload)


class OpsClient:
    """Best-effort trace emission; a trace outage must not stop the agent."""

    def __init__(self, base_url: str, timeout: float = 5.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def register_run(self, run: dict[str, Any]) -> None:
        try:
            with httpx.Client(timeout=self.timeout) as client:
                client.post(self.base_url + "/v1/runs", json=run)
        except Exception:  # noqa: BLE001 - observability must not fail the run
            pass

    def set_status(self, trace_id: str, status: str, tainted: bool = False) -> None:
        try:
            with httpx.Client(timeout=self.timeout) as client:
                client.post(
                    self.base_url + f"/v1/runs/{trace_id}:status",
                    json={"status": status, "tainted": tainted},
                )
        except Exception:  # noqa: BLE001
            pass

    def emit_spans(self, trace_id: str, spans: list[dict[str, Any]]) -> None:
        try:
            with httpx.Client(timeout=self.timeout) as client:
                client.post(self.base_url + "/v1/traces/spans", json={"trace_id": trace_id, "spans": spans})
        except Exception:  # noqa: BLE001
            pass
