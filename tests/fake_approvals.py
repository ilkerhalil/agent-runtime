"""platform-api's side of "Approval and pause" (checkpoints, :suspend, decisions) and the
gateway rule that goes with it: a gated tool needs an unused approval of exactly this call."""

import json
import threading
from collections.abc import Callable
from typing import Any
from urllib.parse import parse_qs, urlsplit

from platform_contracts import args_digest


class ApprovalPlatform:
    def __init__(self) -> None:
        self.checkpoints: dict[tuple[str, str], dict[str, Any]] = {}
        self.writes: dict[tuple[str, str], dict[tuple[str, int], dict[str, Any]]] = {}
        self.suspends: list[dict[str, Any]] = []
        self.resume: dict[str, Any] | None = None
        self.gated: set[str] = set()
        self.unused: list[str] = []
        self.executed: list[tuple[str, dict[str, Any]]] = []  # calls that reached a gated tool
        self.on_suspend: Callable[[], None] = lambda: None
        self.on_execute: Callable[[], None] = lambda: None
        self.suspend_status = 200
        self._lock = threading.Lock()

    def allow(self, name: str, args: dict[str, Any]) -> bool:
        if name not in self.gated:
            return True
        with self._lock:
            digest = args_digest(name, args)
            if digest not in self.unused:
                return False
            self.unused.remove(digest)
            self.executed.append((name, args))
        self.on_execute()
        return True

    def decide(self, *answers: str) -> None:
        """Answer the last :suspend: "approve", or the reason of a denial, per approval."""
        decisions = []
        asked_for = self.suspends[-1]["approvals"]
        for i, (asked, answer) in enumerate(zip(asked_for, answers, strict=True)):
            digest = args_digest(asked["tool"], asked["arguments"])
            approved = answer == "approve"
            if approved:
                self.unused.append(digest)
            decisions.append(
                {
                    "approval_id": f"apr_{i:032x}",
                    "tool_call_id": asked["tool_call_id"],
                    "tool": asked["tool"],
                    "args_digest": digest,
                    "status": "approved" if approved else "denied",
                    "reason": None if approved else answer,
                }
            )
        self.resume = {"decisions": decisions}

    def route(self, method: str, url: str, body: Any) -> tuple[int, Any]:
        parts = urlsplit(url)
        if parts.path.endswith(":suspend"):
            self.on_suspend()
            if self.suspend_status == 200:
                self.suspends.append(json.loads(json.dumps(body)))
            return self.suspend_status, {"approvals": []}
        query = {k: v[0] for k, v in parse_qs(parts.query, keep_blank_values=True).items()}
        ns = parts.path.split("/checkpoints", 1)[0] + query.get("ns", "")
        path = parts.path.split("/checkpoints", 1)[1].strip("/").split("/")
        with self._lock:
            if method == "GET":
                return self._get(ns, query.get("checkpoint_id"))
            if len(path) == 1:
                self.checkpoints[ns, path[0]] = body
            else:
                stored = self.writes.setdefault((ns, path[0]), {})
                for write in body["writes"]:
                    key = (path[2], write["idx"])
                    if write["idx"] < 0 or key not in stored:
                        stored[key] = write | {"task_id": path[2], "task_path": body["task_path"]}
            return 204, b""

    def _get(self, ns: str, checkpoint_id: str | None) -> tuple[int, Any]:
        ids = [c for n, c in self.checkpoints if n == ns]
        checkpoint_id = checkpoint_id or max(ids, default=None)
        if checkpoint_id not in ids:
            return 404, {"error": {"code": "not_found", "message": "none", "status": 404}}
        return 200, self.checkpoints[ns, checkpoint_id] | {
            "checkpoint_id": checkpoint_id,
            "writes": list(self.writes.get((ns, checkpoint_id), {}).values()),
        }
