"""A call that needs a person: how the box recognises it, asks, and reads the answer."""

from typing import Any

from docket_runner import McpRefused, RunPaused
from platform_contracts import args_digest

# The tool result of a call whose approval is spent: an approval covers one attempt at the call,
# so the box cannot know whether an earlier one reached the tool, and does not ask again.
SPENT = (
    "The approved call may or may not have been made earlier and was not repeated now. "
    "Do not assume either; say that a person has to check."
)


class Paused(RunPaused):
    """The run waits for a person; `requests` is what :suspend takes."""

    def __init__(self, requests: list[dict[str, Any]]) -> None:
        super().__init__("the run waits for an approval", requests[0]["tool_call_id"] or "")
        self.requests = requests


def needs_approval(exc: McpRefused) -> bool:
    """The one place that reads how the gateway says that a person must approve a call."""
    return exc.reason == "approval_required"


class Decisions:
    """What people decided about the calls of the last pause, each usable once."""

    def __init__(self, resume: dict[str, Any] | None) -> None:
        self._open: dict[tuple[str, str], dict[str, Any]] = {
            (d["tool_call_id"], d["args_digest"]): d for d in (resume or {}).get("decisions", [])
        }

    def _key(self, request: dict[str, Any]) -> tuple[str, str]:
        return request["tool_call_id"], args_digest(request["tool"], request["arguments"])

    def find(self, request: dict[str, Any]) -> dict[str, Any] | None:
        return self._open.get(self._key(request))

    def take(self, request: dict[str, Any]) -> dict[str, Any] | None:
        return self._open.pop(self._key(request), None)
