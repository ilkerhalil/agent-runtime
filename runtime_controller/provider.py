"""Where boxes run. The first implementation is the Kubernetes Job (`k8s.py`)."""

from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Protocol

Phase = Literal["pending", "running", "succeeded", "failed"]


@dataclass(frozen=True)
class BoxSpec:
    run_id: str
    tenant: str
    agent: str
    env: dict[str, str]  # no secrets
    deadline_seconds: int
    attempt: int = 1
    image: str | None = None  # instead of the configured box image


@dataclass(frozen=True)
class BoxState:
    run_id: str
    attempt: int
    phase: Phase
    reason: str | None
    created_at: datetime | None
    started: bool  # it has its secrets and may run
    deleting: bool
    holds_key: bool  # its LLM key is not yet known to be deleted

    @property
    def ended(self) -> bool:
        return self.phase in ("succeeded", "failed")


class SandboxProvider(Protocol):
    """One box per run and attempt: a paused run continues in a new one."""

    def create(self, spec: BoxSpec) -> bool:
        """Make the box without starting it. False if that attempt already has one."""

    def start(self, run_id: str, attempt: int, secrets: dict[str, str]) -> None:
        """Hand the box its secrets and let it run. Safe to repeat."""

    def get(self, run_id: str, attempt: int) -> BoxState | None: ...

    def of_run(self, run_id: str) -> list[BoxState]:
        """All attempts of the run, the latest last."""

    def list(self) -> list[BoxState]: ...

    def release(self, run_id: str, attempt: int) -> None:
        """The key is deleted: the box may be removed."""

    def delete(self, run_id: str, attempt: int) -> None:
        """Stop the box. It stays visible as `deleting` until released and its pod is gone."""
