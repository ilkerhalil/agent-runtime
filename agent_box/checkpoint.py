"""LangGraph's checkpoints, kept by platform-api: the box has no database and a paused run's
box is gone. CONTRACTS.md "Approval and pause"; `thread_id` is the run id."""

import base64
from collections.abc import Sequence
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
    writes_sort_key,
)

from .platform import Platform


class PlatformSaver(BaseCheckpointSaver[str]):
    def __init__(self, platform: Platform) -> None:
        super().__init__()
        self.platform = platform

    def _pack(self, value: Any) -> dict[str, str]:
        kind, data = self.serde.dumps_typed(value)
        return {"type": kind, "data": base64.b64encode(data).decode()}

    def _unpack(self, packed: dict[str, str]) -> Any:
        return self.serde.loads_typed((packed["type"], base64.b64decode(packed["data"])))

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        ns = config["configurable"].get("checkpoint_ns", "")
        found = self.platform.checkpoint(ns, get_checkpoint_id(config))
        if found is None:
            return None

        def at(checkpoint_id: str) -> RunnableConfig:
            thread = config["configurable"]["thread_id"]
            return {
                "configurable": {
                    "thread_id": thread,
                    "checkpoint_ns": ns,
                    "checkpoint_id": checkpoint_id,
                }
            }

        writes = sorted(
            found["writes"],
            key=lambda w: writes_sort_key(w["task_path"], w["task_id"], w["idx"]),
        )
        return CheckpointTuple(
            config=at(found["checkpoint_id"]),
            checkpoint=self._unpack(found["checkpoint"]),
            metadata=self._unpack(found["metadata"]),
            parent_config=at(found["parent_id"]) if found["parent_id"] else None,
            pending_writes=[(w["task_id"], w["channel"], self._unpack(w)) for w in writes],
        )

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        ns = config["configurable"].get("checkpoint_ns", "")
        body = {
            "parent_id": config["configurable"].get("checkpoint_id"),
            "checkpoint": self._pack(checkpoint),
            "metadata": self._pack(metadata),
        }
        self.platform.put_checkpoint(f"checkpoints/{checkpoint['id']}", ns, body)
        return {
            "configurable": {
                "thread_id": config["configurable"]["thread_id"],
                "checkpoint_ns": ns,
                "checkpoint_id": checkpoint["id"],
            }
        }

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        body = {
            "task_path": task_path,
            "writes": [
                {"idx": WRITES_IDX_MAP.get(channel, i), "channel": channel, **self._pack(value)}
                for i, (channel, value) in enumerate(writes)
            ],
        }
        path = f"checkpoints/{config['configurable']['checkpoint_id']}/writes/{task_id}"
        self.platform.put_checkpoint(path, config["configurable"].get("checkpoint_ns", ""), body)
