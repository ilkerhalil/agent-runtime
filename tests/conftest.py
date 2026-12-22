import shutil
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from fakes import CATALOG, TRACEPARENT, Fakes, load_box_env
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agent_box.content import Refs
from agent_box.run import run


@pytest.fixture
def fakes() -> Iterator[Fakes]:
    server = Fakes()
    yield server
    server.close()


@pytest.fixture
def agent(tmp_path: Path) -> Callable[..., Path]:
    """A copy of a catalog agent, with files replaced or added."""

    def make(name: str = "statement-summary", **files: str) -> Path:
        target = tmp_path / "agents" / name
        shutil.copytree(
            CATALOG / "agents" / name, target, ignore=shutil.ignore_patterns("__pycache__")
        )
        for file, content in files.items():
            (target / file.replace("__", ".")).write_text(content, encoding="utf-8")
        return target

    return make


class Box:
    def __init__(self, fakes: Fakes, work: Path) -> None:
        self.fakes = fakes
        self.work = work
        self.spans = InMemorySpanExporter()
        self.provider = TracerProvider()
        refs = Refs()
        self.provider.add_span_processor(refs)
        # Batched like in the box, so that exporting never holds up the run.
        self.provider.add_span_processor(BatchSpanProcessor(refs.exporter(self.spans)))
        self.stop = threading.Event()

    def __call__(self, package: Path, **changes: Any) -> dict[str, Any]:
        """Run the package in this process and return the result platform-api got."""
        digest = self.fakes.publish(package)
        env = load_box_env(self.fakes.box_env(digest, self.work, **changes))
        assert run(env, self.provider.get_tracer("test"), self.stop, heartbeat=0.2)
        self.provider.force_flush()
        assert len(self.fakes.results) == 1
        return self.fakes.results[0]


@pytest.fixture
def box(fakes: Fakes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Box:
    # agent-runner reads the incoming trace context from the process environment.
    monkeypatch.setenv("TRACEPARENT", TRACEPARENT)
    return Box(fakes, tmp_path / "work")
