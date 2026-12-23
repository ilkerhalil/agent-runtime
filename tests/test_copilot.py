"""RTM-07: `engine: copilot`. The tests marked `image` run the built box-copilot image, locked
down like its pod, because the SDK's native runtime only runs in a container:

docker build --target box-copilot ... -t agent-runtime-box-copilot:test
uv run pytest -m image tests/test_copilot.py
"""

import json
import subprocess
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from fakes import MODEL, STATEMENT, Fakes, tool_call, tool_calls

from runtime_controller.config import Settings
from runtime_controller.k8s import job_manifest
from runtime_controller.provider import BoxSpec

IMAGE = "agent-runtime-box-copilot:test"
NAME = "agent-runtime-copilot-test"
HOST = "fakes.internal"
READ = "card.get_statement"
WRITE = "card.create_installment"
TERMS = {"amount": 1200, "installments": 6}
image = pytest.mark.image


@pytest.fixture
def package(agent: Callable[..., Path]) -> Callable[..., Path]:
    def make(name: str = "claim-triage", engine: str = "copilot") -> Path:
        path = agent(name)
        spec = (path / "agent.yaml").read_text(encoding="utf-8")
        (path / "agent.yaml").write_text(
            spec.replace("engine: langgraph", f"engine: {engine}"), encoding="utf-8"
        )
        return path

    return make


@pytest.mark.parametrize(
    ("name", "env", "code"),
    [
        ("claim-triage", {"LLM_KEY": ""}, "provider_missing"),
        ("claim-triage", {"LLM_BASE_URL": ""}, "provider_missing"),
        ("claim-triage", {"ATTEMPT": "2"}, "resume_unavailable"),
        ("statement-summary", {}, "engine_unsupported"),  # a code agent is a LangGraph graph
    ],
)
def test_the_box_does_not_start_the_engine(box, package, fakes: Fakes, name, env, code) -> None:
    result = box(package(name), **env)

    assert (result["status"], result["error"]["code"]) == ("failed", code)
    assert not any(r[1].endswith("/chat/completions") for r in fakes.requests)


@pytest.mark.parametrize(
    ("engine", "configured", "image_of_the_job"),
    [("copilot", "box-copilot:1", "box-copilot:1"), ("langgraph", "box-copilot:1", "box:1")],
)
def test_the_job_of_a_copilot_package_has_the_copilot_image(
    engine: str, configured: str, image_of_the_job: str
) -> None:
    settings = Settings.model_construct(box_image="box:1", copilot_box_image=configured)
    spec = BoxSpec(
        run_id="run_1",
        tenant="t",
        agent="a",
        env={},
        deadline_seconds=1,
        image=settings.copilot_box_image if engine == "copilot" else None,
    )

    job = job_manifest(settings, spec)

    assert job["spec"]["template"]["spec"]["containers"][0]["image"] == image_of_the_job


@pytest.fixture
def server() -> Iterator[Fakes]:
    fakes = Fakes(bind="0.0.0.0", host=HOST)
    yield fakes
    fakes.close()


class Boxes:
    """Containers of one run, one after the other, each with an empty /work."""

    def __init__(self, fakes: Fakes, package: Path, tmp: Path, network: str) -> None:
        self.fakes = fakes
        self.digest = fakes.publish(package)
        self.tmp = tmp
        self.network = network

    def __call__(self, **changes: Any) -> dict[str, Any] | None:
        values = self.fakes.box_env(self.digest, self.tmp, **changes)
        del values["WORK_DIR"]
        # 768m is the default memory limit of a box pod.
        command = [
            "docker", "run", "--rm", "--name", NAME, "--network", self.network, "--read-only",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--memory", "768m",
            "--tmpfs", "/work:uid=10001", "-e", "HOME=/work", "-e", "TMPDIR=/work",
        ]  # fmt: skip
        for key, value in values.items():
            command += ["-e", f"{key}={value}"]
        before = len(self.fakes.results)
        done = subprocess.run([*command, IMAGE], capture_output=True, text=True, timeout=90)
        assert done.returncode == 0, done.stderr[-3000:]
        print(done.stderr[-3000:])
        return self.fakes.results[-1] if len(self.fakes.results) > before else None


# Copies bytes between a port of the internal network and the same port on the host.
RELAY = """
import socket, sys, threading
def pipe(a, b):
    while data := a.recv(65536):
        b.sendall(data)
    b.shutdown(socket.SHUT_WR)
server = socket.create_server(("0.0.0.0", int(sys.argv[1])))
while True:
    inner, _ = server.accept()
    outer = socket.create_connection(("host.internal", int(sys.argv[1])))
    for pair in ((inner, outer), (outer, inner)):
        threading.Thread(target=pipe, args=pair, daemon=True).start()
"""


def docker(*args: str) -> None:
    subprocess.run(["docker", *args], check=True, capture_output=True)


@pytest.fixture
def network(server: Fakes) -> Iterator[str]:
    """A network with no route out. The one thing a box on it can reach is a relay to the port
    of the fakes: with Docker Desktop an internal network does not reach the host by itself."""
    relay = f"{NAME}-relay"

    def remove() -> None:
        subprocess.run(["docker", "rm", "-f", NAME, relay], capture_output=True)
        subprocess.run(["docker", "network", "rm", NAME], capture_output=True)

    remove()
    port = server.url.rsplit(":", 1)[1]
    try:
        docker("network", "create", "--internal", NAME)
        docker(
            "run", "-d", "--name", relay, "--memory", "64m", "--add-host",
            "host.internal:host-gateway", "python:3.12-slim", "python", "-c", RELAY, port,
        )  # fmt: skip
        docker("network", "connect", "--alias", HOST, NAME, relay)
        yield NAME
    finally:
        remove()


@pytest.fixture
def run_box(server: Fakes, package, tmp_path: Path, network: str) -> Boxes:
    return Boxes(server, package("claim-taksit"), tmp_path, network)


def chats(fakes: Fakes) -> list[dict[str, Any]]:
    return [r[3] for r in fakes.requests if r[1] == "/v1/chat/completions"]


def results_seen(fakes: Fakes) -> list[str]:
    return [m["content"] for m in chats(fakes)[-1]["messages"] if m["role"] == "tool"]


def scripted(*turn: tuple[str, dict[str, Any]]) -> Callable[..., dict[str, Any]]:
    """One turn with these calls, then an answer made of the tool results."""

    def answer(messages: list[dict[str, Any]], tools: list[str]) -> dict[str, Any]:
        results = [str(m["content"]) for m in messages if m["role"] == "tool"]
        return {"content": " | ".join(results)} if results else tool_calls(*turn)

    return answer


def alias(name: str) -> str:
    return name.replace(".", "_")


@image
def test_every_call_goes_through_the_box(server: Fakes, run_box: Boxes) -> None:
    server.model = scripted((alias(READ), {}))

    result = run_box()

    assert result is not None and result["status"] == "completed", result
    assert str(STATEMENT["period_debt"]) in result["result"]
    assert result["cost_usd"] == pytest.approx(2 * (100 * 1.0 + 10 * 2.0) / 1e6)
    first = chats(server)[0]
    offered = {t["function"]["name"] for t in first["tools"]}
    assert offered == {alias(name) for name in server.manifest.tools}  # type: ignore[union-attr]
    assert first["model"] == MODEL
    system = first["messages"][0]["content"]
    assert "GitHub Copilot" not in system
    sent = [r[2]["authorization"] for r in server.requests if r[1] == "/v1/chat/completions"]
    assert set(sent) == {"Bearer sk-run-key"}
    assert any(r[1] == "/mcp" and r[3]["method"] == "tools/call" for r in server.requests)
    spans = b"".join(server.spans)
    assert b"execute_tool" in spans and b"invoke_agent" in spans and b"chat" in spans


@image
@pytest.mark.parametrize(
    "call",
    [("bash", {"command": "id", "description": "x"}), ("kb_search_all", {})],
    ids=["shell", "unlisted-tool"],
)
def test_a_tool_outside_the_manifest_does_not_run(server: Fakes, run_box: Boxes, call) -> None:
    server.model = scripted(call)

    result = run_box()

    assert result is not None and result["status"] == "completed", result
    assert "Denied by preToolUse hook" in results_seen(server)[0]
    assert not any(r[1] == "/mcp" and r[3]["method"] == "tools/call" for r in server.requests)


@image
@pytest.mark.parametrize(
    ("env", "code"),
    [({"MAX_STEPS": "3"}, "step_limit"), ({"BUDGET_USD": "0.0002"}, "budget_exceeded")],
)
def test_the_limits_of_the_box_hold(server: Fakes, run_box: Boxes, env, code) -> None:
    server.model = lambda messages, tools: tool_call(alias(READ))

    result = run_box(**env)

    assert result is not None and result["status"] == "failed", result
    assert result["error"]["code"] == code


@image
def test_a_freeze_stops_the_run(server: Fakes, run_box: Boxes) -> None:
    server.model = scripted((alias(READ), {}))
    server.on_tool = lambda: setattr(server, "frozen", True)
    server.tool_delay = 2.1

    result = run_box()

    assert result is not None and result["status"] == "frozen", result


@image
@pytest.mark.parametrize("answer", ["approve", "musteri vazgecti"])
def test_a_paused_session_is_finished_by_the_next_box(
    server: Fakes, run_box: Boxes, answer: str
) -> None:
    server.approvals.gated = {WRITE}
    server.model = scripted((alias(READ), {}), (alias(WRITE), TERMS))

    assert run_box() is None
    assert server.approvals.executed == []
    [suspended] = server.approvals.suspends
    assert [(a["tool"], a["arguments"]) for a in suspended["approvals"]] == [(WRITE, TERMS)]
    server.approvals.decide(answer)
    result = run_box(ATTEMPT=2)

    assert result is not None and result["status"] == "completed", result
    approved = answer == "approve"
    assert server.approvals.executed == ([(WRITE, TERMS)] if approved else [])
    read, written = results_seen(server)
    assert str(STATEMENT["period_debt"]) in read
    assert str(STATEMENT["period_debt"] if approved else answer) in written
    assert len(chats(server)) == 2
    reads = [r for r in server.requests if r[1] == "/mcp" and r[3]["method"] == "tools/call"]
    assert [r[3]["params"]["name"] for r in reads].count(READ) == 1

    third = run_box(ATTEMPT=3)  # a resumed session is never resumed again

    assert third is not None and third["error"]["code"] == "resume_unavailable"


@image
def test_an_output_schema_gets_one_correction(
    server: Fakes, package, tmp_path: Path, network: str
) -> None:
    path = package("claim-taksit")
    spec = (path / "agent.yaml").read_text(encoding="utf-8")
    schema = {"type": "object", "required": ["ok"]}
    (path / "agent.yaml").write_text(
        f"{spec.rstrip()}\noutput_schema: {json.dumps(schema)}\n", encoding="utf-8"
    )
    answers = iter(["no json", '{"ok": true}'])
    server.model = lambda messages, tools: {"content": next(answers)}

    result = Boxes(server, path, tmp_path, network)()

    assert result is not None and result["result"] == {"ok": True}, result
