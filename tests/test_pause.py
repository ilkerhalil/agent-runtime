"""RTM-06: a run that needs a person stops, its box ends, and a new box finishes it."""

import hashlib
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fakes import CATALOG, TRACEPARENT, Fakes, load_box_env, tool_call, tool_calls

from agent_box.approval import SPENT
from agent_box.run import run

WRITE = "card.create_installment"
READ = "card.get_statement"
TERMS = {"amount": 1200, "installments": 6}
ROOT = Path(__file__).resolve().parents[1]


def model(*turn: tuple[str, dict[str, Any]]) -> Callable[..., dict[str, Any]]:
    """One turn with these calls, then an answer made of the tool results."""

    def answer(messages: list[dict[str, Any]], tools: list[str]) -> dict[str, Any]:
        results = [m["content"] for m in messages if m["role"] == "tool"]
        return {"content": " | ".join(results)} if results else tool_calls(*turn)

    return answer


@pytest.fixture(params=["md", "code"])
def package(request: pytest.FixtureRequest, agent: Callable[..., Path]) -> Path:
    path = agent("claim-taksit")
    if request.param == "code":
        spec = (path / "agent.yaml").read_text(encoding="utf-8")
        (path / "agent.yaml").write_text(spec.replace("type: md", "type: code"), encoding="utf-8")
        code = (CATALOG / "agents/statement-summary/agent.py").read_text(encoding="utf-8")
        (path / "agent.py").write_text(code, encoding="utf-8")
    return path


class Runs:
    """Boxes of one run, one after the other, each with an empty /work."""

    def __init__(self, fakes: Fakes, box: Any, tmp: Path, package: Path) -> None:
        self.fakes = fakes
        self.tmp = tmp
        self.digest = fakes.publish(package)
        self.tracer = box.provider.get_tracer("test")
        self.stop = box.stop
        self.boxes = 0
        fakes.approvals.gated = {WRITE}
        fakes.model = model((WRITE, TERMS))

    def env(self, **changes: Any) -> dict[str, str]:
        self.boxes += 1
        return self.fakes.box_env(self.digest, self.tmp / f"work{self.boxes}", **changes)

    def box(self, **changes: Any) -> None:
        env = load_box_env(self.env(**changes))
        assert run(env, self.tracer, self.stop, heartbeat=0.2)

    def process(self) -> subprocess.Popen[bytes]:
        """The box as its own process, as the image starts it."""
        env = self.env() | {"TRACEPARENT": TRACEPARENT, "PATH": os.environ["PATH"]}
        return subprocess.Popen([sys.executable, "-m", "agent_box"], env=env, cwd=ROOT)

    def model_calls(self) -> int:
        return sum(r[1] == "/v1/chat/completions" for r in self.fakes.requests)

    def tool_results_seen(self) -> list[str]:
        body = [r[3] for r in self.fakes.requests if r[1] == "/v1/chat/completions"][-1]
        return [m["content"] for m in body["messages"] if m["role"] == "tool"]

    def reached(self, name: str) -> int:
        return sum(
            r[1] == "/mcp" and r[3]["method"] == "tools/call" and r[3]["params"]["name"] == name
            for r in self.fakes.requests
        )

    def last(self) -> tuple[str, str | None]:
        result = self.fakes.results[-1]
        return result["status"], (result["error"] or {}).get("code")


@pytest.fixture
def runs(box, fakes: Fakes, tmp_path: Path, package: Path) -> Runs:
    return Runs(fakes, box, tmp_path, package)


def test_the_box_ends_while_waiting_and_the_next_one_repeats_nothing(runs: Runs) -> None:
    fakes = runs.fakes
    fakes.model = model((READ, {}), (WRITE, TERMS))

    runs.box()

    # The box is done: it asked, posted no result and nothing was written.
    (suspend,) = fakes.approvals.suspends
    assert suspend["approvals"] == [{"tool": WRITE, "arguments": TERMS, "tool_call_id": "c2"}]
    assert suspend["cost_usd"] == pytest.approx(0.00012)
    assert not fakes.results and not fakes.approvals.executed
    assert fakes.attestations[-1]["outcome"] == "paused"
    assert (runs.model_calls(), runs.reached(READ), runs.reached(WRITE)) == (1, 1, 1)

    fakes.approvals.decide("approve")
    runs.box(ATTEMPT=2)

    assert runs.last() == ("completed", None)
    assert fakes.approvals.executed == [(WRITE, TERMS)]
    # Audit sees two parts of one run.
    first, second = fakes.attestations[-2:]
    assert (first["run_id"], second["outcome"]) == (second["run_id"], "ok")
    assert (first.get("attempt"), second.get("attempt")) == (1, 2)
    # One more model call and one more write; the finished read was not repeated.
    assert (runs.model_calls(), runs.reached(READ), runs.reached(WRITE)) == (2, 1, 2)
    assert len(runs.tool_results_seen()) == 2
    assert fakes.results[-1]["cost_usd"] == pytest.approx(0.00012)  # this attempt only
    # A new grant for the new box.
    grants = {
        hashlib.sha256(r[2]["x-agent-grant"].encode()).hexdigest()
        for r in fakes.requests
        if r[1] == "/mcp" and r[3]["method"] == "tools/call"
    }
    assert len([r for r in fakes.requests if "/resolve" in r[1]]) == 2 and len(grants) == 2


def test_a_person_is_not_asked_about_a_call_with_wrong_arguments(runs: Runs) -> None:
    turns = iter([tool_calls((WRITE, {"amount": "çok"})), tool_calls((WRITE, TERMS))])
    runs.fakes.model = lambda messages, tools: next(turns)

    runs.box()

    # The model saw what was wrong and corrected itself; only the right call reached the gateway.
    assert "the call was not made" in runs.tool_results_seen()[0]
    assert runs.reached(WRITE) == 1
    (suspend,) = runs.fakes.approvals.suspends
    assert suspend["approvals"][0]["arguments"] == TERMS


def test_a_denial_reaches_the_model_as_the_tool_result(runs: Runs) -> None:
    runs.box()
    runs.fakes.approvals.decide("Tutar müşteriyle teyit edilmedi")

    runs.box()

    assert runs.last() == ("completed", None)
    (seen,) = runs.tool_results_seen()
    assert "Tutar müşteriyle teyit edilmedi" in seen and "was not made" in seen
    assert runs.reached(WRITE) == 1 and not runs.fakes.approvals.executed


def test_two_calls_that_need_approval_in_one_turn(runs: Runs) -> None:
    other = {"amount": 300, "installments": 3}
    runs.fakes.model = model((WRITE, TERMS), (WRITE, other))
    runs.box()
    (suspend,) = runs.fakes.approvals.suspends
    assert [a["tool_call_id"] for a in suspend["approvals"]] == ["c1", "c2"]

    runs.fakes.approvals.decide("hayır", "approve")
    runs.box()

    assert runs.last() == ("completed", None)
    assert runs.fakes.approvals.executed == [(WRITE, other)]
    first, second = runs.tool_results_seen()
    assert "hayır" in first and "12450" in second


@pytest.mark.parametrize("how", ["resolve", "revocations"])
def test_an_agent_frozen_in_the_meantime_does_not_continue(runs: Runs, how: str) -> None:
    runs.box()
    runs.fakes.approvals.decide("approve")
    if how == "resolve":
        runs.fakes.resolve_status = 423
    else:
        runs.fakes.frozen = True

    runs.box()

    assert runs.last() == ("frozen", "agent_frozen")
    assert (runs.model_calls(), runs.reached(WRITE)) == (1, 1)
    assert not runs.fakes.approvals.executed


def test_max_steps_counts_the_earlier_attempts(runs: Runs) -> None:
    runs.box(MAX_STEPS=1)
    runs.fakes.approvals.decide("approve")

    runs.box(MAX_STEPS=1)

    assert runs.last() == ("failed", "step_limit")
    assert runs.model_calls() == 1


def test_a_suspend_that_platform_api_refuses_fails_the_run(runs: Runs) -> None:
    runs.fakes.approvals.suspend_status = 422

    runs.box()

    assert runs.last() == ("failed", "suspend_failed")


def test_a_box_killed_before_suspend_asks_again_without_model_calls(runs: Runs) -> None:
    box = runs.process()
    runs.fakes.approvals.on_suspend = lambda: (box.kill(), box.wait())
    assert box.wait(timeout=60) != 0
    runs.fakes.approvals.on_suspend = lambda: None

    runs.box()

    assert runs.fakes.approvals.suspends[-1]["approvals"][0]["tool_call_id"] == "c1"
    assert (runs.model_calls(), runs.reached(WRITE)) == (1, 1)


@pytest.mark.parametrize("when", ["before the write", "after the write"])
def test_the_write_happens_once_when_the_resumed_box_is_killed(runs: Runs, when: str) -> None:
    fakes = runs.fakes
    runs.box()
    fakes.approvals.decide("approve")
    box = runs.process()

    def die(*_: Any) -> None:
        box.kill()
        box.wait()

    if when == "before the write":
        # The gateway never gets the call: the box dies while it asks for the grant.
        resolve = fakes.envelope
        fakes.envelope = lambda: (die(), resolve())[1]  # type: ignore[method-assign]
    else:
        fakes.approvals.on_execute = die
    assert box.wait(timeout=60) < 0
    assert len(fakes.approvals.executed) == (0 if when == "before the write" else 1)
    if when == "before the write":
        fakes.envelope = resolve  # type: ignore[method-assign]
    fakes.approvals.on_execute = lambda: None

    runs.box()

    assert runs.last() == ("completed", None)
    assert fakes.approvals.executed == [(WRITE, TERMS)]
    (seen,) = runs.tool_results_seen()
    assert (seen == SPENT) == (when == "after the write")
    assert len(fakes.approvals.suspends) == 1  # no second approval is asked


def test_a_later_identical_write_needs_its_own_approval(runs: Runs) -> None:
    def twice(messages: list[dict[str, Any]], tools: list[str]) -> dict[str, Any]:
        done = sum(m["role"] == "tool" for m in messages)
        return tool_call(WRITE, TERMS) if done < 2 else {"content": "ok"}

    runs.fakes.model = twice
    runs.box()
    runs.fakes.approvals.decide("approve")

    runs.box()

    assert runs.fakes.approvals.executed == [(WRITE, TERMS)]
    assert len(runs.fakes.approvals.suspends) == 2 and not runs.fakes.results


def test_the_step_event_says_the_call_waits_for_a_person(runs: Runs) -> None:
    runs.box()

    (event,) = [
        e["data"]
        for e in runs.fakes.events
        if e["type"] == "step_finished" and e["data"].get("tool") == WRITE
    ]
    assert (event["status"], event["summary"]) == ("waiting_approval", "approval_required 2")
