"""GTW-12: search over the granted tools, and calls through it that are like direct ones."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fakes import Fakes, load_box_env, tool_call

from agent_box.run import run
from agent_box.tool_search import rank, tokenize

READ = "card.get_statement"
WRITE = "card.create_installment"
TERMS = {"amount": 1200, "installments": 6}
SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["amount", "installments"],
    "properties": {"amount": {"type": "number"}, "installments": {"type": "integer"}},
}


@pytest.mark.parametrize(
    ("written", "indexed"),
    [
        ("IŞIKLAR", "ışık"),
        ("İADE", "iade"),
        ("isik", "Işık"),
        ("ekstremi", "ekstre"),
        ("kurları", "kuru"),
        ("şubeler", "sube"),
        ("getStatement", "get_statement"),
    ],
)
def test_turkish_words_meet(written: str, indexed: str) -> None:
    assert rank(written, {"a": indexed, "b": "başka"}) == ["a"]


def test_dolar_keeps_its_letters() -> None:
    assert tokenize("dolar") == ["dolar"]


def test_the_rarer_word_decides() -> None:
    documents = {
        "card.get_statement": "kart ekstre özeti",
        "card.block": "kart kapatır",
        "card.limit": "kart limiti",
    }
    assert rank("kartımın ekstresi", documents)[0] == "card.get_statement"
    assert rank("hava durumu", documents) == []


def turns(*calls: tuple[str, dict[str, Any]]) -> Callable[..., dict[str, Any]]:
    """One call per model turn, then the last tool result as the answer."""

    def model(messages: list[dict[str, Any]], tools: list[str]) -> dict[str, Any]:
        results = [m["content"] for m in messages if m["role"] == "tool"]
        if len(results) < len(calls):
            answer = tool_call(*calls[len(results)])
            answer["tool_calls"][0]["id"] = f"c{len(results) + 1}"
            return answer
        return {"content": results[-1]}

    return model


def through(name: str, arguments: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    return "call_tool", {"name": name, "arguments": arguments}


def reached(fakes: Fakes) -> list[tuple[str, dict[str, Any]]]:
    return [
        (r[3]["params"]["name"], r[3]["params"]["arguments"])
        for r in fakes.requests
        if r[1] == "/mcp" and r[3]["method"] == "tools/call"
    ]


def model_requests(fakes: Fakes) -> list[dict[str, Any]]:
    return [r[3] for r in fakes.requests if r[1] == "/v1/chat/completions"]


def offered(fakes: Fakes) -> list[str]:
    return [t["function"]["name"] for t in model_requests(fakes)[0]["tools"]]


def seen(fakes: Fakes) -> list[str]:
    return [m["content"] for m in model_requests(fakes)[-1]["messages"] if m["role"] == "tool"]


@pytest.fixture
def strict(fakes: Fakes) -> Fakes:
    """The gateway's tools have descriptions and a schema."""
    mcp = fakes.mcp

    def described(body: Any) -> tuple[int, Any]:
        status, reply = mcp(body)
        if body["method"] == "tools/list":
            for tool in reply["result"]["tools"]:
                if tool["name"] == WRITE:
                    tool |= {"description": "Harcamayı taksitlendirir", "inputSchema": SCHEMA}
                if tool["name"] == READ:
                    tool["description"] = "Kart ekstresini getirir"
        return status, reply

    fakes.mcp = described  # type: ignore[method-assign]
    return fakes


@pytest.mark.parametrize("over", [None, 2])
def test_off_unless_more_tools_than_the_setting(box, agent, over: int | None) -> None:
    changes = {} if over is None else {"TOOL_SEARCH_OVER": over}

    assert box(agent("claim-taksit"), **changes)["status"] == "completed"

    names = offered(box.fakes)
    assert "search_tools" not in names and READ in names and len(names) <= 2


def test_search_finds_only_granted_tools_and_the_call_is_like_a_direct_one(
    box, agent, strict: Fakes
) -> None:
    strict.model = turns(("search_tools", {"query": "ekstre taksit"}), through(READ, {}))

    result = box(agent("claim-triage"), TOOL_SEARCH_OVER=0)

    assert result["status"] == "completed" and "12450" in result["result"]
    assert offered(strict) == ["search_tools", "call_tool"]
    # The gateway also offers the installment tool, which this agent is not granted.
    found = json.loads(seen(strict)[0])
    assert [t["name"] for t in found["tools"]] == [READ]
    assert reached(strict) == [(READ, {})]
    steps = [(e["type"], e["data"].get("tool")) for e in strict.events]
    assert ("step_finished", READ) in steps and ("step_finished", "call_tool") not in steps
    (span,) = [s for s in box.spans.get_finished_spans() if s.name == "execute_tool"]
    assert span.attributes["gen_ai.tool.name"] == READ


@pytest.mark.parametrize(
    ("name", "arguments", "said"),
    [
        (WRITE, {"amount": "çok"}, '"required": ["amount", "installments"]'),
        ("kb.search", {}, "there is no tool"),
    ],
)
def test_a_wrong_call_is_answered_without_the_gateway(
    box, agent, strict: Fakes, name: str, arguments: dict[str, Any], said: str
) -> None:
    strict.model = turns(through(name, arguments))

    assert box(agent("claim-taksit"), TOOL_SEARCH_OVER=0)["status"] == "completed"

    assert said in seen(strict)[0]
    assert not reached(strict) and not strict.approvals.suspends


def test_approval_names_the_real_tool_and_the_resumed_box_makes_the_call(
    box, agent, strict: Fakes, tmp_path: Path
) -> None:
    strict.approvals.gated = {WRITE}
    strict.model = turns(("search_tools", {"query": "taksit"}), through(WRITE, TERMS))
    package = agent("claim-taksit")

    digest = strict.publish(package)

    def one_box(number: int) -> None:
        env = strict.box_env(digest, tmp_path / f"work{number}", TOOL_SEARCH_OVER=0)
        assert run(load_box_env(env), box.provider.get_tracer("test"), box.stop, heartbeat=0.2)

    one_box(1)
    (suspend,) = strict.approvals.suspends
    assert suspend["approvals"] == [{"tool": WRITE, "arguments": TERMS, "tool_call_id": "c2"}]
    strict.approvals.decide("approve")
    one_box(2)

    assert strict.results[-1]["status"] == "completed"
    assert strict.approvals.executed == [(WRITE, TERMS)]
