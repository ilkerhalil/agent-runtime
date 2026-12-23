import json
import threading
import time
from pathlib import Path

import httpx
import openai
import pytest
import yaml
from fakes import MODEL, STATEMENT, TRACE_ID, Fakes, answer_from_tool, default_model, tool_call
from platform_contracts import validate_span

from agent_box import env as box_env
from agent_box.run import _status

ANSWER = f"Dönem borcunuz {STATEMENT['period_debt']} TL, son ödeme {STATEMENT['due_date']}."


def calls(fakes: Fakes, path: str) -> list[tuple[str, str, dict, object]]:
    return [r for r in fakes.requests if r[1].partition("?")[0] == path]


@pytest.mark.parametrize("name", ["statement-summary", "claim-triage"])
def test_the_same_job_works_as_code_agent_and_as_md_agent(box, agent, name: str) -> None:
    package = agent(name)
    version = yaml.safe_load((package / "agent.yaml").read_text(encoding="utf-8"))["version"]
    result = box(package)

    assert (result["status"], result["result"], result["error"]) == ("completed", ANSWER, None)
    # 2 model calls, 100 input tokens at 1 USD/M and 10 output tokens at 2 USD/M each.
    assert result["cost_usd"] == pytest.approx(0.00024)
    fakes = box.fakes
    mcp = [r for r in calls(fakes, "/mcp") if r[3]["method"] == "tools/call"]
    assert [r[3]["params"]["name"] for r in mcp] == ["card.get_statement"]
    assert mcp[0][2]["authorization"] == f"Bearer {fakes.run_token()}"
    assert mcp[0][2]["x-agent-grant"]
    model_calls = calls(fakes, "/v1/chat/completions")
    assert model_calls[0][2]["authorization"] == "Bearer sk-run-key"
    assert model_calls[0][3]["model"] == MODEL
    for request in [*model_calls, *mcp]:
        assert request[2]["traceparent"].split("-")[1] == TRACE_ID
    system = model_calls[0][3]["messages"][0]["content"]
    assert ("rules-2026" in system) == (name == "claim-triage")
    assert fakes.attestations[0]["outcome"] == "ok"
    assert fakes.attestations[0]["subject"] == "sub_123"
    resolve = next(r for r in fakes.requests if "/resolve" in r[1])
    assert f"version={version}" in resolve[1] and "subject_type=customer" in resolve[1]
    events = [(e["type"], e["data"].get("tool") or e["data"].get("name")) for e in fakes.events]
    assert ("step_started", "card.get_statement") in events
    assert ("step_finished", "model") in events


def test_the_run_is_traced_as_the_contract_says_without_content(box, agent) -> None:
    box(agent())

    spans = box.spans.get_finished_spans()
    operations = sorted(s.attributes["gen_ai.operation.name"] for s in spans)
    assert operations == ["chat", "chat", "execute_tool", "invoke_agent"]
    for span in spans:
        validate_span(span.attributes)
        assert format(span.context.trace_id, "032x") == TRACE_ID
        text = json.dumps(dict(span.attributes))
        assert ANSWER not in text and "12450" not in text and box.fakes.run_token() not in text


def test_secrets_leave_the_environment(fakes: Fakes, agent, tmp_path: Path) -> None:
    values = fakes.box_env(fakes.publish(agent()), tmp_path)
    loaded = box_env.load(values)

    assert "RUN_TOKEN" not in values and "LLM_KEY" not in values
    assert loaded.llm_key not in repr(loaded) and loaded.run_token not in repr(loaded)


def assert_failed(result: dict, code: str) -> None:
    assert (result["status"], result["error"]["code"]) == ("failed", code)
    assert result["result"] is None


def test_a_package_with_another_digest_does_not_run(box, agent) -> None:
    package = agent()
    digest = box.fakes.publish(package)
    (package / "prompt.md").write_text("changed", encoding="utf-8")
    other = box.fakes.publish(package)
    hexes = [d.removeprefix("sha256:") for d in (digest, other)]
    box.fakes.packages[hexes[0]] = box.fakes.packages[hexes[1]]

    result = box(
        agent("claim-triage"),  # only to publish something; the env below names the bad one
        PACKAGE_DIGEST=digest,
        PACKAGE_REF=f"packages/{hexes[0]}.tar.gz",
        AGENT="statement-summary",
    )

    assert_failed(result, "package_digest_mismatch")
    assert not calls(box.fakes, "/v1/chat/completions")
    assert not any("/resolve" in r[1] for r in box.fakes.requests)


def test_a_signed_manifest_for_another_package_does_not_run(box, agent) -> None:
    package = agent()
    box.fakes.publish(package)
    box.fakes.publish = lambda path, real=box.fakes.publish: _other_manifest(box.fakes, real, path)

    assert_failed(box(package), "package_digest_mismatch")
    assert not calls(box.fakes, "/v1/chat/completions")


def _other_manifest(fakes: Fakes, publish, path: Path) -> str:
    digest = publish(path)
    assert fakes.manifest is not None
    fakes.manifest = fakes.manifest.model_copy(update={"package_digest": "sha256:" + "0" * 64})
    return digest


def test_a_manifest_signed_by_another_key_does_not_run(box, agent) -> None:
    stranger = Fakes()
    stranger.close()

    result = box(agent(), REGISTRY_PUBLIC_KEY=stranger.jwks())

    assert_failed(result, "manifest_rejected")
    assert not calls(box.fakes, "/v1/chat/completions")


def test_frozen_at_resolve(box, agent) -> None:
    box.fakes.resolve_status = 423
    assert box(agent())["status"] == "frozen"


def test_a_freeze_during_the_run_stops_the_next_call(box, agent) -> None:
    box.fakes.on_tool = lambda: setattr(box.fakes, "frozen", True)
    box.fakes.tool_delay = 2.1  # the revocation list is cached for 2 seconds

    result = box(agent())

    assert result["status"] == "frozen"
    assert len(calls(box.fakes, "/v1/chat/completions")) == 1
    assert result["cost_usd"] > 0
    assert box.fakes.attestations[0]["outcome"] == "aborted"


@pytest.mark.parametrize(
    ("status", "code", "run_status", "error"),
    [
        (423, "agent_frozen", "frozen", "agent_frozen"),
        (503, "policy_unavailable", "failed", "mcp_unavailable"),
    ],
)
def test_gateway_refusals_end_the_run(box, agent, status, code, run_status, error) -> None:
    box.fakes.mcp_refusal = (status, code)

    result = box(agent())

    assert (result["status"], result["error"]["code"]) == (run_status, error)
    assert len(calls(box.fakes, "/v1/chat/completions")) == 1


@pytest.mark.parametrize(
    ("message", "status"),
    [
        ("agent is frozen", ("frozen", "agent_frozen")),
        ("model is frozen", ("failed", "model_frozen")),
    ],
)
def test_the_model_gate_says_what_is_frozen(message, status) -> None:
    response = httpx.Response(423, request=httpx.Request("POST", "http://gateway/v1"))
    error = openai.APIStatusError(message, response=response, body=None)
    assert _status(error, stopped=False) == status


@pytest.mark.parametrize(
    ("status", "code", "told"),
    [
        (403, "tool_not_in_grant", "the call was denied by policy"),
        (423, "tool_frozen", "the tool is closed for now; do not call it again"),
        (423, "writes_frozen", "the tool is closed for now; do not call it again"),
    ],
)
def test_a_denied_call_is_told_to_the_model(box, agent, status, code, told) -> None:
    box.fakes.mcp_refusal = (status, code)

    def model(messages, tools):
        if any(m["role"] == "tool" for m in messages):
            return {"content": "yapamam: " + messages[-1]["content"]}
        return tool_call(tools[0])

    box.fakes.model = model
    result = box(agent())

    assert result["status"] == "completed"
    assert result["result"] == "yapamam: " + told
    tool_span = next(s for s in box.spans.get_finished_spans() if s.name == "execute_tool")
    assert tool_span.attributes["platform.policy.decision"] == "deny"


@pytest.mark.parametrize(
    ("http", "code", "rule", "step_status", "summary"),
    [
        (403, "policy_denied", 3, "denied", "policy_denied 3"),
        (403, "tool_not_in_grant", None, "denied", "tool_not_in_grant"),
        (423, "agent_frozen", None, "frozen", "agent_frozen"),
        (
            503,
            "policy_unavailable",
            int("7" * 300),
            "unavailable",
            "policy_unavailable " + "7" * 181,
        ),
        (500, "upstream_error", None, "error", None),
    ],
)
def test_the_step_event_says_why_a_call_was_refused(
    box, agent, http, code, rule, step_status, summary
) -> None:
    box.fakes.mcp_refusal, box.fakes.mcp_rule = (http, code), rule
    box.fakes.model = lambda messages, tools: (
        {"content": "ok"} if any(m["role"] == "tool" for m in messages) else tool_call(tools[0])
    )

    box(agent())

    (event,) = [
        e["data"]
        for e in box.fakes.events
        if e["type"] == "step_finished" and e["data"].get("tool") == "card.get_statement"
    ]
    assert (event["status"], event.get("summary")) == (step_status, summary)
    assert "secret detail" not in json.dumps(box.fakes.events)


@pytest.mark.parametrize("path", ["/packages/", "/resolve", "/input"])
@pytest.mark.parametrize(("code", "status"), [(503, "completed"), (403, "failed")])
def test_an_unanswered_read_is_repeated_and_a_refused_one_is_not(
    box, agent, monkeypatch, path: str, code: int, status: str
) -> None:
    route, answers = box.fakes.route, [code]

    def once(asked, headers, body):
        if path in asked and answers:
            return answers.pop(), {}
        return route(asked, headers, body)

    monkeypatch.setattr(box.fakes, "route", once)
    assert box(agent("statement-summary"))["status"] == status
    assert not answers


@pytest.mark.parametrize("name", ["statement-summary", "claim-triage"])
def test_an_endless_agent_stops_at_the_step_limit(box, agent, name: str) -> None:
    box.fakes.model = lambda messages, tools: tool_call(tools[0])

    assert_failed(box(agent(name), MAX_STEPS=3), "step_limit")
    assert len(calls(box.fakes, "/v1/chat/completions")) == 3


def test_the_time_limit_ends_a_hanging_call(box, agent) -> None:
    box.fakes.model_delay = 5
    started = time.monotonic()

    assert_failed(box(agent(), MAX_SECONDS=1), "time_limit")
    assert time.monotonic() - started < 4


@pytest.mark.parametrize("limit", ["BUDGET_USD", "manifest"])
def test_the_budget_ends_the_run(box, agent, limit: str) -> None:
    package = agent()
    changes = {}
    if limit == "manifest":
        yaml = (package / "agent.yaml").read_text(encoding="utf-8")
        (package / "agent.yaml").write_text(
            yaml.replace("budget_usd_per_run: 0.05", "budget_usd_per_run: 0.0001"),
            encoding="utf-8",
        )
    else:
        changes["BUDGET_USD"] = 0.0001

    result = box(package, **changes)

    assert_failed(result, "budget_exceeded")
    assert result["cost_usd"] == pytest.approx(0.00012)
    assert not calls(box.fakes, "/mcp") or all(
        r[3]["method"] != "tools/call" for r in calls(box.fakes, "/mcp")
    )


def test_a_model_without_a_price_fails(box, agent) -> None:
    assert_failed(box(agent(), MODEL_PRICES="{}"), "model_unpriced")


def _unreadable_call() -> dict:
    turn = tool_call("card.get_statement")
    turn["tool_calls"][0]["function"]["arguments"] = '{"id": '
    return turn


@pytest.mark.parametrize("name", ["statement-summary", "claim-triage"])
def test_an_unreadable_tool_call_is_asked_for_again(box, agent, name: str) -> None:
    turns = iter([_unreadable_call()])
    box.fakes.model = lambda messages, tools: next(turns, None) or default_model(messages, tools)

    result = box(agent(name))

    assert (result["status"], result["result"]) == ("completed", ANSWER)


def test_unreadable_tool_calls_do_not_end_as_an_empty_answer(box, agent) -> None:
    box.fakes.model = lambda messages, tools: _unreadable_call()

    assert_failed(box(agent("claim-triage")), "output_invalid")
    assert len(calls(box.fakes, "/v1/chat/completions")) == 2


def test_output_schema_asks_for_one_correction(box, agent) -> None:
    package = agent()
    with (package / "agent.yaml").open("a", encoding="utf-8") as file:
        file.write("output_schema:\n  type: object\n  required: [debt]\n")
    replies = iter(["düz metin", '```json\n{"debt": 1}\n```'])
    box.fakes.model = lambda messages, tools: {"content": next(replies)}

    result = box(package)

    assert (result["status"], result["result"]) == ("completed", {"debt": 1})


def test_output_schema_fails_after_the_second_wrong_answer(box, agent) -> None:
    package = agent()
    with (package / "agent.yaml").open("a", encoding="utf-8") as file:
        file.write("output_schema:\n  type: object\n  required: [debt]\n")
    box.fakes.model = lambda messages, tools: {"content": "{}"}

    assert_failed(box(package), "output_invalid")
    assert len(calls(box.fakes, "/v1/chat/completions")) == 2


def test_errors_carry_no_content(box, agent, capsys) -> None:
    code = "def build_graph(ctx):\n    raise ValueError('secret customer text')\n"

    result = box(agent(agent__py=code))

    assert_failed(result, "agent_error")
    assert "secret customer" not in json.dumps(result) + capsys.readouterr().err


def test_a_quiet_run_sends_heartbeats(box, agent) -> None:
    box.fakes.model_delay = 0.7

    box(agent())

    assert any(e["data"] == {"name": "heartbeat"} for e in box.fakes.events)


def test_stop_cancels_the_run(box, agent) -> None:
    box.fakes.model_delay = 5
    threading.Timer(0.5, box.stop.set).start()

    result = box(agent())

    assert (result["status"], result["error"]["code"]) == ("cancelled", "cancelled")
    assert box.fakes.attestations[0]["error_code"] == "cancelled"
    assert any(s.name == "invoke_agent" for s in box.spans.get_finished_spans())


# -- a code agent cannot get around the checks by accident ---------------------------------

GRAPH = """
import asyncio

from langchain_core.messages import AIMessage
from langgraph.graph import START, MessagesState, StateGraph

def build_graph(ctx):
    tool = ctx.tools[0]

    def node(state):
{body}

    graph = StateGraph(MessagesState)
    graph.add_node("node", node)
    graph.add_edge(START, "node")
    return graph.compile()
"""


def code(body: str) -> str:
    return GRAPH.format(body="\n".join("        " + line for line in body.strip().splitlines()))


@pytest.mark.parametrize(
    "call",
    [
        "ctx.model.invoke('x')",
        "list(ctx.model.stream('x'))",
        "ctx.model.batch(['x'])",
        "asyncio.run(ctx.model.ainvoke('x'))",
        "ctx.model.bind_tools(ctx.tools).invoke('x')",
        "ctx.model.with_structured_output("
        "{'title': 'A', 'type': 'object', 'properties': {}}).invoke('x')",
        "ctx.model.generate([[]])",
    ],
)
def test_every_way_of_calling_the_model_is_charged(box, agent, call: str) -> None:
    body = f"""
try:
    {call}
except Exception:
    pass
return {{"messages": [AIMessage("done")]}}
"""
    box.fakes.model = lambda messages, tools: {"content": "ok"}
    result = box(agent(agent__py=code(body)), BUDGET_USD=0.00000001)

    assert_failed(result, "budget_exceeded")
    assert result["cost_usd"] > 0


def test_streaming_protocol_cannot_reach_the_model(box, agent) -> None:
    # stream_events v3 goes to _stream even with streaming disabled.
    body = """
try:
    list(ctx.model.stream_events("x", version="v3"))
except NotImplementedError:
    return {"messages": [AIMessage("refused")]}
return {"messages": [AIMessage("called")]}
"""
    result = box(agent(agent__py=code(body)))

    assert result["result"] == "refused"
    assert not calls(box.fakes, "/v1/chat/completions")


@pytest.mark.parametrize(
    "call",
    [
        "tool.invoke({})",
        "asyncio.run(tool.ainvoke({}))",
        "tool.run({})",
        "tool.func()",
    ],
)
def test_every_way_of_calling_a_tool_is_checked(box, agent, call: str) -> None:
    box.fakes.frozen = True
    body = f"""
try:
    {call}
except Exception:
    pass
return {{"messages": [AIMessage("done")]}}
"""
    result = box(agent(agent__py=code(body)))

    assert result["status"] == "frozen"
    assert not [r for r in calls(box.fakes, "/mcp") if r[3]["method"] == "tools/call"]


def test_swallowing_a_refusal_does_not_let_the_agent_go_on(box, agent) -> None:
    body = """
for _ in range(50):
    try:
        ctx.model.invoke("x")
    except Exception:
        pass
return {"messages": [AIMessage("done")]}
"""
    box.fakes.model = lambda messages, tools: {"content": "ok"}

    assert_failed(box(agent(agent__py=code(body)), MAX_STEPS=4), "step_limit")
    assert len(calls(box.fakes, "/v1/chat/completions")) == 4


def test_a_loop_without_model_or_tool_calls_ends(box, agent) -> None:
    source = code('return {"messages": [AIMessage("again")]}').replace(
        'graph.add_edge(START, "node")',
        'graph.add_edge(START, "node")\n    graph.add_edge("node", "node")',
    )
    assert_failed(box(agent(agent__py=source)), "step_limit")


def test_the_agent_cannot_build_its_own_model_client(box, agent) -> None:
    body = """
from langchain_openai import ChatOpenAI
import os
assert "LLM_KEY" not in os.environ and "RUN_TOKEN" not in os.environ
try:
    ChatOpenAI(model="m").invoke("x")
except Exception:
    return {"messages": [AIMessage("refused")]}
return {"messages": [AIMessage("own client")]}
"""
    assert box(agent(agent__py=code(body)))["result"] == "refused"


def test_parallel_tool_calls_are_all_counted(box, agent) -> None:
    def model(messages, tools):
        if any(m["role"] == "tool" for m in messages):
            return {"content": answer_from_tool(messages)}
        reply = tool_call(tools[0])
        reply["tool_calls"] = [reply["tool_calls"][0] | {"id": f"c{i}"} for i in range(5)]
        return reply

    box.fakes.model = model

    assert_failed(box(agent(), MAX_STEPS=3), "step_limit")
    tool_calls = [r for r in calls(box.fakes, "/mcp") if r[3]["method"] == "tools/call"]
    assert len(tool_calls) <= 3
