"""CONTRACTS.md "Content": the box stores what was said and done, and its spans hold only the
addresses."""

import json
import time
from pathlib import Path

from fakes import MODEL, RUN_ID, STATEMENT, Fakes, load_box_env, tool_call

from agent_box.run import run

WRITE = "card.create_installment"


def spans(box, operation: str) -> list:
    return [s for s in box.spans.get_finished_spans() if s.name == operation]


def stored(fakes: Fakes, ref: str) -> dict:
    prefix = f"content://{RUN_ID}/"
    assert ref.startswith(prefix)
    return fakes.content[ref.removeprefix(prefix)]


def test_each_span_holds_the_address_of_what_it_saw_and_did(box, agent) -> None:
    box(agent())

    fakes = box.fakes
    chats = sorted(spans(box, "chat"), key=lambda s: s.start_time)
    sent = [r[3] for r in fakes.requests if r[1] == "/v1/chat/completions"]
    for span, request in zip(chats, sent, strict=True):
        body = stored(fakes, span.attributes["gen_ai.input.messages_ref"])
        assert body["name"] == MODEL
        # The whole list the model saw, not only what is new.
        assert [m["role"] for m in body["items"]] == [m["role"] for m in request["messages"]]
        assert stored(fakes, span.attributes["gen_ai.output.messages_ref"])["items"]
    (tool,) = spans(box, "execute_tool")
    arguments = stored(fakes, tool.attributes["gen_ai.tool.call.arguments_ref"])
    result = stored(fakes, tool.attributes["gen_ai.tool.call.result_ref"])
    assert (arguments["items"], arguments["name"]) == ([{}], "card.get_statement")
    assert result["items"] == [STATEMENT]
    assert any(key.endswith("/tools") for key in fakes.content)
    exported = json.dumps([dict(s.attributes) for s in box.spans.get_finished_spans()])
    assert str(STATEMENT["period_debt"]) not in exported


def test_a_store_that_fails_does_not_fail_the_run_and_leaves_no_address(box, agent) -> None:
    box.fakes.content_status = 503

    result = box(agent())

    assert result["status"] == "completed"
    assert not any(k.endswith("_ref") for s in box.spans.get_finished_spans() for k in s.attributes)


def test_a_slow_store_does_not_slow_the_run_and_is_waited_for_at_the_end(box, agent) -> None:
    box.fakes.content_delay = 0.4
    at_tool: list[float] = []
    box.fakes.on_tool = lambda: at_tool.append(time.monotonic())
    started = time.monotonic()

    box(agent())

    assert at_tool[0] - started < 1.0  # three writes of 0.4 s each were queued before
    order = [r[1] for r in box.fakes.requests]
    writes = [i for i, path in enumerate(order) if path.startswith("/content/")]
    assert len(writes) == len(box.fakes.content) == 8
    assert max(writes) < next(
        i
        for i, path in enumerate(order)
        if path.startswith("/platform/") and path.endswith("/result")
    )


def test_a_paused_run_writes_before_suspend_and_its_step_ids_do_not_repeat(
    box, agent, tmp_path: Path
) -> None:
    fakes = box.fakes
    fakes.content_delay = 0.2
    fakes.approvals.gated = {WRITE}
    fakes.model = lambda messages, tools: (
        {"content": "ok"} if messages[-1]["role"] == "tool" else tool_call(WRITE, {"amount": 1})
    )
    digest = fakes.publish(agent("claim-taksit"))

    def one_box(work: str) -> list[str]:
        env = load_box_env(fakes.box_env(digest, tmp_path / work))
        assert run(env, box.provider.get_tracer("test"), box.stop, heartbeat=0.2)
        return [r[1] for r in fakes.requests]

    order = one_box("first")
    suspend = next(i for i, path in enumerate(order) if path.endswith(":suspend"))
    assert max(i for i, p in enumerate(order) if p.startswith("/content/")) < suspend
    first = len(fakes.content)
    fakes.approvals.decide("approve")

    puts = [p for p in one_box("second") if p.startswith("/content/")]
    assert len(puts) == len(set(puts)) == len(fakes.content) > first
