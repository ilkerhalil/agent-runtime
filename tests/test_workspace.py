"""RTM-08: the clone under /work, and a git server that lets a box write only its own branch."""

import shutil
import subprocess
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from fake_git import GitServer, git
from fakes import RUN_ID, Fakes, load_box_env, tool_call

from agent_box.run import run

OTHER_RUN = "run_" + "b" * 32
WRITE = "card.create_installment"
CODE = """
import subprocess

from langchain_core.messages import AIMessage
from langgraph.graph import END, START, MessagesState, StateGraph


def build_graph(ctx):
    def work(state):
        repo = ctx.workspace
        seen = (repo / "README.md").read_text() + str(sorted(p.name for p in repo.iterdir()))
        (repo / f"notes-{repo.parent.name}.txt").write_text("done")
        BODY
        return {"messages": [AIMessage(seen)]}

    graph = StateGraph(MessagesState)
    graph.add_node("work", work)
    graph.add_edge(START, "work")
    graph.add_edge("work", END)
    return graph.compile()
"""


@pytest.fixture
def server(fakes: Fakes, tmp_path: Path) -> GitServer:
    (tmp_path / "git").mkdir()
    fakes.git = GitServer(tmp_path / "git", "bank/cards", "bank/payments")
    return fakes.git


@pytest.fixture
def coder(agent: Callable[..., Path]) -> Callable[..., Path]:
    def make(body: str = "pass", scope: str = "repo:bank/cards") -> Path:
        path = agent("statement-summary", agent__py=CODE.replace("BODY", body))
        spec = (path / "agent.yaml").read_text(encoding="utf-8")
        spec = spec.replace("data_scopes:\n", f"data_scopes:\n- {scope}\n")
        (path / "agent.yaml").write_text(spec, encoding="utf-8")
        return path

    return make


def start(fakes: Fakes, box: Any, digest: str, work: Path, run_id: str = RUN_ID) -> None:
    values = fakes.box_env(digest, work, RUN_ID=run_id, RUN_TOKEN=fakes.run_token(run_id=run_id))
    assert run(load_box_env(values), box.provider.get_tracer("test"), box.stop, heartbeat=0.2)


def test_the_box_clones_shallow_and_pushes_to_its_own_branch(box, coder, server) -> None:
    before = server.refs("bank/cards")

    box(coder())

    result = box.fakes.results[0]
    assert result["status"] == "completed" and result["result"].startswith("second")
    after = server.refs("bank/cards")
    assert after["refs/heads/main"] == before["refs/heads/main"]
    assert set(after) == {"refs/heads/main", f"refs/heads/agent/{RUN_ID}"}
    assert server.show("bank/cards", f"agent/{RUN_ID}:notes-work.txt") == "done"
    clone = box.work / "repo"
    assert git(clone, "rev-list", "--count", "HEAD") == "2"  # its commit on a depth 1 clone
    assert "x-agent-grant" not in (clone / ".git/config").read_text(encoding="utf-8")


def test_a_run_that_changes_nothing_pushes_nothing(box, coder, server) -> None:
    box(coder('(repo / f"notes-{repo.parent.name}.txt").unlink()'))

    assert box.fakes.results[0]["status"] == "completed"
    assert list(server.refs("bank/cards")) == ["refs/heads/main"]


def test_code_that_switches_to_main_still_writes_only_the_agent_branch(box, coder, server) -> None:
    before = server.refs("bank/cards")["refs/heads/main"]
    body = """subprocess.run("git checkout -B main && git add -A && git -c user.name=a "
                       "-c user.email=a@b commit -m x", shell=True, cwd=repo, check=True)"""

    box(coder(body))

    assert server.refs("bank/cards")["refs/heads/main"] == before
    assert server.show("bank/cards", f"agent/{RUN_ID}:notes-work.txt") == "done"


@pytest.mark.parametrize(
    "refspec",
    ["HEAD:refs/heads/main", "+HEAD:refs/heads/main", "HEAD:refs/heads/agent/" + OTHER_RUN,
     "HEAD:refs/tags/v1", ":refs/heads/main", f":refs/heads/agent/{RUN_ID}"],
)  # fmt: skip
def test_the_server_refuses_other_refs_with_the_box_s_own_credential(
    box, coder, server, fakes: Fakes, tmp_path: Path, refspec: str
) -> None:
    box(coder())  # publishes the manifest, so that a grant can be asked for, and agent/<run>
    before = server.refs("bank/cards")
    envelope = fakes.envelope()
    clone = tmp_path / "attack"
    shutil.copytree(box.work / "repo", clone)
    (clone / "evil").write_text("x", encoding="utf-8")
    git(clone, "add", "evil")
    git(clone, "commit", "-m", "evil")
    headers = [f"Authorization: Bearer {fakes.run_token(run_id=RUN_ID)}",
               f"x-agent-grant: {envelope['grant']['token']}"]  # fmt: skip
    options = [o for h in headers for o in ("-c", f"http.extraHeader={h}")]

    pushed = subprocess.run(
        ["git", *options, "push", f"{fakes.url}/git/bank/cards.git", refspec],
        cwd=clone,
        capture_output=True,
        text=True,
    )

    assert pushed.returncode != 0 and "agent pushes may" in pushed.stderr, pushed.stderr
    assert server.refs("bank/cards") == before


def test_two_runs_on_one_repository_do_not_touch_each_other(box, coder, server, tmp_path) -> None:
    fakes = box.fakes
    digest = fakes.publish(coder())
    before = server.refs("bank/cards")["refs/heads/main"]

    with ThreadPoolExecutor(2) as pool:
        list(
            pool.map(
                lambda item: start(fakes, box, digest, tmp_path / item[0], item[1]),
                [("one", RUN_ID), ("two", OTHER_RUN)],
            )
        )

    assert [r["status"] for r in fakes.results] == ["completed", "completed"]
    refs = server.refs("bank/cards")
    assert refs["refs/heads/main"] == before
    assert server.show("bank/cards", f"agent/{RUN_ID}:notes-one.txt") == "done"
    assert server.show("bank/cards", f"agent/{OTHER_RUN}:notes-two.txt") == "done"
    for branch, other in ((RUN_ID, "two"), (OTHER_RUN, "one")):
        assert f"notes-{other}.txt" not in server.show("bank/cards", f"agent/{branch}:")


def test_the_scope_names_the_only_repository(box, coder, server, fakes: Fakes, tmp_path) -> None:
    box(coder())
    grant = fakes.envelope()["grant"]["token"]
    other = subprocess.run(
        ["git", "-c", f"http.extraHeader=Authorization: Bearer {fakes.run_token()}",
         "-c", f"http.extraHeader=x-agent-grant: {grant}",
         "ls-remote", f"{fakes.url}/git/bank/payments.git"],
        capture_output=True,
    )  # fmt: skip
    assert other.returncode != 0


@pytest.mark.parametrize(
    "scope", ["repo:bank/cards\n- repo:bank/payments", "repo:cards", "repo:bank/../etc"]
)
def test_only_one_owner_and_repository_is_accepted(box, coder, server, scope: str) -> None:
    result = box(coder(scope=scope))

    assert result["error"]["code"] == "workspace_invalid"


def test_a_repository_the_gateway_refuses_fails_the_run(box, coder, server) -> None:
    result = box(coder(scope="repo:bank/missing"))

    assert (result["status"], result["error"]["code"]) == ("failed", "workspace_unavailable")


def test_a_paused_run_finds_its_files_in_the_next_box(
    box, agent, server, fakes: Fakes, tmp_path: Path
) -> None:
    # The first node writes a file, then the model asks for a write that needs a person.
    code = """
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition


def build_graph(ctx):
    model = ctx.model.bind_tools(ctx.tools)

    def prepare(state):
        (ctx.workspace / "draft.txt").write_text("draft")
        return {}

    def answer(state):
        files = sorted(p.name for p in ctx.workspace.iterdir())
        reply = model.invoke([*state["messages"], ("system", str(files))])
        return {"messages": [reply]}

    graph = StateGraph(MessagesState)
    graph.add_node("prepare", prepare)
    graph.add_node("answer", answer)
    graph.add_node("tools", ToolNode(ctx.tools))
    graph.add_edge(START, "prepare")
    graph.add_edge("prepare", "answer")
    graph.add_conditional_edges("answer", tools_condition)
    graph.add_edge("tools", "answer")
    return graph.compile()
"""
    path = agent("claim-taksit", agent__py=code)
    spec = (path / "agent.yaml").read_text(encoding="utf-8").replace("type: md", "type: code")
    spec = spec.replace("data_scopes:\n", "data_scopes:\n- repo:bank/cards\n")
    (path / "agent.yaml").write_text(spec, encoding="utf-8")
    digest = fakes.publish(path)
    fakes.approvals.gated = {WRITE}
    fakes.model = lambda messages, tools: (
        {"content": messages[-1]["content"]}
        if any(m["role"] == "tool" for m in messages)
        else tool_call(WRITE, {"amount": 100, "installments": 2})
    )

    start(fakes, box, digest, tmp_path / "first")
    assert server.show("bank/cards", f"agent/{RUN_ID}:draft.txt") == "draft" and not fakes.results
    fakes.approvals.decide("approve")
    start(fakes, box, digest, tmp_path / "second")

    assert fakes.results[0]["status"] == "completed"
    assert "draft.txt" in fakes.results[0]["result"]
