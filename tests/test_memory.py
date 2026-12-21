from __future__ import annotations

from fastapi.testclient import TestClient

from agent_runtime import memory
from agent_runtime.app import app, connect
from agent_runtime.engine import execute_run


class FakeGateway:
    def __init__(self):
        self.calls = []

    def complete(self, trace_id, agent, manifest, messages):
        self.calls.append([dict(m) for m in messages])
        return {"message": {"role": "assistant", "content": "Yanıt: " + str(messages[-1].get("content")),
                            "tool_calls": []},
                "usage": {"prompt_tokens": 10, "completion_tokens": 5}, "model": manifest.get("model")}

    def call_tool(self, *args, **kwargs):  # pragma: no cover - read-only test
        raise AssertionError("tool should not be called")


class FakeOps:
    def register_run(self, run): pass
    def set_status(self, trace_id, status, tainted=False): pass
    def emit_spans(self, trace_id, spans): pass


def _seed_run(tmp_path, monkeypatch, trace, session_id=None):
    monkeypatch.setenv("RUNTIME_DB", str(tmp_path / "runtime.db"))
    con = connect()
    con.execute(
        "INSERT INTO run (trace_id,agent,version,package_digest,status,created_at,session_id) VALUES (?,?,?,?,?,?,?)",
        (trace, "claim-triage", "1.0.0", "sha256:" + "e" * 64, "sirada", 1.0, session_id),
    )
    con.commit()
    con.close()


def test_session_history_and_memory_persist_across_runs(tmp_path, monkeypatch):
    _seed_run(tmp_path, monkeypatch, "t1", "s1")
    gateway, ops = FakeGateway(), FakeOps()
    manifest = {"tools": ["card.ekstre_getir"], "risk_level": 0, "model": "kurum-ici"}
    execute_run(connect, "t1", gateway, ops, agent="claim-triage", manifest=manifest,
                prompt="Sen bir agentsın.", input_text="Kartımın ekstre borcu ne kadar?",
                environment="pilot", on_behalf={"type": "employee", "id": "ayse"},
                pilot_group=None, session_id="s1")
    con = connect()
    assert memory.list_sessions(con, "s1")[0]["messages_count"] == 2
    assert [m["role"] for m in memory.get_history(con, "s1", "claim-triage")] == ["user", "assistant"]
    con.close()

    _seed_run(tmp_path, monkeypatch, "t2", "s1")
    execute_run(connect, "t2", gateway, ops, agent="claim-triage", manifest=manifest,
                prompt="Sen bir agentsın.", input_text="Peki son ödeme tarihi?",
                environment="pilot", on_behalf={"type": "employee", "id": "ayse"},
                pilot_group=None, session_id="s1")
    second_messages = gateway.calls[-1]
    assert [m["role"] for m in second_messages] == ["system", "user", "assistant", "user"]
    assert second_messages[1]["content"] == "Kartımın ekstre borcu ne kadar?"
    assert second_messages[2]["content"].startswith("Yanıt:")
    assert second_messages[-1]["content"] == "Peki son ödeme tarihi?"

    # explicit memory is injected into the system prompt and exposed by the API
    client = TestClient(app)
    put = client.put("/v1/sessions/s1/memory", json={"agent": "claim-triage", "key": "dil", "value": "kısa"})
    assert put.status_code == 200 and put.json()["value"] == "kısa"
    _seed_run(tmp_path, monkeypatch, "t3", "s1")
    execute_run(connect, "t3", gateway, ops, agent="claim-triage", manifest=manifest,
                prompt="Sen bir agentsın.", input_text="Üçüncü soru",
                environment="pilot", on_behalf={"type": "employee", "id": "ayse"},
                pilot_group=None, session_id="s1")
    system_prompt = gateway.calls[-1][0]["content"]
    assert "## Session memory" in system_prompt and "- dil: kısa" in system_prompt
    session = client.get("/v1/sessions/s1").json()
    assert session["agents"][0]["agent"] == "claim-triage"
    assert session["agents"][0]["messages_count"] == 6
    assert session["memory"][0]["key"] == "dil"
    messages = client.get("/v1/sessions/s1/messages", params={"agent": "claim-triage"}).json()["messages"]
    assert len(messages) == 6 and messages[-1]["content"] == "Yanıt: Üçüncü soru"
    assert client.delete("/v1/sessions/s1/memory/dil", params={"agent": "claim-triage"}).status_code == 200
    deleted = client.delete("/v1/sessions/s1").json()
    assert deleted["deleted_sessions"] == 1 and deleted["deleted_memory"] == 0
    assert client.get("/v1/sessions/s1").json()["agents"] == []


def test_transcript_drops_tool_and_system_messages():
    raw = [
        {"role": "system", "content": "gizli sistem"},
        {"role": "user", "content": "soru"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1"}]},
        {"role": "tool", "name": "card.ekstre_getir", "content": '{"result":{"card":"0000"}}'},
        {"role": "assistant", "content": "yanıt"},
    ]
    assert memory.transcript(raw) == [
        {"role": "user", "content": "soru"},
        {"role": "assistant", "content": "yanıt"},
    ]
