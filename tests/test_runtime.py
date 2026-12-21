from __future__ import annotations

import json
import threading

from agent_runtime.app import cancel_run, connect
from agent_runtime.clients import GatewayError
from agent_runtime.engine import execute_run, resume_run


class FakeGateway:
    def __init__(self):
        self.calls = []

    def complete(self, trace_id, agent, manifest, messages):
        self.calls.append(("model", agent, len(messages)))
        if any(m.get("role") == "tool" for m in messages):
            return {"message": {"role": "assistant", "content": "Ekstre borcunuz 12.450 TL, son ödeme 28 Aralık.", "tool_calls": []},
                    "usage": {"prompt_tokens": 120, "completion_tokens": 30}, "model": manifest.get("model")}
        return {"message": {"role": "assistant", "content": None,
                            "tool_calls": [{"id": "call_1", "name": "card.ekstre_getir", "arguments": {}}]},
                "usage": {"prompt_tokens": 140, "completion_tokens": 20}, "model": manifest.get("model")}

    def call_tool(self, trace_id, agent, manifest, tool, args, context):
        self.calls.append(("tool", tool, args))
        return {"decision": "allow", "rule": None, "tool": tool, "fields": ["donem_borcu", "son_odeme"],
                "result": {"donem_borcu": "12.450 TL", "son_odeme": "28 Aralık"}, "args_digest": "sha256:" + "d" * 64}


class FakeOps:
    def __init__(self):
        self.registered = None
        self.spans = None
        self.status = None

    def register_run(self, run):
        self.registered = run

    def set_status(self, trace_id, status, tainted=False):
        self.status = (trace_id, status)

    def emit_spans(self, trace_id, spans):
        self.spans = (trace_id, spans)


def _prepare(tmp_path, monkeypatch, trace="tkp_rt", cancel=0):
    monkeypatch.setenv("RUNTIME_DB", str(tmp_path / "runtime.db"))
    con = connect()
    con.execute(
        "INSERT INTO run (trace_id,agent,version,package_digest,status,cancel_requested,created_at) VALUES (?,?,?,?,?,?,?)",
        (trace, "claim-triage", "1.0.0", "sha256:" + "e" * 64, "sirada", cancel, 1.0),
    )
    con.commit()
    con.close()
    return trace


def test_run_loop_uses_gateway_only_and_emits_trace(tmp_path, monkeypatch):
    trace = _prepare(tmp_path, monkeypatch)
    gateway, ops = FakeGateway(), FakeOps()
    execute_run(
        connect, trace, gateway, ops, agent="claim-triage",
        manifest={"tools": ["card.ekstre_getir", "kb.search"], "risk_level": 0, "model": "kurum-ici"},
        prompt="Sen bir agentsın.", input_text="Kartımın ekstre borcu ne kadar?",
        environment="pilot", on_behalf={"type": "employee", "id": "ayse"}, pilot_group=None,
    )
    con = connect()
    row = con.execute("SELECT * FROM run WHERE trace_id=?", (trace,)).fetchone()
    con.close()
    assert row["status"] == "tamamlandi"
    assert "12.450 TL" in row["result"]
    assert row["steps"] == 2
    assert gateway.calls[0][0] == "model" and gateway.calls[1] == ("tool", "card.ekstre_getir", {})
    assert gateway.calls[2][0] == "model"
    names = [s["name"] for s in ops.spans[1]]
    assert "agent.run" in names and "model.complete" in names and "tool.card.ekstre_getir" in names
    assert ops.status == (trace, "tamamlandi")


def test_approval_pauses_and_resume_continues_with_one_time_id(tmp_path, monkeypatch):
    trace = _prepare(tmp_path, monkeypatch, trace="tkp_approval")

    class ApprovalGateway:
        def __init__(self):
            self.approval_ids = []
            self.tools = 0

        def complete(self, trace_id, agent, manifest, messages):
            if messages[-1].get("role") == "tool":
                return {"message": {"role": "assistant", "content": "Taksit planı açıldı: aylık 2.000 TL.", "tool_calls": []},
                        "usage": {"prompt_tokens": 100, "completion_tokens": 20}, "model": "stub"}
            return {"message": {"role": "assistant", "content": None,
                                "tool_calls": [{"id": "call_t", "name": "card.taksitlendir", "arguments": {"harcama": 12000, "taksit": 6}}]},
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20}, "model": "stub"}

        def call_tool(self, trace_id, agent, manifest, tool, args, context, approval_id=None):
            self.tools += 1
            if not approval_id:
                raise GatewayError(409, {"decision": "approval_required", "rule": "2", "message": "onay istiyor",
                                         "args_digest": "sha256:" + "f" * 64, "tool": tool, "args": args})
            self.approval_ids.append(approval_id)
            return {"decision": "allow", "rule": None, "tool": tool, "fields": ["plan", "aylik"],
                    "result": {"plan": "12.000 TL 6 taksit", "aylik": "2.000 TL"}}

    gateway, ops = ApprovalGateway(), FakeOps()
    execute_run(connect, trace, gateway, ops, agent="claim-taksit",
                manifest={"tools": ["card.taksitlendir"], "risk_level": 2, "model": "stub"},
                prompt="p", input_text="Bu harcamayı 6 taksite böl", environment="pilot",
                on_behalf={"type": "employee", "id": "ayse"}, pilot_group=None, session_id="s-approval")
    con = connect()
    row = con.execute("SELECT * FROM run WHERE trace_id=?", (trace,)).fetchone()
    con.close()
    assert row["status"] == "onay_bekliyor"
    assert json.loads(row["approval_json"])["tool"] == "card.taksitlendir" and row["state_json"]
    assert gateway.tools == 1

    assert resume_run(connect, trace, gateway, ops, approval_id="apr_test123") is True
    con = connect()
    row = con.execute("SELECT * FROM run WHERE trace_id=?", (trace,)).fetchone()
    con.close()
    assert row["status"] == "tamamlandi"
    assert "2.000 TL" in row["result"]
    assert gateway.approval_ids == ["apr_test123"]
    assert not row["state_json"]
    con = connect()
    session_row = con.execute("SELECT messages_json FROM session WHERE session_id=? AND agent=?",
                              ("s-approval", "claim-taksit")).fetchone()
    con.close()
    assert session_row is not None
    assert json.loads(session_row["messages_json"]) == [
        {"role": "user", "content": "Bu harcamayı 6 taksite böl"},
        {"role": "assistant", "content": "Taksit planı açıldı: aylık 2.000 TL."},
    ]


def test_cancel_while_model_call_is_in_flight_stops_before_tool(tmp_path, monkeypatch):
    trace = _prepare(tmp_path, monkeypatch, trace="tkp_midflight")
    started, release = threading.Event(), threading.Event()

    class SlowGateway:
        def __init__(self):
            self.model_calls = 0
            self.tool_calls = 0

        def complete(self, trace_id, agent, manifest, messages):
            self.model_calls += 1
            started.set()
            assert release.wait(2), "test did not release the slow model call"
            return {"message": {"role": "assistant", "content": None,
                                "tool_calls": [{"id": "call_slow", "name": "card.ekstre_getir", "arguments": {}}]},
                    "usage": {"prompt_tokens": 90, "completion_tokens": 10}, "model": "slow"}

        def call_tool(self, *a, **k):
            self.tool_calls += 1
            raise AssertionError("tool must not run after cancel during model call")

    gateway, ops = SlowGateway(), FakeOps()
    thread = threading.Thread(target=execute_run, args=(
        connect, trace, gateway, ops), kwargs={
        "agent": "claim-triage", "manifest": {"tools": ["card.ekstre_getir"], "risk_level": 0, "model": "slow"},
        "prompt": "p", "input_text": "Kartımın ekstre borcu ne kadar?", "environment": "pilot",
        "on_behalf": {"type": "employee", "id": "ayse"}, "pilot_group": None,
    })
    thread.start()
    assert started.wait(2), "model call never started"
    cancelled = cancel_run(trace)
    assert cancelled["status"] == "iptal_edildi" and cancelled["cancel_requested"] is True
    release.set()
    thread.join(timeout=3)
    assert not thread.is_alive()
    con = connect()
    row = con.execute("SELECT * FROM run WHERE trace_id=?", (trace,)).fetchone()
    con.close()
    assert row["status"] == "iptal_edildi" and row["steps"] == 1
    assert gateway.model_calls == 1 and gateway.tool_calls == 0
    assert ops.status == (trace, "iptal_edildi")
    assert [s["name"] for s in ops.spans[1]] == ["model.complete", "agent.run"]


def test_cancelled_run_never_calls_gateway(tmp_path, monkeypatch):
    trace = _prepare(tmp_path, monkeypatch, trace="tkp_cancel", cancel=1)

    class ExplodingGateway:
        def complete(self, *a, **k):
            raise AssertionError("gateway must not be called for a cancelled run")

        def call_tool(self, *a, **k):
            raise AssertionError("gateway must not be called for a cancelled run")

    ops = FakeOps()
    execute_run(connect, trace, ExplodingGateway(), ops, agent="claim-triage", manifest={"tools": []},
                prompt="p", input_text="x", environment="pilot", on_behalf={}, pilot_group=None)
    con = connect()
    row = con.execute("SELECT * FROM run WHERE trace_id=?", (trace,)).fetchone()
    con.close()
    assert row["status"] == "iptal_edildi"
    assert [s["name"] for s in ops.spans[1]] == ["agent.run"]
