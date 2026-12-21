"""The run loop: messages -> gateway model -> gateway tool -> repeat.

A tool call that needs human approval suspends the run (`onay_bekliyor`): the loop
state (messages, pending call, context) is stored in `run.state_json`, no model or
tool is called while waiting, and `resume_run` continues from the same pending call
with the one-time approval id.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
import uuid
from typing import Any

import httpx

from . import memory
from .clients import GatewayClient, GatewayError, OpsClient

TERMINAL = {"tamamlandi", "basarisiz", "durduruldu", "iptal_edildi", "reddedildi", "onay_bekliyor"}


def _emit_otel(ops: OpsClient, trace_id: str, spans: list[dict[str, Any]]) -> None:
    """Optional OTLP/HTTP JSON export (GenAI semantic conventions) to OTEL_EXPORTER_OTLP_ENDPOINT."""
    endpoint = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "").rstrip("/")
    if not endpoint or not spans:
        return
    otlp_spans = []
    for s in spans:
        attributes = [{"key": "aplat.trace_id", "value": {"stringValue": trace_id}}]
        for key, value in (s.get("attributes") or {}).items():
            attributes.append({"key": str(key), "value": {"stringValue": str(value)}})
        otlp_spans.append({
            "traceId": trace_id, "spanId": s.get("span_id", ""), "parentSpanId": s.get("parent_span_id") or "",
            "name": s.get("name", "span"), "kind": 1,
            "startTimeUnixNano": str(s.get("start_ns", 0)), "endTimeUnixNano": str(s.get("end_ns", 0)),
            "attributes": attributes,
            "status": {"code": 2 if s.get("status") == "error" else 1},
        })
    try:
        with httpx.Client(timeout=2.0) as client:
            client.post(endpoint + "/v1/traces", json={"resourceSpans": [{"scopeSpans": [{"spans": otlp_spans}]}]})
    except Exception:  # noqa: BLE001 - exporter must not fail the run
        pass


def _finish(
    con: sqlite3.Connection,
    trace_id: str,
    status: str,
    result: str | None,
    error: str | None,
    steps: int,
    approval: dict[str, Any] | None = None,
    state_json: str | None = None,
) -> None:
    con.execute(
        "UPDATE run SET status=?, result=?, error=?, steps=?, approval_json=?, state_json=? WHERE trace_id=?",
        (
            status,
            result,
            error,
            steps,
            json.dumps(approval, ensure_ascii=False) if approval else None,
            state_json,
            trace_id,
        ),
    )
    con.commit()


def _call_tool(gateway: Any, trace_id: str, agent: str, manifest: dict[str, Any],
               tool: str, args: dict[str, Any], context: dict[str, Any], approval_id: str | None) -> dict[str, Any]:
    if approval_id:
        return gateway.call_tool(trace_id, agent, manifest, tool, args, context, approval_id=approval_id)
    return gateway.call_tool(trace_id, agent, manifest, tool, args, context)


def _run_loop(
    con_factory: Any,
    trace_id: str,
    gateway: Any,
    ops: OpsClient,
    *,
    agent: str,
    manifest: dict[str, Any],
    environment: str,
    pilot_group: str | None,
    max_steps: int,
    messages: list[dict[str, Any]],
    context: dict[str, Any],
    steps: int = 0,
    pending: dict[str, Any] | None = None,
    approval_id: str | None = None,
    session_id: str | None = None,
) -> None:
    run_span_id = uuid.uuid4().hex[:16]
    t_run_start = time.time_ns()
    spans: list[dict[str, Any]] = []
    status = "calisiyor"
    result: str | None = None
    error: str | None = None
    approval: dict[str, Any] | None = None
    state: dict[str, Any] | None = None

    # Resume an approval-blocked run: execute the pending call with the approval id first.
    if pending:
        tool_name, args, call_id = pending["name"], pending.get("args") or {}, pending.get("id", "")
        t_start = time.time_ns()
        try:
            payload = _call_tool(gateway, trace_id, agent, manifest, tool_name, args, context, approval_id)
            t_end = time.time_ns()
            spans.append({
                "span_id": uuid.uuid4().hex[:16], "parent_span_id": run_span_id,
                "name": f"tool.{tool_name}", "kind": "tool", "start_ns": t_start, "end_ns": t_end,
                "status": "ok", "attributes": {"tool": tool_name, "decision": "allow",
                                               "gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": tool_name,
                                               "fields": payload.get("fields", [])},
            })
            messages.append({"role": "tool", "tool_call_id": call_id, "name": tool_name,
                             "content": json.dumps(payload, ensure_ascii=False)})
        except GatewayError as exc:
            t_end = time.time_ns()
            body = exc.body
            decision = body.get("decision", "deny")
            spans.append({
                "span_id": uuid.uuid4().hex[:16], "parent_span_id": run_span_id,
                "name": f"tool.{tool_name}", "kind": "tool", "start_ns": t_start, "end_ns": t_end,
                "status": "error", "attributes": {"tool": tool_name, "decision": decision,
                                                  "rule": body.get("rule"), "message": body.get("message")},
            })
            messages.append({"role": "tool", "tool_call_id": call_id, "name": tool_name,
                             "content": json.dumps({"decision": "deny", "rule": body.get("rule"), "message": body.get("message")}, ensure_ascii=False)})

    for _ in range(max(0, max_steps - steps)):
        con = con_factory()
        cancel = con.execute("SELECT cancel_requested FROM run WHERE trace_id=?", (trace_id,)).fetchone()
        con.close()
        if cancel and cancel["cancel_requested"]:
            status = "iptal_edildi"
            break
        steps += 1
        start = time.time_ns()
        try:
            reply = gateway.complete(trace_id, agent, manifest, messages)
        except GatewayError as exc:
            end = time.time_ns()
            status = "durduruldu" if exc.status_code == 403 and exc.body.get("rule") == "6" else "basarisiz"
            error = exc.body.get("message", str(exc))
            spans.append({
                "span_id": uuid.uuid4().hex[:16], "parent_span_id": run_span_id,
                "name": "model.complete", "kind": "model", "start_ns": start, "end_ns": end,
                "status": "error", "attributes": {"model": manifest.get("model"), "decision": "deny", "rule": exc.body.get("rule")},
            })
            break
        end = time.time_ns()
        message = reply.get("message") or {}
        usage = reply.get("usage") or {}
        spans.append({
            "span_id": uuid.uuid4().hex[:16], "parent_span_id": run_span_id,
            "name": "model.complete", "kind": "model", "start_ns": start, "end_ns": end,
            "status": "ok",
            "attributes": {
                "gen_ai.operation.name": "chat",
                "gen_ai.system": "gateway",
                "gen_ai.request.model": reply.get("model", manifest.get("model")),
                "model": reply.get("model", manifest.get("model")),
                "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
                "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
            },
        })
        tool_calls = message.get("tool_calls") or []
        assistant_msg: dict[str, Any] = {"role": "assistant", "content": message.get("content")}
        if tool_calls:
            assistant_msg["tool_calls"] = [
                {
                    "id": c.get("id", "call_" + uuid.uuid4().hex[:8]),
                    "type": "function",
                    "function": {"name": c.get("name", ""), "arguments": json.dumps(c.get("arguments", {}), ensure_ascii=False)},
                }
                for c in tool_calls
            ]
        messages.append(assistant_msg)
        if not tool_calls:
            result = message.get("content")
            status = "tamamlandi"
            break

        stop_loop = False
        for call in tool_calls:
            con = con_factory()
            cancel = con.execute("SELECT cancel_requested FROM run WHERE trace_id=?", (trace_id,)).fetchone()
            con.close()
            if cancel and cancel["cancel_requested"]:
                status = "iptal_edildi"
                stop_loop = True
                break
            tool_name = call.get("name", "")
            args = call.get("arguments", {})
            if not isinstance(args, dict):
                args = {"value": args}
            t_start = time.time_ns()
            try:
                payload = _call_tool(gateway, trace_id, agent, manifest, tool_name, args, context, None)
                t_end = time.time_ns()
                spans.append({
                    "span_id": uuid.uuid4().hex[:16], "parent_span_id": run_span_id,
                    "name": f"tool.{tool_name}", "kind": "tool", "start_ns": t_start, "end_ns": t_end,
                    "status": "ok",
                    "attributes": {"tool": tool_name, "decision": "allow",
                                   "gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": tool_name,
                                   "fields": payload.get("fields", [])},
                })
                messages.append({
                    "role": "tool", "tool_call_id": call.get("id", ""), "name": tool_name,
                    "content": json.dumps(payload, ensure_ascii=False),
                })
            except GatewayError as exc:
                t_end = time.time_ns()
                decision = exc.body.get("decision", "deny")
                spans.append({
                    "span_id": uuid.uuid4().hex[:16], "parent_span_id": run_span_id,
                    "name": f"tool.{tool_name}", "kind": "tool", "start_ns": t_start, "end_ns": t_end,
                    "status": "error" if decision == "deny" else "approval_required",
                    "attributes": {
                        "tool": tool_name, "decision": decision,
                        "rule": exc.body.get("rule"), "message": exc.body.get("message"),
                    },
                })
                if decision == "approval_required":
                    status = "onay_bekliyor"
                    approval = exc.body
                    state = {
                        "messages": messages, "context": context,
                        "pending": {"id": call.get("id", ""), "name": tool_name, "args": args},
                        "steps": steps, "manifest": manifest, "agent": agent,
                        "environment": environment, "max_steps": max_steps,
                        "session_id": session_id,
                    }
                    stop_loop = True
                    break
                messages.append({
                    "role": "tool", "tool_call_id": call.get("id", ""), "name": tool_name,
                    "content": json.dumps({"decision": "deny", "rule": exc.body.get("rule"), "message": exc.body.get("message")}, ensure_ascii=False),
                })
        if stop_loop:
            break

    if status == "calisiyor":
        status = "basarisiz"
        error = error or "max_steps_exceeded"
    con = con_factory()
    cancel = con.execute("SELECT cancel_requested FROM run WHERE trace_id=?", (trace_id,)).fetchone()
    if cancel and cancel["cancel_requested"] and status not in {"onay_bekliyor", "iptal_edildi"}:
        status = "iptal_edildi"
    if session_id and status == "tamamlandi":
        memory.save_transcript(con, session_id, agent, messages)
    spans.append({
        "span_id": run_span_id, "parent_span_id": None, "name": "agent.run", "kind": "control",
        "start_ns": t_run_start, "end_ns": time.time_ns(),
        "status": "ok" if status == "tamamlandi" else ("approval_required" if status == "onay_bekliyor" else "error"),
        "attributes": {"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": agent,
                       "agent": agent, "environment": environment, "steps": steps, "status": status},
    })
    ops.emit_spans(trace_id, spans)
    _emit_otel(ops, trace_id, spans)
    _finish(
        con, trace_id, status, result, error, steps, approval,
        json.dumps(state, ensure_ascii=False) if state else None,
    )
    con.close()
    ops.set_status(trace_id, status)


def execute_run(
    con_factory: Any,
    trace_id: str,
    gateway: GatewayClient,
    ops: OpsClient,
    *,
    agent: str,
    manifest: dict[str, Any],
    prompt: str,
    input_text: str,
    environment: str,
    on_behalf: dict[str, Any],
    pilot_group: str | None,
    max_steps: int = 4,
    model: str | None = None,
    chain: list[str] | None = None,
    session_id: str | None = None,
) -> None:
    manifest = {**manifest, "agent": agent}
    if model:
        manifest["model"] = model
    con = con_factory()
    con.execute("UPDATE run SET status='calisiyor' WHERE trace_id=?", (trace_id,))
    con.commit()
    history = memory.get_history(con, session_id, agent) if session_id else []
    remembered = memory.memory_for(con, session_id, agent) if session_id else {}
    con.close()
    system_content = prompt
    if remembered:
        lines = "\n".join(f"- {key}: {value}" for key, value in sorted(remembered.items()))
        system_content = f"{prompt}\n\n## Session memory\n{lines}"
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_content},
        *history,
        {"role": "user", "content": input_text},
    ]
    context: dict[str, Any] = {
        "environment": environment,
        "on_behalf": on_behalf,
        "pilot_group": pilot_group,
        "chain": chain or [agent],
        "batch_records": 0,
    }
    _run_loop(
        con_factory, trace_id, gateway, ops, agent=agent, manifest=manifest,
        environment=environment, pilot_group=pilot_group, max_steps=max_steps,
        messages=messages, context=context, session_id=session_id,
    )


def resume_run(
    con_factory: Any,
    trace_id: str,
    gateway: GatewayClient,
    ops: OpsClient,
    *,
    approval_id: str,
) -> bool:
    """Continue a run suspended on `onay_bekliyor` with a one-time approval."""
    con = con_factory()
    row = con.execute("SELECT * FROM run WHERE trace_id=?", (trace_id,)).fetchone()
    if row is None or row["status"] != "onay_bekliyor" or not row["state_json"]:
        con.close()
        return False
    state = json.loads(row["state_json"])
    con.execute(
        "UPDATE run SET status='calisiyor', approval_json=NULL, state_json=NULL WHERE trace_id=?",
        (trace_id,),
    )
    con.commit()
    con.close()
    _run_loop(
        con_factory, trace_id, gateway, ops,
        agent=state["agent"], manifest=state["manifest"],
        environment=state.get("environment", "pilot"), pilot_group=state.get("context", {}).get("pilot_group"),
        max_steps=int(state.get("max_steps", 4)), messages=state["messages"], context=state.get("context", {}),
        steps=int(state.get("steps", 0)), pending=state.get("pending"), approval_id=approval_id,
        session_id=state.get("session_id"),
    )
    return True
