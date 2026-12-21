"""agent-runtime HTTP API: start a run, query status, cancel."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import memory
from .clients import GatewayClient, OpsClient
from .engine import TERMINAL, execute_run, resume_run

app = FastAPI(title="agent-runtime", version="0.1.0")


def _db_path() -> str:
    return os.environ.get("RUNTIME_DB", str(os.path.join(os.getcwd(), "agent-runtime.db")))


def connect() -> sqlite3.Connection:
    con = sqlite3.connect(_db_path(), timeout=10)
    con.row_factory = sqlite3.Row
    con.executescript(
        """
        CREATE TABLE IF NOT EXISTS run (
            trace_id TEXT PRIMARY KEY,
            agent TEXT NOT NULL,
            version TEXT NOT NULL,
            package_digest TEXT NOT NULL,
            status TEXT NOT NULL,
            result TEXT,
            error TEXT,
            steps INTEGER NOT NULL DEFAULT 0,
            approval_json TEXT,
            cancel_requested INTEGER NOT NULL DEFAULT 0,
            created_at REAL NOT NULL,
            state_json TEXT,
            session_id TEXT
        );
        """
    )
    columns = [row[1] for row in con.execute("PRAGMA table_info(run)").fetchall()]
    if "state_json" not in columns:
        con.execute("ALTER TABLE run ADD COLUMN state_json TEXT")
    if "session_id" not in columns:
        con.execute("ALTER TABLE run ADD COLUMN session_id TEXT")
    memory.ensure_schema(con)
    return con


def gateway_client() -> GatewayClient:
    return GatewayClient(os.environ.get("GATEWAY_URL", "http://127.0.0.1:8402"))


def ops_client() -> OpsClient:
    return OpsClient(os.environ.get("OPS_URL", "http://127.0.0.1:8404"))


class RunIn(BaseModel):
    trace_id: str
    parent_trace_id: str | None = None
    request_id: str | None = None
    agent: str
    version: str
    package_digest: str
    manifest: dict[str, Any]
    prompt: str
    input: str
    user: dict[str, Any] = Field(default_factory=dict)
    environment: str = "pilot"
    pilot_group: str | None = None
    chain: list[str] = Field(default_factory=list)
    max_steps: int = 4
    model: str | None = None
    session_id: str | None = None


def _row_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "trace_id": row["trace_id"],
        "agent": row["agent"],
        "version": row["version"],
        "package_digest": row["package_digest"],
        "status": row["status"],
        "result": row["result"],
        "error": row["error"],
        "steps": row["steps"],
        "approval": json.loads(row["approval_json"]) if row["approval_json"] else None,
        "cancel_requested": bool(row["cancel_requested"]),
        "session_id": row["session_id"] if "session_id" in row.keys() else None,
    }


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/runs", status_code=202)
def start_run(body: RunIn) -> Any:
    con = connect()
    existing = con.execute("SELECT 1 FROM run WHERE trace_id=?", (body.trace_id,)).fetchone()
    if existing:
        con.close()
        return JSONResponse(status_code=409, content={"error": "trace_already_exists", "trace_id": body.trace_id})
    con.execute(
        "INSERT INTO run (trace_id,agent,version,package_digest,status,created_at,session_id) VALUES (?,?,?,?,?,?,?)",
        (body.trace_id, body.agent, body.version, body.package_digest, "sirada", time.time(), body.session_id),
    )
    con.commit()
    con.close()

    ops = ops_client()
    ops.register_run(
        {
            "trace_id": body.trace_id,
            "parent_trace_id": body.parent_trace_id,
            "request_id": body.request_id,
            "agent": body.agent,
            "version": body.version,
            "package_digest": body.package_digest,
            "environment": body.environment,
            "on_behalf": body.user,
            "chain": body.chain or [body.agent],
            "tainted": False,
            "status": "sirada",
        }
    )
    gateway = gateway_client()
    thread = threading.Thread(
        target=execute_run,
        args=(connect, body.trace_id, gateway, ops),
        kwargs={
            "agent": body.agent,
            "manifest": body.manifest,
            "prompt": body.prompt,
            "input_text": body.input,
            "environment": body.environment,
            "on_behalf": body.user,
            "pilot_group": body.pilot_group,
            "max_steps": body.max_steps,
            "model": body.model,
            "chain": body.chain or [body.agent],
            "session_id": body.session_id,
        },
        daemon=True,
    )
    thread.start()
    return {"trace_id": body.trace_id, "status": "calisiyor"}


@app.get("/v1/runs/{trace_id}")
def get_run(trace_id: str) -> Any:
    con = connect()
    try:
        row = con.execute("SELECT * FROM run WHERE trace_id=?", (trace_id,)).fetchone()
        if row is None:
            return JSONResponse(status_code=404, content={"error": "run_not_found", "trace_id": trace_id})
        return _row_dict(row)
    finally:
        con.close()


class ResumeIn(BaseModel):
    approval_id: str = Field(min_length=1)


@app.post("/v1/runs/{trace_id}/resume", status_code=202)
def resume(trace_id: str, body: ResumeIn) -> Any:
    con = connect()
    try:
        row = con.execute("SELECT * FROM run WHERE trace_id=?", (trace_id,)).fetchone()
        if row is None:
            return JSONResponse(status_code=404, content={"error": "run_not_found", "trace_id": trace_id})
        if row["status"] != "onay_bekliyor":
            return JSONResponse(status_code=409, content={"error": "run_not_waiting_for_approval", "status": row["status"]})
        # Leave status `onay_bekliyor` until resume_run claims it (it checks that state).
        con.execute("UPDATE run SET cancel_requested=0 WHERE trace_id=?", (trace_id,))
        con.commit()
    finally:
        con.close()
    thread = threading.Thread(
        target=resume_run,
        args=(connect, trace_id, gateway_client(), ops_client()),
        kwargs={"approval_id": body.approval_id},
        daemon=True,
    )
    thread.start()
    return {"trace_id": trace_id, "status": "calisiyor"}


class MemoryIn(BaseModel):
    agent: str = "default"
    key: str = Field(min_length=1)
    value: str


@app.get("/v1/sessions/{session_id}")
def get_session(session_id: str) -> dict[str, Any]:
    con = connect()
    try:
        return {
            "session_id": session_id,
            "agents": memory.list_sessions(con, session_id),
            "memory": memory.list_memory(con, session_id),
        }
    finally:
        con.close()


@app.get("/v1/sessions/{session_id}/messages")
def get_session_messages(session_id: str, agent: str) -> Any:
    con = connect()
    try:
        messages = memory.get_session_messages(con, session_id, agent)
        if messages is None:
            return JSONResponse(status_code=404, content={"error": "session_not_found", "session_id": session_id, "agent": agent})
        return {"session_id": session_id, "agent": agent, "messages": messages}
    finally:
        con.close()


@app.delete("/v1/sessions/{session_id}")
def delete_session(session_id: str) -> dict[str, Any]:
    con = connect()
    try:
        deleted = memory.delete_session(con, session_id)
        return {"session_id": session_id, **deleted}
    finally:
        con.close()


@app.get("/v1/sessions/{session_id}/memory")
def get_memory(session_id: str, agent: str | None = None) -> dict[str, Any]:
    con = connect()
    try:
        return {"session_id": session_id, "memory": memory.list_memory(con, session_id, agent)}
    finally:
        con.close()


@app.put("/v1/sessions/{session_id}/memory")
def put_memory(session_id: str, body: MemoryIn) -> dict[str, Any]:
    con = connect()
    try:
        memory.set_memory(con, session_id, body.agent, body.key, body.value)
        return {"session_id": session_id, "agent": body.agent, "key": body.key, "value": body.value}
    finally:
        con.close()


@app.delete("/v1/sessions/{session_id}/memory/{key}")
def delete_memory(session_id: str, key: str, agent: str) -> Any:
    con = connect()
    try:
        count = memory.delete_memory(con, session_id, agent, key)
        if not count:
            return JSONResponse(status_code=404, content={"error": "memory_not_found", "key": key})
        return {"session_id": session_id, "agent": agent, "key": key, "deleted": count}
    finally:
        con.close()


@app.post("/v1/runs/{trace_id}/cancel")
def cancel_run(trace_id: str) -> Any:
    con = connect()
    try:
        row = con.execute("SELECT * FROM run WHERE trace_id=?", (trace_id,)).fetchone()
        if row is None:
            return JSONResponse(status_code=404, content={"error": "run_not_found", "trace_id": trace_id})
        con.execute("UPDATE run SET cancel_requested=1 WHERE trace_id=?", (trace_id,))
        if row["status"] not in TERMINAL:
            con.execute("UPDATE run SET status='iptal_edildi' WHERE trace_id=?", (trace_id,))
        con.commit()
        row = con.execute("SELECT * FROM run WHERE trace_id=?", (trace_id,)).fetchone()
        return _row_dict(row)
    finally:
        con.close()
