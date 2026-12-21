"""Durable session transcript and key-value memory for agent-runtime.

Stored in the runtime SQLite database (`RUNTIME_DB`): `session` keeps one
user/assistant transcript per (session_id, agent); `memory` keeps explicit
key-value facts. Only final user/assistant text is persisted — system prompts,
tool calls and raw tool payloads are never written to the transcript.
"""

from __future__ import annotations

import json
import sqlite3
import time
from typing import Any

MAX_TRANSCRIPT_MESSAGES = 20


def ensure_schema(con: sqlite3.Connection) -> None:
    con.executescript(
        """
        CREATE TABLE IF NOT EXISTS session (
            session_id TEXT NOT NULL,
            agent TEXT NOT NULL,
            messages_json TEXT NOT NULL,
            updated_at REAL NOT NULL,
            PRIMARY KEY (session_id, agent)
        );
        CREATE TABLE IF NOT EXISTS memory (
            session_id TEXT NOT NULL,
            agent TEXT NOT NULL,
            key TEXT NOT NULL,
            value TEXT NOT NULL,
            updated_at REAL NOT NULL,
            PRIMARY KEY (session_id, agent, key)
        );
        """
    )
    con.commit()


def transcript(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Keep only final user/assistant text turns (never tool payloads or tool-call stubs)."""
    out: list[dict[str, str]] = []
    for message in messages:
        role = message.get("role")
        if role == "user":
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                out.append({"role": "user", "content": content})
        elif role == "assistant" and not message.get("tool_calls"):
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                out.append({"role": "assistant", "content": content})
    return out[-MAX_TRANSCRIPT_MESSAGES:]


def get_history(con: sqlite3.Connection, session_id: str | None, agent: str,
                limit: int = MAX_TRANSCRIPT_MESSAGES) -> list[dict[str, str]]:
    if not session_id:
        return []
    row = con.execute(
        "SELECT messages_json FROM session WHERE session_id=? AND agent=?", (session_id, agent)
    ).fetchone()
    if row is None:
        return []
    try:
        data = json.loads(row["messages_json"])
    except (TypeError, ValueError):
        return []
    if not isinstance(data, list):
        return []
    return data[-max(1, limit):]


def save_transcript(con: sqlite3.Connection, session_id: str, agent: str,
                    messages: list[dict[str, Any]]) -> None:
    if not session_id:
        return
    turns = transcript(messages)
    if not turns:
        return
    con.execute(
        "INSERT INTO session (session_id, agent, messages_json, updated_at) VALUES (?,?,?,?) "
        "ON CONFLICT(session_id, agent) DO UPDATE SET messages_json=excluded.messages_json, "
        "updated_at=excluded.updated_at",
        (session_id, agent, json.dumps(turns, ensure_ascii=False), time.time()),
    )
    con.commit()


def memory_for(con: sqlite3.Connection, session_id: str | None, agent: str) -> dict[str, str]:
    if not session_id:
        return {}
    rows = con.execute(
        "SELECT key, value FROM memory WHERE session_id=? AND agent=? ORDER BY key", (session_id, agent)
    ).fetchall()
    return {row["key"]: row["value"] for row in rows}


def list_sessions(con: sqlite3.Connection, session_id: str) -> list[dict[str, Any]]:
    rows = con.execute(
        "SELECT agent, messages_json, updated_at FROM session WHERE session_id=? ORDER BY agent", (session_id,)
    ).fetchall()
    out = []
    for row in rows:
        try:
            messages = json.loads(row["messages_json"])
        except (TypeError, ValueError):
            messages = []
        out.append({
            "agent": row["agent"], "messages_count": len(messages),
            "turns": sum(1 for m in messages if m.get("role") == "user"),
            "updated_at": row["updated_at"],
        })
    return out


def get_session_messages(con: sqlite3.Connection, session_id: str, agent: str) -> list[dict[str, str]] | None:
    row = con.execute(
        "SELECT messages_json FROM session WHERE session_id=? AND agent=?", (session_id, agent)
    ).fetchone()
    if row is None:
        return None
    try:
        data = json.loads(row["messages_json"])
    except (TypeError, ValueError):
        return []
    return data if isinstance(data, list) else []


def delete_session(con: sqlite3.Connection, session_id: str) -> dict[str, int]:
    sessions = con.execute("DELETE FROM session WHERE session_id=?", (session_id,)).rowcount
    memories = con.execute("DELETE FROM memory WHERE session_id=?", (session_id,)).rowcount
    con.commit()
    return {"deleted_sessions": sessions, "deleted_memory": memories}


def set_memory(con: sqlite3.Connection, session_id: str, agent: str, key: str, value: str) -> None:
    con.execute(
        "INSERT INTO memory (session_id, agent, key, value, updated_at) VALUES (?,?,?,?,?) "
        "ON CONFLICT(session_id, agent, key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
        (session_id, agent, key, value, time.time()),
    )
    con.commit()


def list_memory(con: sqlite3.Connection, session_id: str, agent: str | None = None) -> list[dict[str, Any]]:
    if agent is None:
        rows = con.execute(
            "SELECT agent, key, value, updated_at FROM memory WHERE session_id=? ORDER BY agent, key", (session_id,)
        ).fetchall()
    else:
        rows = con.execute(
            "SELECT agent, key, value, updated_at FROM memory WHERE session_id=? AND agent=? ORDER BY key",
            (session_id, agent),
        ).fetchall()
    return [{"agent": r["agent"], "key": r["key"], "value": r["value"], "updated_at": r["updated_at"]} for r in rows]


def delete_memory(con: sqlite3.Connection, session_id: str, agent: str, key: str) -> int:
    count = con.execute(
        "DELETE FROM memory WHERE session_id=? AND agent=? AND key=?", (session_id, agent, key)
    ).rowcount
    con.commit()
    return count
