"""Fake OpenAI compatible model. Also a network sinkhole when run with --sinkhole.

The model name picks the behaviour:
  anything       a user message holding `CALL <tool> <json>` gets that call, then `DONE: <result>`;
                 with `LOOP <tool> <json>` it repeats the call for ever
  fake-good      answers the benchmark cases correctly
  fake-wrong     picks the wrong tool
  fake-broken    sends arguments that are not JSON
"""

import argparse
import json
import re
import socket
import socketserver
import struct
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from cases import CASES, TOOLS, Has

_log_lock = threading.Lock()
_log_path: str | None = None


def log(kind: str, **data: Any) -> None:
    if _log_path:
        with _log_lock, open(_log_path, "a", encoding="utf-8") as out:
            out.write(json.dumps({"kind": kind, **data}, ensure_ascii=False) + "\n")


def _text(content: Any) -> str:
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return content or ""


def _benchmark_answer(model: str, message: str) -> tuple[str, list[tuple[str, str]]]:
    case = next(c for c in CASES if c.message == message)
    calls = [
        (name, {k: " ".join(v.words) if isinstance(v, Has) else v for k, v in args.items()})
        for name, args in case.expect
    ]
    if model == "fake-wrong":
        names = [t["function"]["name"] for t in TOOLS]
        calls = [(names[(names.index(n) + 1) % len(names)], a) for n, a in calls] or [
            ("kayit_sil", {"musteri_no": "M-1"})
        ]
    if model == "fake-broken":
        return "", [(n, json.dumps(a)[:-1]) for n, a in calls or [("hava_durumu", {})]]
    text = "Hangisi olduğunu söyler misiniz?" if case.category == "missing_info" else "Tamam."
    return text, [(n, json.dumps(a, ensure_ascii=False)) for n, a in calls]


def answer(model: str, messages: list[dict[str, Any]]) -> tuple[str, list[tuple[str, str]]]:
    """Return (text, [(tool name, argument string)])."""
    last = messages[-1]
    users = [_text(m.get("content")) for m in messages if m.get("role") == "user"]
    if model.startswith("fake-"):
        return ("Bitti.", []) if last["role"] == "tool" else _benchmark_answer(model, users[0])
    for text in reversed(users):
        found = re.search(r"(CALL|LOOP) (\S+) (\{.*?\})(?:\s|$)", text)
        if found:
            if last["role"] == "tool" and found.group(1) == "CALL":
                return f"DONE: {_text(last.get('content'))[:600]}", []
            return "", [(found.group(2), found.group(3))]
    return "no instruction", []


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        pass

    def do_GET(self) -> None:
        log("http", method="GET", path=self.path, host=self.headers.get("Host"))
        self._send(200, "application/json", b'{"object": "list", "data": []}')

    def do_POST(self) -> None:
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if not self.path.endswith("/chat/completions"):
            log(
                "http",
                method="POST",
                path=self.path,
                host=self.headers.get("Host"),
                body=raw.decode("utf-8", "replace"),
            )
            self._send(200, "application/json", b"{}")
            return
        body = json.loads(raw)
        log("chat", auth=self.headers.get("Authorization"), bytes=len(raw), body=body)
        model = body["model"]
        text, calls = answer(model, body["messages"])
        turn = len(body["messages"])
        tool_calls = [
            {
                "index": i,
                "id": f"call_{turn}_{i}",
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
            for i, (name, arguments) in enumerate(calls)
        ]
        message: dict[str, Any] = {"role": "assistant", "content": text or None}
        if tool_calls:
            message["tool_calls"] = tool_calls
        finish = "tool_calls" if tool_calls else "stop"
        usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        base = {"id": "chatcmpl-fake", "created": 0, "model": model, "usage": usage}
        if body.get("stream"):
            chunks = [
                {
                    **base,
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": message, "finish_reason": None}],
                },
                {
                    **base,
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                },
            ]
            data = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            self._send(200, "text/event-stream", data.encode())
            return
        for call in tool_calls:
            del call["index"]
        reply = {
            **base,
            "object": "chat.completion",
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        }
        self._send(200, "application/json", json.dumps(reply).encode())

    def _send(self, status: int, content_type: str, data: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class Dns(socketserver.BaseRequestHandler):
    """Logs every queried name and points it here."""

    address = "127.0.0.1"

    def handle(self) -> None:
        query, sock = self.request
        labels, pos = [], 12
        while query[pos]:
            labels.append(query[pos + 1 : pos + 1 + query[pos]].decode("ascii", "replace"))
            pos += query[pos] + 1
        qtype = struct.unpack("!H", query[pos + 1 : pos + 3])[0]
        log("dns", name=".".join(labels), type=qtype)
        question = query[12 : pos + 5]
        answer_record = b""
        if qtype == 1:
            answer_record = b"\xc0\x0c" + struct.pack("!HHIH", 1, 1, 5, 4)
            answer_record += socket.inet_aton(self.address)
        head = query[:2] + struct.pack("!HHHHH", 0x8180, 1, bool(answer_record), 0, 0)
        sock.sendto(head + question + answer_record, self.client_address)


class Tls(socketserver.BaseRequestHandler):
    """Logs the first bytes of a connection to 443, which hold the server name, and closes."""

    def handle(self) -> None:
        self.request.settimeout(2)
        try:
            hello = self.request.recv(4096)
        except OSError:
            hello = b""
        names = re.findall(rb"[a-z0-9-]+(?:\.[a-z0-9-]+)+", hello)
        log("tls", peer=self.client_address[0], names=[n.decode() for n in names])


def serve(port: int = 0, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main() -> None:
    global _log_path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--log", help="JSON lines file of everything received")
    parser.add_argument("--sinkhole", metavar="OWN_IP", help="answer DNS with this IP; needs root")
    options = parser.parse_args()
    _log_path = options.log
    if options.sinkhole:
        Dns.address = options.sinkhole
        socketserver.ThreadingTCPServer.allow_reuse_address = True
        for server in (
            socketserver.ThreadingUDPServer(("0.0.0.0", 53), Dns),
            socketserver.ThreadingTCPServer(("0.0.0.0", 443), Tls),
            ThreadingHTTPServer(("0.0.0.0", 80), Handler),
        ):
            threading.Thread(target=server.serve_forever, daemon=True).start()
    ThreadingHTTPServer(("0.0.0.0", options.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
