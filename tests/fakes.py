"""Everything a box and the controller talk to, behind one real HTTP server: the gateway
routes (/packages, /registry, /mcp, /platform), an OpenAI-compatible model, the LiteLLM key
API and an OTLP sink. Signatures are real Ed25519; packages are built with agent-catalog's
own digest code."""

import base64
import importlib.util
import json
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import yaml
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from docket.grants import issue_grant
from docket.manifest import AgentManifest
from docket.payload import build_signed_payload
from docket.signers import Ed25519Signer
from fake_approvals import ApprovalPlatform
from fake_git import GitServer

from agent_box.env import BoxEnv

CATALOG = Path(__file__).resolve().parents[2] / "agent-catalog"
RUN_ID = "run_" + "a" * 32
TRACE_ID = "4bf92f3577b34da6a3ce929d0e0e4736"
TRACEPARENT = f"00-{TRACE_ID}-00f067aa0ba902b7-01"
MODEL = "kurum-ici-llm@2026-09"
MASTER_KEY = "sk-master-test"
STATEMENT = {"period_debt": 12450.0, "due_date": "2026-12-28", "currency": "TRY"}


def _catalog_digest() -> Any:
    spec = importlib.util.spec_from_file_location(
        "catalog_digest", CATALOG / "catalog_kit/digest.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


catalog_digest = _catalog_digest()


def b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def answer_from_tool(messages: list[dict[str, Any]]) -> str:
    data = json.loads(next(m["content"] for m in reversed(messages) if m["role"] == "tool"))
    return f"Dönem borcunuz {data['period_debt']} TL, son ödeme {data['due_date']}."


def default_model(messages: list[dict[str, Any]], tools: list[str]) -> dict[str, Any]:
    """Call the first tool once, then answer from its result."""
    if tools and not any(m["role"] == "tool" for m in messages):
        return tool_call(tools[0])
    return {"content": answer_from_tool(messages)}


def tool_call(name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
    return tool_calls((name, args or {}))


def tool_calls(*calls: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    """One model turn that asks for these calls, ids c1, c2, ..."""
    return {
        "content": None,
        "tool_calls": [
            {"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
            for i, (n, a) in enumerate(calls, 1)
        ],
    }


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128  # many boxes at once; the default of 5 drops connections


class Fakes:
    def __init__(self, bind: str = "127.0.0.1", host: str = "127.0.0.1") -> None:
        """`host` is the name under which the box reaches this server."""
        self.key = Ed25519PrivateKey.generate()
        self.signer = Ed25519Signer(verify_keys={"k1": self.key.public_key()}, kid="k1")
        self.signer._private = self.key
        self.packages: dict[str, bytes] = {}
        self.manifest: AgentManifest | None = None
        self.tenant = "kartlar"
        self.input: dict[str, Any] = {"text": "Ekstremi özetle."}
        self.model: Callable[[list[dict[str, Any]], list[str]], dict[str, Any]] = default_model
        self.model_delay = 0.0
        self.tool_delay = 0.0
        self.mcp_refusal: tuple[int, str] | None = None
        self.mcp_rule: int | None = None
        self.resolve_status = 200
        self.frozen = False
        self.on_tool: Callable[[], None] = lambda: None
        self.requests: list[tuple[str, str, dict[str, str], Any]] = []
        self.events: list[dict[str, Any]] = []
        self.results: list[dict[str, Any]] = []
        self.attestations: list[dict[str, Any]] = []
        self.spans: list[bytes] = []
        self.keys: dict[str, dict[str, Any]] = {}
        self.litellm_down = False
        self.approvals = ApprovalPlatform()
        self.content: dict[str, dict[str, Any]] = {}  # "<step id>/<part>" -> body
        self.content_status = 200
        self.content_delay = 0.0
        self.git: GitServer | None = None
        fakes = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *args: Any) -> None:
                pass

            def do_GET(self) -> None:
                if self.path.startswith("/git/"):
                    fakes.serve_git(self)
                else:
                    fakes.handle(self, None)

            def do_POST(self) -> None:
                if self.path.startswith("/git/"):
                    fakes.serve_git(self)
                    return
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                if self.path == "/v1/traces":
                    fakes.spans.append(raw)
                    fakes.send(self, 200, b"")
                    return
                fakes.handle(self, json.loads(raw or b"{}"))

            do_PUT = do_POST

        self.server = Server((bind, 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://{host}:{self.server.server_port}"

    def serve_git(self, handler: BaseHTTPRequestHandler) -> None:
        assert self.git is not None
        self.git.serve(handler, self.signer, RUN_ID)

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    # -- packages ------------------------------------------------------------

    def publish(self, path: Path) -> str:
        """Store the package like agent-catalog does and register its signed manifest."""
        digest: str = catalog_digest.package_digest(path)
        self.packages[digest.removeprefix("sha256:")] = catalog_digest.package_archive(path)
        spec = yaml.safe_load((path / "agent.yaml").read_text(encoding="utf-8"))
        same = ("agent", "version", "owner", "tenant", "purpose", "tools", "data_scopes", "evals")
        self.manifest = AgentManifest.model_validate(
            {key: spec[key] for key in same}
            | {
                "skills": spec["skills"] or None,
                "model_policy": {
                    "primary": spec["model"],
                    "budget_usd_per_task": spec["budget_usd_per_run"],
                    "max_latency_p95_ms": spec["limits"]["max_seconds"] * 1000,
                },
                "sla": {"availability": 99.5, "fallback": spec["fallback"]},
                "package_digest": digest,
            }
        )
        return digest

    def jwks(self) -> str:
        raw = self.key.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )
        return json.dumps({"keys": [{"kty": "OKP", "crv": "Ed25519", "kid": "k1", "x": b64(raw)}]})

    def run_token(self, **more: str) -> str:
        claims = {"sub": "sub_123", "subject_type": "customer", "chain": ["statement-summary"]}
        claims |= more
        return f"{b64(b'{}')}.{b64(json.dumps(claims).encode())}.c2ln"

    def box_env(self, digest: str, work: Path, **changes: Any) -> dict[str, str]:
        assert self.manifest is not None
        values = {
            "RUN_ID": RUN_ID,
            "RUN_TOKEN": self.run_token(),
            "LLM_KEY": "sk-run-key",
            "TRACEPARENT": TRACEPARENT,
            "PACKAGE_REF": f"packages/{digest.removeprefix('sha256:')}.tar.gz",
            "PACKAGE_DIGEST": digest,
            "TENANT": self.tenant,
            "AGENT": self.manifest.agent,
            "AGENT_VERSION": self.manifest.version,
            "RUN_ENV": "pilot",
            "MAX_SECONDS": "60",
            "MAX_STEPS": "10",
            "BUDGET_USD": "1.0",
            "GATEWAY_URL": self.url,
            "LLM_BASE_URL": self.url,
            "REGISTRY_PUBLIC_KEY": self.jwks(),
            "OTEL_EXPORTER_OTLP_ENDPOINT": self.url,
            "MODEL_PRICES": json.dumps({MODEL: [1.0, 2.0]}),
            "WORK_DIR": str(work),
        }
        return values | {k: str(v) for k, v in changes.items()}

    # -- HTTP ----------------------------------------------------------------

    def send(self, handler: BaseHTTPRequestHandler, status: int, body: Any) -> None:
        raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        try:
            handler.send_response(status)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", str(len(raw)))
            handler.end_headers()
            handler.wfile.write(raw)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def handle(self, handler: BaseHTTPRequestHandler, body: Any) -> None:
        path = handler.path.partition("?")[0]
        headers = {k.lower(): v for k, v in handler.headers.items()}
        self.requests.append((handler.command, handler.path, headers, body))
        if "/checkpoints" in path or path.endswith(":suspend"):
            status, reply = self.approvals.route(handler.command, handler.path, body)
        else:
            status, reply = self.route(path, headers, body)
        self.send(handler, status, reply)

    def route(self, path: str, headers: dict[str, str], body: Any) -> tuple[int, Any]:
        if path.startswith("/packages/"):
            data = self.packages.get(path.removeprefix("/packages/").removesuffix(".tar.gz"))
            return (404, {}) if data is None else (200, data)
        if path.startswith("/registry/") and path.endswith("/resolve"):
            if self.resolve_status != 200:
                return self.resolve_status, {"detail": "no"}
            return 200, self.envelope()
        if path == "/registry/v1/revocations":
            assert self.manifest is not None
            change = {"tenant": self.tenant, "name": self.manifest.agent, "frozen": True}
            return 200, {"cursor": 1, "changes": [change] if self.frozen else []}
        if path.endswith("/attest"):
            self.attestations.append(body)
            return 200, {"ok": True}
        if path.startswith("/platform/"):
            return self.platform(path, body)
        if path == "/mcp":
            return self.mcp(body)
        if path == "/v1/chat/completions":
            return self.completion(body)
        if path.startswith("/content/"):
            return self.store(path, headers, body)
        if path.startswith("/key/"):
            return self.litellm(path, headers, body)
        return 404, {}

    def platform(self, path: str, body: Any) -> tuple[int, Any]:
        if path.endswith("/input"):
            return 200, {"input": self.input, "resume": self.approvals.resume}
        if path.endswith("/events"):
            self.events += body["events"]
            return 200, {"last_seq": len(self.events)}
        if path.endswith("/result"):
            self.results.append(body)
            return 204, b""
        return 404, {}

    def store(self, path: str, headers: dict[str, str], body: Any) -> tuple[int, Any]:
        time.sleep(self.content_delay)
        if self.content_status != 200:
            return self.content_status, {}
        if not headers.get("authorization", "").startswith("Bearer "):
            return 401, {}
        *_, run_id, _, step_id, part = path.split("/")
        self.content[f"{step_id}/{part}"] = body
        return 200, {"ref": f"content://{run_id}/{step_id}/{part}", "digests": []}

    def envelope(self) -> dict[str, Any]:
        manifest = self.manifest
        assert manifest is not None
        expires_at = (datetime.now(UTC) + timedelta(minutes=5)).isoformat()
        signed = build_signed_payload(
            agent=manifest.agent,
            tenant=manifest.tenant,
            version=manifest.version,
            env="pilot",
            manifest_hash=manifest.sha256(),
            expires_at=expires_at,
            region="default",
        )
        grant = issue_grant(
            signer=self.signer,
            agent=manifest.agent,
            tenant=manifest.tenant,
            version=manifest.version,
            env="pilot",
            scopes=list(manifest.data_scopes),
            audience=list(manifest.tools),
            expires_at=datetime.now(UTC) + timedelta(minutes=5),
        )
        return {
            "agent": manifest.agent,
            "tenant": manifest.tenant,
            "version": manifest.version,
            "env": "pilot",
            "region": "default",
            "manifest": manifest.model_dump(mode="json", exclude_none=True),
            "manifest_hash": manifest.sha256(),
            "signature": self.signer.sign(signed),
            "expires_at": expires_at,
            "grant": grant,
        }

    def mcp(self, body: Any) -> tuple[int, Any]:
        method = body["method"]
        result: dict[str, Any]
        if method == "initialize":
            result = {"protocolVersion": "2025-11-25", "capabilities": {}}
        elif method == "tools/list":
            schema = {"type": "object", "properties": {"amount": {"type": "number"}}}
            names = ["card.get_statement", "kb.search", "card.create_installment"]
            result = {
                "tools": [{"name": n, "description": n, "inputSchema": schema} for n in names]
            }
        else:
            self.on_tool()
            time.sleep(self.tool_delay)
            if self.mcp_refusal:
                status, code = self.mcp_refusal
                error = {"code": code, "message": "secret detail", "status": status}
                if self.mcp_rule:
                    error["rule"] = self.mcp_rule
                return status, {"error": error}
            params = body["params"]
            if not self.approvals.allow(params["name"], params.get("arguments") or {}):
                error = {"code": "approval_required", "message": "no", "status": 403, "rule": 2}
                return 403, {"error": error}
            result = {"structuredContent": STATEMENT}
        return 200, {"jsonrpc": "2.0", "id": body.get("id"), "result": result}

    def completion(self, body: Any) -> tuple[int, Any]:
        time.sleep(self.model_delay)
        names = [t["function"]["name"] for t in body.get("tools", [])]
        message = {"role": "assistant"} | self.model(body["messages"], names)
        finish = "tool_calls" if message.get("tool_calls") else "stop"
        return 200, {
            "id": "c",
            "object": "chat.completion",
            "created": 0,
            "model": body["model"],
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
        }

    def litellm(self, path: str, headers: dict[str, str], body: Any) -> tuple[int, Any]:
        if self.litellm_down:
            return 500, {}
        if headers.get("authorization") != f"Bearer {MASTER_KEY}":
            return 401, {}
        if path == "/key/generate":
            time.sleep(0.02)
            if body["key_alias"] in self.keys:
                return 400, {
                    "error": {"message": f"Key with alias '{body['key_alias']}' already exists."}
                }
            self.keys[body["key_alias"]] = body
            return 200, {"key": body["key"]}
        deleted = [a for a in body["key_aliases"] if self.keys.pop(a, None)]
        return (200, {"deleted_keys": deleted}) if deleted else (404, {})


def load_box_env(values: dict[str, str]) -> BoxEnv:
    from agent_box import env

    return env.load(dict(values))
