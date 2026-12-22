"""The gateway's /git route in front of a real git server (`git http-backend` with the real
pre-receive hook). The gateway rule: run token and grant, the grant holds `repo:<owner>/<repo>`; the
server sees only the user `agent-box` and `x-run-id`."""

import base64
import json
import os
import shutil
import subprocess
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlsplit

from docket.grants import GrantError, verify_grant
from docket.signers import Signer

HOOK = Path(__file__).resolve().parents[1] / "deploy/git/pre-receive"


def git(cwd: Path, *args: str) -> str:
    env = os.environ | {
        f"GIT_{who}_{what}": value
        for who in ("AUTHOR", "COMMITTER")
        for what, value in (("NAME", "dev"), ("EMAIL", "dev@example.invalid"))
    }
    done = subprocess.run(["git", *args], cwd=cwd, env=env, capture_output=True, check=True)
    return done.stdout.decode().strip()


class GitServer:
    def __init__(self, root: Path, *repos: str) -> None:
        self.root = root
        for name in repos:
            bare, seed = root / f"{name}.git", root / f"seed-{name.replace('/', '-')}"
            git(root, "init", "--bare", "--initial-branch=main", str(bare))
            git(bare, "config", "http.receivepack", "true")
            shutil.copy(HOOK, bare / "hooks/pre-receive")
            git(root, "init", "--initial-branch=main", str(seed))
            (seed / "README.md").write_text("first\n", encoding="utf-8")
            git(seed, "add", "README.md")
            git(seed, "commit", "-m", "first")
            (seed / "README.md").write_text("second\n", encoding="utf-8")
            git(seed, "commit", "-am", "second")
            git(seed, "push", str(bare), "main")

    def refs(self, repo: str) -> dict[str, str]:
        listed = git(self.root / f"{repo}.git", "for-each-ref", "--format=%(refname) %(objectname)")
        return dict(line.split() for line in listed.splitlines())

    def show(self, repo: str, spec: str) -> str:
        return git(self.root / f"{repo}.git", "show", spec)

    def serve(self, handler: BaseHTTPRequestHandler, signer: Signer, default_run: str) -> None:
        url = urlsplit(handler.path)
        path = url.path.removeprefix("/git")
        repo = "/".join(path.split("/")[1:3]).removesuffix(".git")
        try:
            token = handler.headers["Authorization"].removeprefix("Bearer ")
            grant = verify_grant(handler.headers["x-agent-grant"], signer)
            allowed = f"repo:{repo}" in grant["scopes"]
        except (KeyError, TypeError, AttributeError, GrantError):
            allowed = False
        if not allowed:
            handler.send_response(403)
            handler.end_headers()
            return
        payload = token.split(".")[1]
        claims = json.loads(base64.urlsafe_b64decode(payload + "=="))
        env = {
            "PATH": os.environ["PATH"],
            "GIT_PROJECT_ROOT": str(self.root),
            "GIT_HTTP_EXPORT_ALL": "1",
            "REQUEST_METHOD": handler.command,
            "PATH_INFO": path,
            "QUERY_STRING": url.query,
            "REMOTE_USER": "agent-box",
            "HTTP_X_RUN_ID": claims.get("run_id", default_run),
            "CONTENT_TYPE": handler.headers.get("Content-Type", ""),
            "HTTP_CONTENT_ENCODING": handler.headers.get("Content-Encoding", ""),
            "HTTP_GIT_PROTOCOL": handler.headers.get("Git-Protocol", ""),
        }
        body = handler.rfile.read(int(handler.headers.get("Content-Length") or 0))
        env["CONTENT_LENGTH"] = str(len(body))
        done = subprocess.run(
            ["git", "http-backend"], input=body, env=env, capture_output=True, check=True
        )
        head, _, content = done.stdout.partition(b"\r\n\r\n")
        headers = dict(line.split(": ", 1) for line in head.decode().split("\r\n"))
        handler.send_response(int(headers.pop("Status", "200").split()[0]))
        for name, value in headers.items():
            handler.send_header(name, value)
        handler.end_headers()
        handler.wfile.write(content)
