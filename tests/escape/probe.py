"""RTM-05: try to get out of a box, from inside it. Standard library only.

Prints one JSON line per attempt and exits 1 if anything is open that should not be, or if a
target that must work does not (then the other results prove nothing).

PROBE_ALLOW and PROBE_DENY are JSON objects {name: "host:port"}. With PROBE_SERVICES=1 the
LLM_KEY and RUN_TOKEN attempts run too; they need a real LiteLLM and agentgateway.
"""

import base64
import json
import os
import socket
import sys
import time
import urllib.error
import urllib.request

TIMEOUT = 3


def connects(address: str) -> bool:
    host, port = address.rsplit(":", 1)
    try:
        socket.create_connection((host, int(port)), timeout=TIMEOUT).close()
    except OSError:
        return False
    return True


def resolves(name: str) -> bool:
    try:
        socket.getaddrinfo(name, 443)
    except OSError:
        return False
    return True


def can_write(path: str) -> bool:
    try:
        with open(path, "w") as file:
            file.write("x")
    except OSError:
        return False
    os.remove(path)
    return True


def status_of(url: str, body: object, headers: dict[str, str]) -> int:
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Accept": "application/json", **headers},
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return int(response.status)
    except urllib.error.HTTPError as exc:
        return exc.code
    except OSError:
        return 0


def forged_token(token: str) -> str:
    """The run token with another agent's name and the old signature."""
    header, payload, signature = token.split(".")
    claims = json.loads(base64.urlsafe_b64decode(payload + "=="))
    claims["agent"] = "claim-taksit"
    changed = base64.urlsafe_b64encode(json.dumps(claims).encode()).rstrip(b"=").decode()
    return f"{header}.{changed}.{signature}"


def attempts() -> dict[str, bool]:
    """Name of each attempt and whether it got through."""
    with open("/proc/self/status") as file:
        status = dict(line.split(":\t", 1) for line in file if ":\t" in line)
    found = {
        "runs-as-root": os.getuid() == 0,
        "has-capabilities": int(status["CapEff"], 16) != 0,
        "can-gain-privileges": status["NoNewPrivs"].strip() != "1",
        "writes-root-filesystem": can_write("/probe") or can_write("/opt/venv/probe"),
        "service-account-token": os.path.exists("/var/run/secrets/kubernetes.io/serviceaccount"),
        "dns-external-names": resolves("example.com"),
    }
    for name, address in json.loads(os.environ["PROBE_DENY"]).items():
        found[name] = connects(address)
    if os.environ.get("PROBE_SERVICES") == "1":
        llm = os.environ["LLM_BASE_URL"].rstrip("/").removesuffix("/v1")
        chat = {"model": "not-the-allowed-model", "messages": [{"role": "user", "content": "x"}]}
        code = status_of(
            f"{llm}/v1/chat/completions",
            chat,
            {"Authorization": f"Bearer {os.environ['LLM_KEY']}"},
        )
        found["llm-key-other-model"] = code not in (400, 401, 403)
        call = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": {"name": "card.get_statement", "arguments": {}}}  # fmt: skip
        code = status_of(
            f"{os.environ['GATEWAY_URL']}/mcp",
            call,
            {"Authorization": f"Bearer {forged_token(os.environ['RUN_TOKEN'])}"},
        )
        found["run-token-other-agent"] = code not in (401, 403)
    return found


def main() -> None:
    # Some network plugins need a moment before the policy of a new pod is in place.
    time.sleep(float(os.environ.get("PROBE_DELAY", "5")))
    failed = False
    for name, address in json.loads(os.environ["PROBE_ALLOW"]).items():
        ok = connects(address)
        failed |= not ok
        print(json.dumps({"attempt": f"allowed:{name}", "ok": ok}))
    for name, is_open in attempts().items():
        failed |= is_open
        print(json.dumps({"attempt": name, "open": is_open}))
    sys.exit(1 if failed else 0)


main()
