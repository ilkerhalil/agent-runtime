"""Builds the trial image and runs each group against its own fake model.

The network is a docker `--internal` one (no route out). The container resolves names only
through the fake, which logs each query, and strace logs every connect(). Results go to results/.
"""

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
IMAGE = "agent-runtime-trial:local"
NET = "agent-runtime-trial"
FAKE = "agent-runtime-trial-fake"
SUBNET, FAKE_IP = "172.29.47.0/24", "172.29.47.2"
GROUPS = {
    "locked": ["python", "copilot_job.py", "locked"],
    "defaults": ["python", "copilot_job.py", "defaults"],
    "langgraph": ["python", "langgraph_job.py"],
    "pause": ["python", "pause_job.py"],
}


def docker(*args: str, check: bool = True) -> str:
    done = subprocess.run(["docker", *args], capture_output=True, text=True, check=False)
    if check and done.returncode:
        sys.exit(f"docker {' '.join(args)}\n{done.stderr[-3000:]}")
    return done.stdout


def cleanup() -> None:
    docker("rm", "-f", FAKE, "agent-runtime-trial-job", check=False)
    docker("network", "rm", NET, check=False)


def run_group(name: str, command: list[str]) -> None:
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    out.chmod(0o777)  # written by root in the fake and uid 10001 in the job
    for old in out.iterdir():
        old.unlink()
    (out / "resolv.conf").write_text(f"nameserver {FAKE_IP}\n")
    cleanup()
    docker("network", "create", "--internal", "--subnet", SUBNET, NET)
    docker(
        "run",
        "-d",
        "--name",
        FAKE,
        "--network",
        NET,
        "--ip",
        FAKE_IP,
        "--network-alias",
        "fake-model",
        "--memory",
        "256m",
        "-u",
        "0",
        "-v",
        f"{out}:/log",
        IMAGE,
        "python",
        "fake_model.py",
        "--log",
        "/log/fake.jsonl",
        "--sinkhole",
        FAKE_IP,
    )
    stdout = docker(
        "run",
        "--rm",
        "--name",
        "agent-runtime-trial-job",
        "--network",
        NET,
        "--memory",
        "1500m",
        "--add-host",
        f"fake-model:{FAKE_IP}",
        "-v",
        f"{out / 'resolv.conf'}:/etc/resolv.conf:ro",
        "-v",
        f"{out}:/log",
        IMAGE,
        "strace",
        "-f",
        "-qq",
        "-e",
        "trace=connect",
        "-o",
        "/log/connect.strace",
        *command,
    )
    (out / "scenarios.jsonl").write_text(stdout)
    (out / "fake.log").write_text(docker("logs", FAKE, check=False))


def network_record(out: Path) -> dict[str, Any]:
    records = [json.loads(line) for line in (out / "fake.jsonl").read_text().splitlines()]
    connects = re.findall(
        r'sin6?_port=htons\((\d+)\).*?(?:inet_addr\("|inet_pton\(AF_INET6, ")([^"]+)"',
        (out / "connect.strace").read_text(),
    )
    chats = [r for r in records if r["kind"] == "chat"]
    return {
        "dns_names": sorted({r["name"] for r in records if r["kind"] == "dns"}),
        "connect_targets": sorted({f"{ip}:{port}" for port, ip in connects}),
        "tls_names": sorted({n for r in records if r["kind"] == "tls" for n in r["names"]}),
        "http_paths": sorted({r["path"] for r in records if r["kind"] == "http"}),
        "chat_requests": len(chats),
        "first_request_bytes": chats[0]["bytes"] if chats else 0,
        "first_request_system_chars": sum(
            len(str(m["content"])) for m in chats[0]["body"]["messages"] if m["role"] == "system"
        )
        if chats
        else 0,
        # Which prompts show up in what was exported as telemetry.
        "telemetry_holds": sorted(
            {
                marker
                for r in records
                if r["kind"] == "http"
                for marker in ("PROMPT-MARKER-7731", "CONTENT-ON", "CONTENT-OFF", "S-1001: shipped")
                if marker in r.get("body", "")
            }
        ),
        "tools_offered": sorted(
            {
                ",".join(t["function"]["name"] for t in r["body"].get("tools") or []) or "(none)"
                for r in chats
            }
        ),
    }


def main() -> None:
    wanted = sys.argv[1:] or list(GROUPS)
    docker("build", "-q", "-t", IMAGE, str(HERE))
    try:
        for name in wanted:
            run_group(name, GROUPS[name])
    finally:
        cleanup()
    for name in wanted:
        print(f"== {name}")
        print((OUT / name / "scenarios.jsonl").read_text().rstrip())
        print(json.dumps(network_record(OUT / name)))


if __name__ == "__main__":
    main()
