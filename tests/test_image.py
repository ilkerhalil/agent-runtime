"""The built box image, locked down like its pod, against the fakes on the host.

Needs `docker build --target box ... -t agent-runtime-box:test` first.
"""

import subprocess
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from fakes import STATEMENT, Fakes

IMAGE = "agent-runtime-box:test"
NAME = "agent-runtime-box-test"
HOST = "fakes.internal"
pytestmark = pytest.mark.image


@pytest.fixture
def fakes() -> Iterator[Fakes]:
    server = Fakes(bind="0.0.0.0", host=HOST)
    yield server
    server.close()


def start(fakes: Fakes, package: Path, tmp_path: Path) -> subprocess.Popen[str]:
    values = fakes.box_env(fakes.publish(package), tmp_path)
    del values["WORK_DIR"]
    subprocess.run(["docker", "rm", "-f", NAME], capture_output=True)
    options = [
        "--rm --read-only --cap-drop ALL --security-opt no-new-privileges --memory 512m",
        "--tmpfs /work:uid=10001 -e HOME=/work -e TMPDIR=/work",
        f"--name {NAME} --add-host {HOST}:host-gateway",
    ]
    command = ["docker", "run", *" ".join(options).split()]
    for key, value in values.items():
        command += ["-e", f"{key}={value}"]
    return subprocess.Popen([*command, IMAGE], stderr=subprocess.PIPE, text=True)


@pytest.mark.parametrize("name", ["statement-summary", "claim-triage"])
def test_the_image_runs_md_and_code_agents(fakes: Fakes, agent, tmp_path: Path, name) -> None:
    box = start(fakes, agent(name), tmp_path)
    _, errors = box.communicate(timeout=60)

    assert box.returncode == 0, errors
    assert fakes.results[0]["status"] == "completed", errors
    assert str(STATEMENT["period_debt"]) in fakes.results[0]["result"]
    assert b"invoke_agent" in b"".join(fakes.spans)
    assert b"execute_tool" in b"".join(fakes.spans)


def test_the_image_stops_on_a_freeze(fakes: Fakes, agent, tmp_path: Path) -> None:
    fakes.on_tool = lambda: setattr(fakes, "frozen", True)
    fakes.tool_delay = 2.1

    box = start(fakes, agent("claim-triage"), tmp_path)
    box.communicate(timeout=60)

    assert fakes.results[0]["status"] == "frozen"


def test_sigterm_closes_the_run_as_cancelled(fakes: Fakes, agent, tmp_path: Path) -> None:
    waiting = threading.Event()

    def model(messages, tools):
        waiting.set()
        time.sleep(20)
        return {"content": "too late"}

    fakes.model = model
    box = start(fakes, agent("statement-summary"), tmp_path)
    assert waiting.wait(30)
    stopped = time.monotonic()
    subprocess.run(["docker", "stop", "--time", "30", NAME], check=True, capture_output=True)
    box.communicate(timeout=30)

    assert time.monotonic() - stopped < 10
    assert box.returncode == 0
    assert fakes.results[0]["status"] == "cancelled"
    assert fakes.attestations[0]["error_code"] == "cancelled"
    assert b"invoke_agent" in b"".join(fakes.spans)


def test_sigterm_while_the_box_is_still_starting_is_not_lost(
    fakes: Fakes, agent, tmp_path: Path
) -> None:
    box = start(fakes, agent("statement-summary"), tmp_path)
    running = ["docker", "exec", NAME, "true"]
    while subprocess.run(running, capture_output=True).returncode != 0:
        assert box.poll() is None
    subprocess.run(["docker", "stop", "--time", "30", NAME], check=True, capture_output=True)
    box.communicate(timeout=30)

    assert box.returncode == 0
    assert [r["status"] for r in fakes.results] == ["cancelled"]
