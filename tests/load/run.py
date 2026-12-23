"""RTM-10 without the company model: more and more boxes at once, and what gets slow.

The boxes are real (the image, or the same code as a process). The gateway, platform-api and the
tool server are the fakes of the tests. The model is a fake with a set latency and token speed,
or a real LiteLLM given with --llm-url, --llm-key and --model (LOAD_LLM_KEY in the environment).

    python tests/load/run.py --steps 1,2,3,5
"""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[2])]

from fakes import CATALOG, MODEL, TRACEPARENT, Fakes, tool_call  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
HOST = "fakes.internal"
AGENT = "statement-summary"


class LoadFakes(Fakes):
    """The fakes, keeping apart the runs that happen at the same time, with a model that takes
    `latency + tokens / speed` seconds and serves `slots` requests at once."""

    def __init__(self, args: argparse.Namespace, host: str) -> None:
        bind = "127.0.0.1" if host == "127.0.0.1" else "0.0.0.0"
        super().__init__(bind=bind, host=host)
        self.answer_seconds = args.latency + args.tokens / args.tokens_per_second
        self.tool_delay = args.tool_delay
        self.slots = threading.Semaphore(args.slots) if args.slots else None
        self.model = lambda messages, tools: (
            {"content": "ok " * args.tokens}
            if any(m["role"] == "tool" for m in messages)
            else tool_call(tools[0])
        )
        self.seen: dict[str, dict[str, Any]] = {}

    def platform(self, path: str, body: Any) -> tuple[int, Any]:
        run_id = path.split("/")[4]
        run = self.seen.setdefault(run_id, {"events": []})
        if path.endswith("/input"):
            run["input_at"] = time.monotonic()
        elif path.endswith("/events"):
            run["events"] += body["events"]
        elif path.endswith("/result"):
            run["result_at"], run["result"] = time.monotonic(), body
        return super().platform(path, body)

    def route(self, path: str, headers: dict[str, str], body: Any) -> tuple[int, Any]:
        if path.startswith("/packages/"):
            run_id = headers["authorization"].rsplit(".", 1)[1]
            self.seen.setdefault(run_id, {"events": []})["package_at"] = time.monotonic()
        return super().route(path, headers, body)

    def completion(self, body: Any) -> tuple[int, Any]:
        if self.slots is None:
            time.sleep(self.answer_seconds)
            return super().completion(body)
        with self.slots:
            time.sleep(self.answer_seconds)
            return super().completion(body)


def package(model: str, target: Path) -> Path:
    shutil.copytree(CATALOG / "agents" / AGENT, target, ignore=shutil.ignore_patterns("__py*"))
    spec = target / "agent.yaml"
    spec.write_text(spec.read_text(encoding="utf-8").replace(MODEL, model), encoding="utf-8")
    return target


def box_command(args: argparse.Namespace, env: dict[str, str]) -> tuple[list[str], dict[str, str]]:
    if args.box == "process":
        del env["WORK_DIR"]
        env |= {"WORK_DIR": tempfile.mkdtemp(dir=args.work), "PATH": os.environ["PATH"]}
        return [sys.executable, "-m", "agent_box"], env
    del env["WORK_DIR"]
    command = ["docker", "run", "--rm", "--name", f"agent-runtime-load-{env['RUN_ID'][4:16]}",
               "--read-only", "--cap-drop", "ALL", "--memory", args.memory,
               "--tmpfs", "/work:uid=10001", "-e", "HOME=/work", "-e", "TMPDIR=/work",
               "--add-host", f"{HOST}:host-gateway"]  # fmt: skip
    for name in env:
        command += ["-e", name]  # values go through the environment, not the command line
    return [*command, args.image], env | {"PATH": os.environ["PATH"]}


def one_run(args: argparse.Namespace, fakes: LoadFakes, digest: str) -> dict[str, Any]:
    run_id = "run_" + uuid.uuid4().hex
    env = fakes.box_env(digest, Path(), RUN_ID=run_id, MAX_SECONDS=args.timeout)
    # The signature part of the fake token names the run, so /packages knows who asks.
    env["RUN_TOKEN"] = fakes.run_token().rsplit(".", 1)[0] + "." + run_id
    env |= {"TRACEPARENT": TRACEPARENT, "MODEL_PRICES": json.dumps({args.model: [0, 0]})}
    if args.llm_url:
        env |= {"LLM_BASE_URL": args.llm_url, "LLM_KEY": os.environ["LOAD_LLM_KEY"]}
    command, env = box_command(args, env)
    started = time.monotonic()
    try:
        done = subprocess.run(
            command, env=env, cwd=ROOT, capture_output=True, timeout=args.timeout + 60
        )
        failure = done.stderr.decode(errors="replace").strip()[-300:]
    except subprocess.TimeoutExpired:
        failure = "the box did not end"
    seen = fakes.seen.get(run_id, {})
    result = seen.get("result")
    steps = [e["data"] for e in seen.get("events", []) if e["type"] == "step_finished"]
    status = "no_result"
    if result:
        status = result["status"] if not result["error"] else result["error"]["code"]
    measured: dict[str, Any] = {
        "status": status,
        "failure": "" if status == "completed" else failure,
        "box_start": [seen["package_at"] - started] if "package_at" in seen else [],
        "model_wait": [s["duration_ms"] / 1000 for s in steps if s.get("name") == "model"],
        "gateway": [s["duration_ms"] / 1000 - args.tool_delay for s in steps if s.get("tool")],
        "run": [],
    }
    if result and "package_at" in seen:
        measured["run"] = [seen["result_at"] - seen["package_at"]]
    return measured


def percentile(values: list[float], share: float) -> float | None:
    """Nearest rank: a value that was measured, not an interpolation."""
    if not values:
        return None
    return round(sorted(values)[max(0, math.ceil(share * len(values)) - 1)], 3)


def summary(parallel: int, runs: list[dict[str, Any]]) -> dict[str, Any]:
    errors = [r for r in runs if r["status"] != "completed"]
    row: dict[str, Any] = {"parallel": parallel, "runs": len(runs), "errors": len(errors)}
    row["error_codes"] = sorted({r["status"] for r in errors})
    for name in ("box_start", "model_wait", "gateway", "run"):
        values = [v for r in runs for v in r[name]]
        row[name] = {"p50": percentile(values, 0.5), "p95": percentile(values, 0.95)}
    model = sum(v for r in runs for v in r["model_wait"])
    total = sum(v for r in runs for v in r["run"])
    row["model_share"] = round(model / total, 3) if total else None
    return row


def measure(args: argparse.Namespace) -> list[dict[str, Any]]:
    host = "127.0.0.1" if args.box == "process" else HOST
    fakes = LoadFakes(args, host)
    rows = []
    try:
        with tempfile.TemporaryDirectory() as work:
            args.work = work
            digest = fakes.publish(package(args.model, Path(work) / "package"))
            for parallel in args.steps:
                with ThreadPoolExecutor(parallel) as pool:
                    jobs = range(parallel * args.rounds)
                    runs = list(pool.map(lambda _: one_run(args, fakes, digest), jobs))
                rows.append(summary(parallel, runs))
                print(json.dumps(rows[-1]), flush=True)
                if failed := next((r["failure"] for r in runs if r["failure"]), ""):
                    print(f"one failed box said: {failed}", file=sys.stderr)
    finally:
        fakes.close()
    return rows


def capacity(args: argparse.Namespace, rows: list[dict[str, Any]]) -> str:
    """The rough formula of RTM-10 with the measured share of a run spent in the model."""
    share = rows[-1]["model_share"]
    formula = "running agents = model pods x parallel requests per pod / share of time in model"
    pods, requests = args.model_pods, args.requests_per_pod
    if not share or not pods or not requests:
        return f"{formula}; share measured {share}; give --model-pods and --requests-per-pod"
    return f"{formula} = {pods} x {requests} / {share} = {pods * requests / share:.0f}"


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--steps", type=lambda s: [int(n) for n in s.split(",")], default=[1, 2, 3, 5])
    p.add_argument("--rounds", type=int, default=2, help="runs per parallel slot and step")
    p.add_argument("--box", choices=("docker", "process"), default="docker")
    p.add_argument("--image", default="agent-runtime-box:test")
    p.add_argument("--memory", default="384m", help="per box container")
    p.add_argument("--timeout", type=int, default=120, help="seconds per run")
    p.add_argument("--latency", type=float, default=0.5, help="fake model: seconds before tokens")
    p.add_argument("--tokens", type=int, default=100, help="fake model: tokens per answer")
    p.add_argument("--tokens-per-second", type=float, default=100.0)
    p.add_argument("--slots", type=int, default=0, help="fake model: requests at once, 0 = all")
    p.add_argument("--tool-delay", type=float, default=0.1, help="fake tool: seconds per call")
    p.add_argument("--llm-url", help="a real LiteLLM; needs LOAD_LLM_KEY and --model")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--model-pods", type=int)
    p.add_argument("--requests-per-pod", type=int)
    return p


def main() -> None:
    args = parser().parse_args()
    rows = measure(args)
    print("\nparallel runs errors | p50 / p95 in seconds: box start, model wait, gateway, run")
    for row in rows:
        times = "  ".join(
            f"{row[n]['p50']} / {row[n]['p95']}"
            for n in ("box_start", "model_wait", "gateway", "run")
        )
        print(f"{row['parallel']:>8} {row['runs']:>4} {row['errors']:>6} | {times}")
    print(capacity(args, rows))


if __name__ == "__main__":
    main()
