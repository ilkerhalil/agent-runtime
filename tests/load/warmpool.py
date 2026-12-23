"""RTM-09: how long until a box process runs, as a Job and from a warm pool of the Kubernetes
Agent Sandbox project, and what a waiting warm box costs.

Starts its own k3s container (agent-runtime-k3s), installs the project's controller in it, only
there, and removes it at the end. The box image (agent-runtime-box:test) gets a harmless
command and no secrets. Runs are sequential. One node: not the numbers of a cluster.

    python tests/load/warmpool.py --runs 20
"""

import argparse
import base64
import hashlib
import json
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import yaml

sys.path[:0] = [str(Path(__file__).resolve().parents[n]) for n in (0, 1, 2)]

import urllib3  # noqa: E402
from fakes import CATALOG, catalog_digest  # noqa: E402
from kubernetes import client, config, watch  # noqa: E402
from run import percentile  # noqa: E402

from runtime_controller.config import Settings  # noqa: E402
from runtime_controller.k8s import RUN_ID_LABEL, KubernetesJobs, job_manifest  # noqa: E402
from runtime_controller.provider import BoxSpec  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
K3S, K3S_IMAGE = "agent-runtime-k3s", "rancher/k3s:v1.30.4-k3s1"
IMAGE, NS = "agent-runtime-box:test", "agent-runs"
VERSION = "v1.0.15"
MANIFEST = (
    "https://github.com/kubernetes-sigs/agent-sandbox/releases/download/"
    f"{VERSION}/sandbox-with-extensions.yaml"
)
MANIFEST_SHA256 = "96f2fdcbb84597aebf74dfeff190cb14e1c73ac249f52f01e13d64e99c7ca360"
CLAIMS = ("extensions.agents.x-k8s.io", "v1beta1", NS, "sandboxclaims")
# What a box does before its first call: the imports of agent_box, and the package check.
PROBE = """
import time
print("start", time.time(), flush=True)
import signal
import sys
from pathlib import Path

import agent_box.content
import agent_box.run
from agent_box import package
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

print("imported", time.time(), flush=True)
if sys.argv[1] == "wait":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # as PID 1 it would be ignored
    time.sleep(10**9)
files = package.read_archive(Path("/probe/package").read_bytes(), sys.argv[2])
package.read_spec(files, "kartlar", "statement-summary", "1.1.0")
package.unpack(files, Path("/work/package"))
print("checked", time.time(), flush=True)
"""


def docker(*args: str, **kwargs: Any) -> str:
    done = subprocess.run(["docker", *args], check=True, capture_output=True, text=True, **kwargs)
    return done.stdout.strip()


def kubectl(*args: str, stdin: str | None = None) -> str:
    return docker("exec", "-i", K3S, "kubectl", *args, input=stdin)


def wait_for(check: Callable[[], Any], seconds: float = 120) -> Any:
    deadline = time.monotonic() + seconds
    while True:
        try:
            if value := check():
                return value
        except subprocess.CalledProcessError:
            pass
        if time.monotonic() > deadline:
            raise TimeoutError("the cluster did not get there")
        time.sleep(0.2)


def say(text: str) -> None:
    print(time.strftime("%H:%M:%S"), text, file=sys.stderr, flush=True)


def start_cluster() -> client.ApiClient:
    subprocess.run(["docker", "rm", "-fv", K3S], capture_output=True)
    docker("run", "-d", "--name", K3S, "--privileged", "--memory", "1800m",
           "-p", "127.0.0.1::6443", K3S_IMAGE, "server",
           "--disable=traefik,servicelb,metrics-server,local-storage")  # fmt: skip
    wait_for(lambda: kubectl("get", "serviceaccount", "default", "-n", "default"))
    load = subprocess.Popen(["docker", "save", IMAGE], stdout=subprocess.PIPE)
    docker("exec", "-i", K3S, "ctr", "-n", "k8s.io", "images", "import", "-", stdin=load.stdout)
    assert load.wait() == 0
    for name in ("namespace", "networkpolicy"):
        kubectl("apply", "-f", "-", stdin=(ROOT / f"deploy/{name}.yaml").read_text())
    kubeconfig = yaml.safe_load(docker("exec", K3S, "cat", "/etc/rancher/k3s/k3s.yaml"))
    port = docker("port", K3S, "6443/tcp").rsplit(":", 1)[1]
    kubeconfig["clusters"][0]["cluster"]["server"] = f"https://127.0.0.1:{port}"
    return config.new_client_from_config_dict(kubeconfig)


def install_agent_sandbox() -> None:
    manifest = httpx.get(MANIFEST, follow_redirects=True, timeout=60).raise_for_status().content
    if hashlib.sha256(manifest).hexdigest() != MANIFEST_SHA256:
        raise RuntimeError("the release manifest is not the pinned one")
    kubectl("apply", "--server-side", "-f", "-", stdin=manifest.decode())
    kubectl("rollout", "status", "-n", "agent-sandbox-system", "deploy/agent-sandbox-controller",
            "--timeout=180s")  # fmt: skip


class Seen(threading.Thread):
    """When each object first met a condition, as a watch told it."""

    def __init__(self, listing: Callable[..., Any], met: Callable[[Any], str | None], **kwargs):
        super().__init__(daemon=True)
        self.listing, self.met, self.kwargs = listing, met, kwargs
        self.at: dict[str, float] = {}
        self.start()

    def run(self) -> None:
        try:
            while True:
                for event in watch.Watch().stream(self.listing, timeout_seconds=300, **self.kwargs):
                    now = time.time()
                    if key := self.met(event["object"]):
                        self.at.setdefault(key, now)
        except urllib3.exceptions.ProtocolError:
            return  # the cluster was removed at the end

    def wait(self, key: str) -> float:
        return float(wait_for(lambda: self.at.get(key)))


def scheduled(pod: Any) -> str | None:
    for condition in pod.status.conditions or []:
        if condition.type == "PodScheduled" and condition.status == "True":
            return str(pod.metadata.labels.get(RUN_ID_LABEL))
    return None


def ready(claim: dict[str, Any]) -> str | None:
    for condition in claim.get("status", {}).get("conditions", []):
        if condition["type"] == "Ready" and condition["status"] == "True":
            return str(claim["metadata"]["name"])
    return None


def pod_template(package_digest: str, mode: str) -> dict[str, Any]:
    """The pod of a box, with the probe as its command and no Secret."""
    settings = Settings.model_construct(box_image=IMAGE, ttl_seconds_after_finished=600)
    spec = BoxSpec("run_" + "0" * 32, "kartlar", "statement-summary", {}, deadline_seconds=600)
    template = job_manifest(settings, spec)["spec"]["template"]
    box = template["spec"]["containers"][0]
    box["env"] = [e for e in box["env"] if "valueFrom" not in e]
    box["command"] = ["python", "/probe/probe.py", mode, package_digest]
    box["volumeMounts"].append({"name": "probe", "mountPath": "/probe"})
    template["spec"]["volumes"].append({"name": "probe", "configMap": {"name": "probe"}})
    del template["metadata"]["labels"][RUN_ID_LABEL]
    return dict(template)


def publish_probe(core: client.CoreV1Api) -> str:
    package = CATALOG / "agents" / "statement-summary"
    archive = base64.b64encode(catalog_digest.package_archive(package)).decode()
    core.create_namespaced_config_map(
        NS,
        {"metadata": {"name": "probe"}, "data": {"probe.py": PROBE},
         "binaryData": {"package": archive}},
    )  # fmt: skip
    return str(catalog_digest.package_digest(package))


def measure_jobs(api: client.ApiClient, digest: str, runs: int) -> dict[str, list[float]]:
    core, batch = client.CoreV1Api(api), client.BatchV1Api(api)
    settings = Settings.model_construct(
        box_image=IMAGE, namespace=NS, ttl_seconds_after_finished=600
    )
    jobs = KubernetesJobs(settings, api)
    seen = Seen(core.list_namespaced_pod, scheduled, namespace=NS)
    template = pod_template(digest, "once")
    times: dict[str, list[float]] = {}
    for number in range(runs):
        say(f"job {number + 1}")
        run_id = "run_" + uuid.uuid4().hex
        spec = BoxSpec(run_id, "kartlar", "statement-summary", {}, deadline_seconds=600)
        job = job_manifest(settings, spec)
        labels = job["spec"]["template"]["metadata"]["labels"]
        job["spec"]["template"] = template | {"metadata": {"labels": labels}}
        requested = time.time()
        # As the controller does it: a suspended Job, its Secret, then resume.
        batch.create_namespaced_job(NS, job)
        jobs.start(run_id, 1, {"RUN_TOKEN": "none", "LLM_KEY": "none"})
        placed = seen.wait(run_id)
        name = job["metadata"]["name"]
        wait_for(lambda name=name: batch.read_namespaced_job(name, NS).status.succeeded)
        pod = core.list_namespaced_pod(NS, label_selector=f"job-name={name}").items[0]
        log = core.read_namespaced_pod_log(pod.metadata.name, NS)
        at = {key: float(value) for key, value in (line.split() for line in log.splitlines())}
        for part, seconds in (
            ("request to process", at["start"] - requested),
            ("scheduling", placed - requested),
            ("container start", at["start"] - placed),
            ("imports", at["imported"] - at["start"]),
            ("package check", at["checked"] - at["imported"]),
            ("request to checked", at["checked"] - requested),
        ):
            times.setdefault(part, []).append(seconds)
        jobs.release(run_id, 1)
        jobs.delete(run_id, 1)
        wait_for(lambda: not core.list_namespaced_pod(NS).items)
    return times


def warm_pods(core: client.CoreV1Api, count: int) -> list[Any]:
    """The pool's pods, once all of them run and have done their imports."""

    def there() -> list[Any] | None:
        pods = [p for p in core.list_namespaced_pod(NS).items if not p.metadata.deletion_timestamp]
        if len(pods) != count or any(p.status.phase != "Running" for p in pods):
            return None
        logs = (core.read_namespaced_pod_log(p.metadata.name, NS) for p in pods)
        return pods if all("imported" in log for log in logs) else None

    return list(wait_for(there))


def create_pool(digest: str, size: int) -> None:
    api = "extensions.agents.x-k8s.io/v1beta1"
    template = {
        "apiVersion": api,
        "kind": "SandboxTemplate",
        "metadata": {"name": "box", "namespace": NS},
        "spec": {
            "podTemplate": pod_template(digest, "wait"),
            # The namespace's own policy rules. The project's default allows the internet.
            "networkPolicyManagement": "Unmanaged",
        },
    }
    pool = {
        "apiVersion": api,
        "kind": "SandboxWarmPool",
        "metadata": {"name": "box", "namespace": NS},
        "spec": {"replicas": size, "sandboxTemplateRef": {"name": "box"}},
    }
    for item in (template, pool):
        kubectl("apply", "-f", "-", stdin=json.dumps(item))


def measure_claims(api: client.ApiClient, runs: int, size: int) -> list[float]:
    core, custom = client.CoreV1Api(api), client.CustomObjectsApi(api)
    seen = Seen(
        custom.list_namespaced_custom_object,
        ready,
        group=CLAIMS[0],
        version=CLAIMS[1],
        namespace=NS,
        plural=CLAIMS[3],
    )
    times = []
    for number in range(runs):
        waiting = {p.metadata.uid for p in warm_pods(core, size)}
        name = f"claim-{number}"
        say(name)
        claim = {
            "apiVersion": f"{CLAIMS[0]}/{CLAIMS[1]}",
            "kind": "SandboxClaim",
            "metadata": {"name": name},
            "spec": {"warmPoolRef": {"name": "box"}},
        }
        requested = time.time()
        custom.create_namespaced_custom_object(*CLAIMS, claim)
        times.append(seen.wait(name) - requested)
        uid = custom.get_namespaced_custom_object(*CLAIMS, name)["metadata"]["uid"]
        (pod,) = wait_for(
            lambda uid=uid: (
                core.list_namespaced_pod(
                    NS, label_selector=f"agents.x-k8s.io/claim-uid={uid}"
                ).items
            )
        )
        if pod.metadata.uid not in waiting:
            raise RuntimeError("the claim was not served from the pool")
        # A used box is deleted, never returned.
        custom.delete_namespaced_custom_object(*CLAIMS, name)
        wait_for(
            lambda used=pod.metadata.name: all(
                p.metadata.name != used for p in core.list_namespaced_pod(NS).items
            )
        )
    return times


def idle_memory(api: client.ApiClient, size: int) -> dict[str, float]:
    """MiB of working set as the kubelet reports it, after the pool has settled."""
    core = client.CoreV1Api(api)
    warm_pods(core, size)
    time.sleep(30)
    node = core.list_node().items[0].metadata.name
    stats = json.loads(kubectl("get", "--raw", f"/api/v1/nodes/{node}/proxy/stats/summary"))
    used: dict[str, list[float]] = {}
    for pod in stats["pods"]:
        namespace = pod["podRef"]["namespace"]
        used.setdefault(namespace, []).append(pod["memory"]["workingSetBytes"] / 2**20)
    boxes = used[NS]
    return {
        "warm boxes": len(boxes),
        "per warm box": round(sum(boxes) / len(boxes), 1),
        "sandbox controller": round(sum(used["agent-sandbox-system"]), 1),
    }


def table(times: dict[str, list[float]]) -> str:
    rows = [f"| {'start, seconds':<30} | {'n':>3} | {'p50':>6} | {'p95':>6} |",
            f"|{'-' * 32}|{'-' * 5}|{'-' * 8}|{'-' * 8}|"]  # fmt: skip
    for name, values in times.items():
        rows.append(
            f"| {name:<30} | {len(values):>3} | {percentile(values, 0.5):>6} |"
            f" {percentile(values, 0.95):>6} |"
        )
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--pool", type=int, default=3)
    args = parser.parse_args()
    # A time limit must not leave the cluster behind.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped"))
    try:
        say("cluster")
        api = start_cluster()
        digest = publish_probe(client.CoreV1Api(api))
        times = measure_jobs(api, digest, args.runs)
        times = {f"Job: {name}": values for name, values in times.items()}
        say("agent-sandbox")
        install_agent_sandbox()
        create_pool(digest, args.pool)
        times["Warm pool: claim to ready"] = measure_claims(api, args.runs, args.pool)
        print(table(times))
        print("idle, MiB:", json.dumps(idle_memory(api, args.pool)))
    finally:
        subprocess.run(["docker", "rm", "-fv", K3S], capture_output=True)


if __name__ == "__main__":
    main()
