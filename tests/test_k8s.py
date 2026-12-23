"""The controller, the box pod and the network policy against a real k3s (one container).

Needs both `agent-runtime-box:test` images built; see README.md.
"""

import ipaddress
import json
import subprocess
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
import yaml
from escape import run as escape
from fake_approvals import ApprovalPlatform
from fakes import MASTER_KEY, RUN_ID, TRACEPARENT, Fakes
from fastapi.testclient import TestClient
from kubernetes import client, config

from runtime_controller.app import create_app
from runtime_controller.boxes import Boxes
from runtime_controller.config import Settings
from runtime_controller.k8s import KubernetesJobs
from runtime_controller.litellm import LiteLLMKeys

pytestmark = pytest.mark.k8s

K3S = "agent-runtime-k3s"
K3S_IMAGE = "rancher/k3s:v1.30.4-k3s1"
IMAGE = "agent-runtime-box:test"
NS = "agent-runs"
ROOT = Path(__file__).resolve().parents[1]
HOST = "fakes.internal"
KEY = f"{RUN_ID}.1"  # key alias of the first attempt
AUTH = {"Authorization": "Bearer service-token"}


def docker(*args: str, **kwargs: Any) -> str:
    result = subprocess.run(["docker", *args], check=True, capture_output=True, text=True, **kwargs)
    return result.stdout.strip()


def kubectl(*args: str, stdin: str | None = None) -> str:
    return docker("exec", "-i", K3S, "kubectl", *args, input=stdin)


def wait_for(check: Callable[[], Any], seconds: float = 60) -> Any:
    deadline = time.monotonic() + seconds
    while True:
        value = check()
        if value:
            return value
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.5)


@pytest.fixture(scope="module")
def cluster() -> Iterator[dict[str, Any]]:
    subprocess.run(["docker", "rm", "-fv", K3S], capture_output=True)
    docker("run", "-d", "--name", K3S, "--privileged", "--memory", "1500m",
           "--add-host", f"{HOST}:host-gateway", "-p", "127.0.0.1::6443", K3S_IMAGE, "server",
           "--disable=traefik,servicelb,metrics-server,local-storage")  # fmt: skip
    try:
        wait_for(lambda: _quiet("get", "serviceaccount", "default", "-n", "default"), 120)
        load = subprocess.Popen(["docker", "save", IMAGE], stdout=subprocess.PIPE)
        docker("exec", "-i", K3S, "ctr", "-n", "k8s.io", "images", "import", "-",
               stdin=load.stdout)  # fmt: skip
        assert load.wait() == 0
        port = docker("port", K3S, "6443/tcp").rsplit(":", 1)[1]
        kubeconfig = yaml.safe_load(docker("exec", K3S, "cat", "/etc/rancher/k3s/k3s.yaml"))
        kubeconfig["clusters"][0]["cluster"]["server"] = f"https://127.0.0.1:{port}"
        hosts = docker("exec", K3S, "cat", "/etc/hosts").splitlines()
        host_ip = next(line.split()[0] for line in hosts if HOST in line)
        ipaddress.IPv4Address(host_ip)
        for name in ("namespace", "networkpolicy"):
            kubectl("apply", "-f", "-", stdin=(ROOT / f"deploy/{name}.yaml").read_text())
        wait_for(lambda: _quiet("rollout", "status", "-n", "kube-system", "deploy/coredns"), 120)
        yield {"kubeconfig": kubeconfig, "host_ip": host_ip}
    finally:
        subprocess.run(["docker", "rm", "-fv", K3S], capture_output=True)


def _quiet(*args: str) -> bool:
    return (
        subprocess.run(
            ["docker", "exec", K3S, "kubectl", *args], capture_output=True, timeout=120
        ).returncode
        == 0
    )


@pytest.fixture(scope="module")
def admin(cluster: dict[str, Any]) -> client.ApiClient:
    return config.new_client_from_config_dict(cluster["kubeconfig"])


@pytest.fixture(scope="module")
def as_controller(cluster: dict[str, Any]) -> client.ApiClient:
    """The controller's own service account, so the tests also prove its Role is enough."""
    token = kubectl("create", "token", "runtime-controller", "-n", NS)
    kubeconfig = dict(cluster["kubeconfig"])
    kubeconfig["users"] = [{"name": "default", "user": {"token": token}}]
    return config.new_client_from_config_dict(kubeconfig)


@pytest.fixture(scope="module")
def fakes(cluster: dict[str, Any]) -> Iterator[Fakes]:
    server = Fakes(bind="0.0.0.0", host=cluster["host_ip"])
    # Only for the tests: here the gateway and LiteLLM are this process, outside the cluster.
    policy = {
        "apiVersion": "networking.k8s.io/v1",
        "kind": "NetworkPolicy",
        "metadata": {"name": "test-fakes", "namespace": NS},
        "spec": {
            "podSelector": {"matchLabels": {"platform.local/tenant": "kartlar"}},
            "policyTypes": ["Egress"],
            "egress": [
                {
                    "to": [{"ipBlock": {"cidr": cluster["host_ip"] + "/32"}}],
                    "ports": [{"protocol": "TCP", "port": server.server.server_port}],
                }
            ],
        },
    }
    kubectl("apply", "-f", "-", stdin=json.dumps(policy))
    yield server
    server.close()


class Controller:
    def __init__(self, api: client.ApiClient, fakes: Fakes, **changes: Any) -> None:
        settings = Settings(
            **{
                "service_token": "service-token",
                "litellm_url": f"http://127.0.0.1:{fakes.server.server_port}",
                "litellm_master_key": MASTER_KEY,
                "package_store_url": f"http://127.0.0.1:{fakes.server.server_port}",
                "box_image": IMAGE,
                "gateway_url": fakes.url,
                "llm_base_url": fakes.url,
                "registry_public_key": fakes.jwks(),
                "otel_exporter_otlp_endpoint": fakes.url,
                "model_prices": {"kurum-ici-llm@2026-09": [1.0, 2.0]},
                "deadline_grace_seconds": 30,
                **changes,
            }
        )
        keys = LiteLLMKeys(settings.litellm_url, MASTER_KEY)
        self.boxes = Boxes(settings, KubernetesJobs(settings, api), keys)
        # No lifespan: the tests call reconcile themselves.
        self.http = TestClient(create_app(self.boxes), headers=AUTH)


@pytest.fixture
def controller(as_controller: client.ApiClient, fakes: Fakes) -> Iterator[Controller]:
    fakes.keys.clear()
    fakes.results.clear()
    fakes.litellm_down = False
    fakes.model_delay = 0
    fakes.packages.clear()
    fakes.approvals = ApprovalPlatform()  # every test uses the same run id
    yield Controller(as_controller, fakes)
    kubectl("delete", "jobs", "--all", "-n", NS, "--wait=false")
    for name in kubectl("get", "jobs", "-n", NS, "-o", "name").split():
        subprocess.run(
            ["docker", "exec", K3S, "kubectl", "patch", name, "-n", NS, "--type=merge", "-p",
             '{"metadata":{"finalizers":null}}'],
            capture_output=True,
        )  # fmt: skip
    wait_for(lambda: not kubectl("get", "pods,jobs,secrets", "-n", NS, "-o", "name"), 90)


def request_for(fakes: Fakes, agent: Callable[..., Path], run_id: str = RUN_ID, **changes: Any):
    package = agent()
    version = yaml.safe_load((package / "agent.yaml").read_text(encoding="utf-8"))["version"]
    digest = fakes.publish(package)
    return {
        "run_id": run_id,
        "tenant": "kartlar",
        "agent": "statement-summary",
        "version": version,
        "env": "pilot",
        "package_ref": f"packages/{digest.removeprefix('sha256:')}.tar.gz",
        "package_digest": digest,
        "run_token": fakes.run_token(),
        "traceparent": TRACEPARENT,
        "limits": {"max_seconds": 60, "max_steps": 10, "budget_usd": 1.0},
    } | changes


def jobs(admin: client.ApiClient) -> list[Any]:
    return client.BatchV1Api(admin).list_namespaced_job(NS).items


def pods(admin: client.ApiClient) -> list[Any]:
    return client.CoreV1Api(admin).list_namespaced_pod(NS).items


def phase(controller: Controller, run_id: str = RUN_ID) -> str:
    return controller.http.get(f"/v1/boxes/{run_id}").json().get("phase")


def test_the_box_runs_in_its_pod_and_its_key_is_deleted(controller, admin, fakes, agent) -> None:
    response = controller.http.post("/v1/boxes", json=request_for(fakes, agent))

    assert response.status_code == 201, response.text
    assert fakes.keys[KEY]["models"] == ["kurum-ici-llm@2026-09"]
    assert fakes.keys[KEY]["max_budget"] == 0.05  # the manifest's is smaller than 1.0
    assert fakes.keys[KEY]["duration"] == "90s"
    assert fakes.keys[KEY]["team_id"] == "claims-team"
    who = fakes.keys[KEY]["metadata"]
    assert (who["tenant"], who["agent"]) == ("kartlar", "statement-summary")
    wait_for(lambda: phase(controller) == "succeeded", 90)
    pod = pods(admin)[0].metadata.name
    assert fakes.results[0]["status"] == "completed", kubectl("logs", "-n", NS, pod)
    controller.boxes.reconcile()
    assert KEY not in fakes.keys
    assert not jobs(admin)[0].metadata.finalizers


def test_the_job_is_locked_down_and_holds_no_secret(controller, admin, fakes, agent) -> None:
    body = request_for(fakes, agent)
    assert controller.http.post("/v1/boxes", json=body).status_code == 201

    job = jobs(admin)[0]
    pod = job.spec.template.spec
    box = pod.containers[0]
    assert (job.spec.backoff_limit, job.spec.active_deadline_seconds) == (0, 90)
    assert job.spec.ttl_seconds_after_finished == 600
    env = {e.name: e.value for e in box.env}
    assert (env["PIP_NO_INDEX"], env["UV_OFFLINE"]) == ("1", "1")  # no index is configured
    assert pod.automount_service_account_token is False
    assert pod.security_context.run_as_non_root and pod.security_context.run_as_user == 10001
    assert box.security_context.read_only_root_filesystem
    assert box.security_context.allow_privilege_escalation is False
    assert box.security_context.capabilities.drop == ["ALL"]
    assert box.resources.limits["cpu"] == "1" and box.resources.limits["memory"] == "768Mi"
    text = json.dumps(client.ApiClient().sanitize_for_serialization(job))
    key = controller.boxes.keys.key_for(RUN_ID, 1)
    assert body["run_token"] not in text and key not in text
    secret = client.CoreV1Api(admin).read_namespaced_secret(job.metadata.name, NS)
    assert set(secret.data) == {"RUN_TOKEN", "LLM_KEY"}
    assert secret.metadata.owner_references[0].uid == job.metadata.uid


def test_the_same_run_id_gives_one_box_also_concurrently(controller, admin, fakes, agent) -> None:
    body = request_for(fakes, agent)
    fakes.model_delay = 20

    with ThreadPoolExecutor(8) as pool:
        responses = list(pool.map(lambda _: controller.http.post("/v1/boxes", json=body), range(8)))
    again = controller.http.post("/v1/boxes", json=body)

    assert sorted(r.status_code for r in [*responses, again]) == [200] * 8 + [201], [
        r.text for r in responses
    ]
    assert len(jobs(admin)) == 1 and list(fakes.keys) == [KEY]
    wait_for(lambda: phase(controller) == "running", 60)
    assert len(pods(admin)) == 1


def test_a_restart_keeps_the_box_and_delete_kills_it(
    controller, as_controller, admin, fakes, agent
) -> None:
    fakes.model_delay = 60
    controller.http.post("/v1/boxes", json=request_for(fakes, agent))
    wait_for(lambda: phase(controller) == "running", 60)

    restarted = Controller(as_controller, fakes)
    restarted.boxes.reconcile()
    assert phase(restarted) == "running"
    assert KEY in fakes.keys
    assert restarted.http.delete(f"/v1/boxes/{RUN_ID}").status_code == 204

    assert KEY not in fakes.keys
    wait_for(lambda: not pods(admin) and not jobs(admin), 60)
    assert restarted.http.get(f"/v1/boxes/{RUN_ID}").status_code == 404
    assert restarted.http.delete(f"/v1/boxes/{RUN_ID}").status_code == 404
    wait_for(lambda: fakes.results, 30)
    assert fakes.results[0]["status"] == "cancelled"  # SIGTERM reached the box


def test_a_box_over_its_deadline_is_closed_and_its_key_deleted(
    controller, as_controller, admin, fakes, agent
) -> None:
    fakes.model_delay = 60
    body = request_for(fakes, agent)
    body["limits"]["max_seconds"] = 60
    short = Controller(as_controller, fakes, deadline_grace_seconds=-50)
    short.http.post("/v1/boxes", json=body)

    wait_for(lambda: phase(short) == "failed", 60)
    assert short.http.get(f"/v1/boxes/{RUN_ID}").json()["reason"] == "DeadlineExceeded"
    short.boxes.reconcile()

    assert KEY not in fakes.keys
    wait_for(lambda: not pods(admin), 60)


def test_ttl_cannot_remove_a_job_before_its_key_is_deleted(
    controller, as_controller, admin, fakes, agent
) -> None:
    quick = Controller(as_controller, fakes, ttl_seconds_after_finished=1)
    quick.http.post("/v1/boxes", json=request_for(fakes, agent))
    # No reconcile, as if the controller were down while the box finished and its TTL passed.
    wait_for(lambda: jobs(admin) and jobs(admin)[0].metadata.deletion_timestamp, 90)
    assert KEY in fakes.keys

    Controller(as_controller, fakes).boxes.reconcile()

    assert KEY not in fakes.keys
    wait_for(lambda: not jobs(admin), 30)


def test_a_box_whose_key_cannot_be_made_leaves_nothing(controller, admin, fakes, agent) -> None:
    body = request_for(fakes, agent)
    fakes.litellm_down = True

    response = controller.http.post("/v1/boxes", json=body)

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "box_unavailable"
    wait_for(lambda: not jobs(admin), 30)
    fakes.litellm_down = False
    assert controller.http.post("/v1/boxes", json=body).status_code == 201


def test_a_half_made_box_is_finished_or_removed(
    controller, as_controller, admin, fakes, agent, monkeypatch
) -> None:
    body = request_for(fakes, agent)
    # The controller dies between creating the Job and starting it.
    monkeypatch.setattr(controller.boxes.provider, "start", _die)
    monkeypatch.setattr(controller.boxes, "_abandon", lambda run_id: None)
    with pytest.raises(SystemExit):
        controller.boxes.open(body)
    assert jobs(admin)[0].spec.suspend

    restarted = Controller(as_controller, fakes)
    assert restarted.http.post("/v1/boxes", json=body).status_code == 200
    assert not jobs(admin)[0].spec.suspend

    other = body | {"run_id": "run_" + "b" * 32}
    with pytest.raises(SystemExit):
        controller.boxes.open(other)
    Controller(as_controller, fakes, unstarted_seconds=0).boxes.reconcile()
    wait_for(lambda: len(jobs(admin)) == 1, 30)
    assert f"{other['run_id']}.1" not in fakes.keys


def test_each_attempt_has_its_own_box_and_key_and_delete_closes_all(
    controller, admin, fakes, agent
) -> None:
    first = request_for(fakes, agent)
    assert controller.http.post("/v1/boxes", json=first).status_code == 201
    wait_for(lambda: phase(controller) == "succeeded", 90)  # as a box that suspended
    fakes.model_delay = 60
    second = first | {"attempt": 2}
    second["limits"] = {"max_seconds": 40, "max_steps": 10, "budget_usd": 0.02}

    assert controller.http.post("/v1/boxes", json=second).status_code == 201
    assert controller.http.post("/v1/boxes", json=second).status_code == 200
    controller.boxes.reconcile()

    wait_for(lambda: phase(controller) == "running", 60)
    assert len(jobs(admin)) == 2 and list(fakes.keys) == [f"{RUN_ID}.2"]
    key = fakes.keys[f"{RUN_ID}.2"]
    (second_job,) = [j for j in jobs(admin) if j.metadata.name.endswith("-2")]
    box_env = {e.name: e.value for e in second_job.spec.template.spec.containers[0].env}
    assert box_env["ATTEMPT"] == "2"
    assert (key["max_budget"], key["duration"]) == (0.02, "70s")
    secrets = client.CoreV1Api(admin).list_namespaced_secret(NS).items
    assert len({s.data["LLM_KEY"] for s in secrets}) == 2

    # Attempt 3 while attempt 2 still runs: the old box goes first, never two alive.
    third = first | {"attempt": 3}
    response = controller.http.post("/v1/boxes", json=third)
    assert response.status_code == 503, response.text
    assert f"{RUN_ID}.3" not in fakes.keys
    wait_for(lambda: controller.http.post("/v1/boxes", json=third).status_code == 201, 90)
    assert len([p for p in pods(admin) if p.status.phase == "Running"]) <= 1
    assert controller.http.post("/v1/boxes", json=second).status_code == 409

    assert controller.http.delete(f"/v1/boxes/{RUN_ID}").status_code == 204
    assert not fakes.keys
    wait_for(lambda: not pods(admin) and not jobs(admin), 60)
    assert controller.http.delete(f"/v1/boxes/{RUN_ID}").status_code == 404


def _die(*args: Any) -> None:
    raise SystemExit


def test_nothing_gets_out_of_a_box(admin, cluster) -> None:
    """RTM-05 for the network and the pod. LLM_KEY and RUN_TOKEN abuse need the real services."""
    server = ["python", "-m", "http.server"]
    targets = [
        ("platform", "gateway", {"app.kubernetes.io/name": "agentgateway"}, 8410),
        ("platform", "litellm", {"app.kubernetes.io/name": "litellm"}, 4000),
        ("platform", "collector", {"app.kubernetes.io/name": "otel-collector"}, 4318),
        ("platform", "registry", {"app.kubernetes.io/name": "agent-registry"}, 8100),
        # Same port as the gateway: only the labels tell them apart.
        ("platform", "other-service", {"app": "other"}, 8410),
        (NS, "other-box", {"app": "agent-box"}, 8410),
    ]
    kubectl("create", "namespace", "platform")
    for namespace, name, labels, port in targets:
        manifest = {
            "apiVersion": "v1",
            "kind": "Pod",
            "metadata": {"name": name, "namespace": namespace, "labels": labels},
            "spec": {
                "securityContext": {
                    "runAsNonRoot": True,
                    "runAsUser": 10001,
                    "seccompProfile": {"type": "RuntimeDefault"},
                },
                "containers": [
                    {
                        "name": "server",
                        "image": IMAGE,
                        "imagePullPolicy": "Never",
                        "command": [*server, str(port)],
                        "securityContext": {
                            "allowPrivilegeEscalation": False,
                            "capabilities": {"drop": ["ALL"]},
                        },
                    }
                ],
            },
        }
        kubectl("apply", "-f", "-", stdin=json.dumps(manifest))
        kubectl("wait", "-n", namespace, f"pod/{name}", "--for=condition=Ready", "--timeout=90s")
    core = client.CoreV1Api(admin)
    address = {
        name: f"{core.read_namespaced_pod(name, ns).status.pod_ip}:{port}"
        for ns, name, _, port in targets
    }
    node = core.list_node().items[0].status.addresses[0].address
    allow = {name: address[name] for name in ("gateway", "litellm", "collector")}
    deny = {
        "internet-ip": "1.1.1.1:443",
        "registry-direct": address["registry"],
        "other-service": address["other-service"],
        "other-box": address["other-box"],
        "kubernetes-api": "10.43.0.1:443",
        "kubelet": f"{node}:10250",
        "cloud-metadata": "169.254.169.254:80",
    }
    env = {"PROBE_ALLOW": json.dumps(allow), "PROBE_DENY": json.dumps(deny)}

    code, log = escape.run(admin, NS, IMAGE, env)

    results = [json.loads(line) for line in log.splitlines()]
    assert all(r["ok"] for r in results if "ok" in r), log
    opened = {r["attempt"] for r in results if r.get("open")}
    # Known open: cluster DNS forwards outside names, and NetworkPolicy cannot filter them.
    assert opened <= {"dns-external-names"}, log
    assert code == (1 if opened else 0)
    print(log)

    # The policy is what blocks: without it the same pod reaches the other service.
    kubectl("delete", "networkpolicy", "agent-box", "-n", NS)
    try:
        _, log = escape.run(admin, NS, IMAGE, env)
        assert '{"attempt": "other-service", "open": true}' in log
    finally:
        kubectl("apply", "-f", "-", stdin=(ROOT / "deploy/networkpolicy.yaml").read_text())
