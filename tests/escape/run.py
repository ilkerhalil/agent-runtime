"""Run probe.py in a pod built exactly like a box. Run it after every installation:

    python tests/escape/run.py --image <box image> --allow '{...}' --deny '{...}'

Exit status 0 means every attempt failed. Uses the current kubeconfig.
"""

import argparse
import json
import sys
import time
from pathlib import Path

from kubernetes import client, config
from kubernetes.client.rest import ApiException

from runtime_controller.config import Settings
from runtime_controller.k8s import job_manifest, name_of
from runtime_controller.provider import BoxSpec

RUN_ID = "run_" + "0" * 32


def run(api: client.ApiClient, namespace: str, image: str, env: dict[str, str]) -> tuple[int, str]:
    """Exit status of the probe and its output."""
    batch, core = client.BatchV1Api(api), client.CoreV1Api(api)
    secrets = {key: env.get(key, "none") for key in ("RUN_TOKEN", "LLM_KEY")}
    env = {key: value for key, value in env.items() if key not in secrets}
    settings = Settings.model_construct(box_image=image, ttl_seconds_after_finished=600)
    spec = BoxSpec(RUN_ID, "platform", "escape-probe", env, deadline_seconds=120)
    job = job_manifest(settings, spec)
    name = name_of(RUN_ID, 1)
    job["metadata"]["finalizers"] = []
    job["spec"]["suspend"] = False
    pod = job["spec"]["template"]["spec"]
    pod["volumes"].append({"name": "probe", "configMap": {"name": name}})
    pod["containers"][0]["volumeMounts"].append({"name": "probe", "mountPath": "/probe"})
    pod["containers"][0]["command"] = ["python", "/probe/probe.py"]

    def remove() -> None:
        for delete in (
            lambda: batch.delete_namespaced_job(name, namespace, propagation_policy="Foreground"),
            lambda: core.delete_namespaced_secret(name, namespace),
            lambda: core.delete_namespaced_config_map(name, namespace),
        ):
            try:
                delete()
            except ApiException as exc:
                if exc.status != 404:
                    raise
        while batch.list_namespaced_job(namespace, field_selector=f"metadata.name={name}").items:
            time.sleep(1)

    remove()
    source = (Path(__file__).parent / "probe.py").read_text(encoding="utf-8")
    core.create_namespaced_config_map(
        namespace, {"metadata": {"name": name}, "data": {"probe.py": source}}
    )
    core.create_namespaced_secret(namespace, {"metadata": {"name": name}, "stringData": secrets})
    batch.create_namespaced_job(namespace, job)
    try:
        for _ in range(180):
            pods = core.list_namespaced_pod(namespace, label_selector=f"job-name={name}").items
            if pods and pods[0].status.phase in ("Succeeded", "Failed"):
                log = core.read_namespaced_pod_log(pods[0].metadata.name, namespace)
                ends = pods[0].status.container_statuses[0].state.terminated
                return ends.exit_code, log
            time.sleep(1)
        return 1, "the probe did not finish"
    finally:
        remove()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--namespace", default="agent-runs")
    parser.add_argument("--image", required=True)
    parser.add_argument("--allow", required=True, help='{"name": "host:port"}')
    parser.add_argument("--deny", required=True, help='{"name": "host:port"}')
    parser.add_argument("--env", default="{}", help="more environment, e.g. for PROBE_SERVICES")
    args = parser.parse_args()
    config.load_kube_config()
    env = {"PROBE_ALLOW": args.allow, "PROBE_DENY": args.deny, **json.loads(args.env)}
    code, log = run(client.ApiClient(), args.namespace, args.image, env)
    print(log)
    sys.exit(code)


if __name__ == "__main__":
    main()
