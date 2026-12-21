"""Kubernetes operator for AgentSandbox custom resources.

The operator reconciles `platform.aplat.local/v1alpha1 AgentSandbox` objects into
a hardened runtime+gateway Pod (same Pod, localhost sidecar link) plus a
deny-all-egress NetworkPolicy. It uses ownerReferences so deleting the CR removes
its Pod and NetworkPolicy. `kubernetes` is imported lazily so manifest builders
and unit tests work without the client installed.

Run in-cluster:

    python -m agent_runtime.k8s_operator --interval 1.0

or once against a kubeconfig:

    python -m agent_runtime.k8s_operator --once
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timezone
from typing import Any

GROUP = "platform.aplat.local"
VERSION = "v1alpha1"
PLURAL = "agentsandboxes"
KIND = "AgentSandbox"
DEFAULT_RUNTIME_IMAGE = "aplat-runtime:local"
DEFAULT_GATEWAY_IMAGE = "aplat-gateway:local"
DEFAULT_MODEL_MODE = "stub"

LOG = logging.getLogger("aplat.operator")


def _sandbox_key(name: str) -> str:
    """Label value / pod name prefix: DNS subdomain max 63 chars for label values."""
    return name[:63].rstrip("-") or "sandbox"


def _persistence(cr: dict[str, Any]) -> dict[str, Any]:
    raw = (cr.get("spec") or {}).get("persistence")
    if not isinstance(raw, dict):
        raw = {}
    return {
        "enabled": bool(raw.get("enabled", True)),
        "size": str(raw.get("size") or "1Gi"),
        "storageClassName": str(raw.get("storageClassName") or ""),
    }


def pvc_name(name: str) -> str:
    prefix = name[:56].rstrip("-") or "sandbox"
    return f"{prefix}-data"


def build_pvc(cr: dict[str, Any]) -> dict[str, Any]:
    """Render the session/memory PersistentVolumeClaim for an AgentSandbox CR."""
    meta = cr.get("metadata") or {}
    name = meta.get("name") or "sandbox"
    namespace = meta.get("namespace") or "aplat-sandbox"
    persist = _persistence(cr)
    spec: dict[str, Any] = {
        "accessModes": ["ReadWriteOnce"],
        "resources": {"requests": {"storage": persist["size"]}},
    }
    if persist["storageClassName"]:
        spec["storageClassName"] = persist["storageClassName"]
    return {
        "apiVersion": "v1",
        "kind": "PersistentVolumeClaim",
        "metadata": {
            "name": pvc_name(name),
            "namespace": namespace,
            "labels": {"aplat.local/sandbox": _sandbox_key(name), "app.kubernetes.io/managed-by": "aplat-operator"},
            "ownerReferences": _owner_ref(cr),
        },
        "spec": spec,
    }


def pod_name(name: str) -> str:
    prefix = name[:54].rstrip("-") or "sandbox"
    return f"{prefix}-sandbox"


def sandbox_labels(name: str) -> dict[str, str]:
    return {
        "app.kubernetes.io/name": "aplat-agent-sandbox",
        "app.kubernetes.io/managed-by": "aplat-operator",
        "aplat.local/sandbox": _sandbox_key(name),
    }


def _owner_ref(cr: dict[str, Any]) -> list[dict[str, Any]]:
    meta = cr.get("metadata") or {}
    if not meta.get("uid"):
        return []
    return [{
        "apiVersion": f"{GROUP}/{VERSION}",
        "kind": KIND,
        "name": meta["name"],
        "uid": meta["uid"],
        "controller": True,
        "blockOwnerDeletion": True,
    }]


def _container_security() -> dict[str, Any]:
    return {
        "allowPrivilegeEscalation": False,
        "readOnlyRootFilesystem": True,
        "runAsNonRoot": True,
        "runAsUser": 10001,
        "runAsGroup": 10001,
        "capabilities": {"drop": ["ALL"]},
    }


def _probe(port: int) -> dict[str, Any]:
    return {
        "httpGet": {"path": "/healthz", "port": port},
        "initialDelaySeconds": 1,
        "periodSeconds": 2,
        "timeoutSeconds": 1,
        "failureThreshold": 30,
    }


def build_pod(cr: dict[str, Any]) -> dict[str, Any]:
    """Render the sandbox Pod for an AgentSandbox CR (pure function, no API calls)."""
    meta = cr.get("metadata") or {}
    spec = cr.get("spec") or {}
    name = meta.get("name") or "sandbox"
    namespace = meta.get("namespace") or "aplat-sandbox"
    pull_policy = str(spec.get("imagePullPolicy") or "IfNotPresent")
    runtime_env = [
        {"name": "RUNTIME_DB", "value": "/data/runtime.db"},
        {"name": "GATEWAY_URL", "value": "http://127.0.0.1:8402"},
    ]
    if spec.get("opsUrl"):
        runtime_env.append({"name": "OPS_URL", "value": str(spec["opsUrl"])})
    if spec.get("otelEndpoint"):
        runtime_env.append({"name": "OTEL_EXPORTER_OTLP_ENDPOINT", "value": str(spec["otelEndpoint"])})
    gateway_env = [
        {"name": "GATEWAY_DB", "value": "/data/gateway.db"},
        {"name": "GATEWAY_TOOLS", "value": "/app/agent_gateway/tools.yaml"},
        {"name": "MODEL_MODE", "value": str(spec.get("modelMode") or DEFAULT_MODEL_MODE)},
    ]
    if spec.get("modelBaseUrl"):
        gateway_env.append({"name": "MODEL_BASE_URL", "value": str(spec["modelBaseUrl"])})
    if spec.get("platformApiUrl"):
        gateway_env.append({"name": "PLATFORM_API_URL", "value": str(spec["platformApiUrl"])})
    annotations = {}
    if meta.get("generation") is not None:
        annotations["aplat.local/generation"] = str(meta["generation"])
    if _persistence(cr)["enabled"]:
        data_volume = {"name": "data", "persistentVolumeClaim": {"claimName": pvc_name(name)}}
    else:
        data_volume = {"name": "data", "emptyDir": {"medium": "Memory", "sizeLimit": "64Mi"}}
    labels = sandbox_labels(name)
    for key, value in (spec.get("labels") or {}).items():
        labels[str(key)] = str(value)
    return {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {
            "name": pod_name(name),
            "namespace": namespace,
            "labels": labels,
            "annotations": annotations,
            "ownerReferences": _owner_ref(cr),
        },
        "spec": {
            "restartPolicy": "Never",
            "automountServiceAccountToken": False,
            "terminationGracePeriodSeconds": 5,
            "securityContext": {
                "runAsNonRoot": True,
                "runAsUser": 10001,
                "runAsGroup": 10001,
                "fsGroup": 10001,
                "seccompProfile": {"type": "RuntimeDefault"},
            },
            "containers": [
                {
                    "name": "runtime",
                    "image": str(spec.get("image") or DEFAULT_RUNTIME_IMAGE),
                    "imagePullPolicy": pull_policy,
                    "env": runtime_env,
                    "ports": [{"containerPort": 8403, "name": "runtime"}],
                    "readinessProbe": _probe(8403),
                    "livenessProbe": _probe(8403),
                    "securityContext": _container_security(),
                    "resources": {
                        "requests": {"cpu": "50m", "memory": "96Mi"},
                        "limits": {"cpu": "500m", "memory": "256Mi"},
                    },
                    "volumeMounts": [{"name": "data", "mountPath": "/data"}],
                },
                {
                    "name": "gateway",
                    "image": str(spec.get("gatewayImage") or DEFAULT_GATEWAY_IMAGE),
                    "imagePullPolicy": pull_policy,
                    "env": gateway_env,
                    "ports": [{"containerPort": 8402, "name": "gateway"}],
                    "readinessProbe": _probe(8402),
                    "livenessProbe": _probe(8402),
                    "securityContext": _container_security(),
                    "resources": {
                        "requests": {"cpu": "50m", "memory": "96Mi"},
                        "limits": {"cpu": "500m", "memory": "256Mi"},
                    },
                    "volumeMounts": [{"name": "data", "mountPath": "/data"}],
                },
            ],
            "volumes": [data_volume],
        },
    }


def build_network_policy(cr: dict[str, Any]) -> dict[str, Any]:
    """Render the egress deny-all NetworkPolicy for the sandbox Pod."""
    meta = cr.get("metadata") or {}
    name = meta.get("name") or "sandbox"
    namespace = meta.get("namespace") or "aplat-sandbox"
    return {
        "apiVersion": "networking.k8s.io/v1",
        "kind": "NetworkPolicy",
        "metadata": {
            "name": f"{name[:52].rstrip('-') or 'sandbox'}-egress",
            "namespace": namespace,
            "labels": {"aplat.local/sandbox": _sandbox_key(name), "app.kubernetes.io/managed-by": "aplat-operator"},
            "ownerReferences": _owner_ref(cr),
        },
        "spec": {
            "podSelector": {"matchLabels": {"aplat.local/sandbox": _sandbox_key(name)}},
            "policyTypes": ["Egress"],
            # No egress rule: all outbound traffic except loopback is denied.
        },
    }


def pod_phase(pod: dict[str, Any] | None) -> str:
    """Map a Pod object to the CR status phase."""
    if not pod:
        return "Pending"
    status = pod.get("status") or {}
    phase = status.get("phase")
    if phase == "Failed":
        return "Failed"
    if phase == "Succeeded":
        return "Succeeded"
    if phase == "Running":
        statuses = status.get("containerStatuses") or []
        expected = len((pod.get("spec") or {}).get("containers") or []) or 2
        if len(statuses) >= expected and all(s.get("ready") for s in statuses):
            return "Ready"
        return "Starting"
    return "Pending"


def _pod_message(pod: dict[str, Any] | None) -> str:
    if not pod:
        return "sandbox pod not created yet"
    status = pod.get("status") or {}
    for cond in status.get("conditions") or []:
        if cond.get("status") == "True" and cond.get("message"):
            return str(cond["message"])[:300]
    for cs in status.get("containerStatuses") or []:
        waiting = (cs.get("state") or {}).get("waiting") or {}
        if waiting.get("reason"):
            detail = waiting.get("message") or ""
            return f"{cs.get('name')}: {waiting['reason']} {detail}".strip()[:300]
    return str(status.get("phase") or "Pending")


def _ttl_expired(cr: dict[str, Any], now: float | None = None) -> bool:
    spec = cr.get("spec") or {}
    ttl = spec.get("ttlSeconds")
    created = (cr.get("metadata") or {}).get("creationTimestamp")
    if not isinstance(ttl, int) or ttl <= 0 or not created:
        return False
    try:
        started = datetime.fromisoformat(str(created).replace("Z", "+00:00"))
    except ValueError:
        return False
    if started.tzinfo is None:
        started = started.replace(tzinfo=timezone.utc)
    now = time.time() if now is None else now
    return now - started.timestamp() >= ttl


def _ensure_pvc(core: Any, claim: dict[str, Any], api_exception: Any) -> None:
    meta = claim["metadata"]
    name, namespace = meta["name"], meta["namespace"]
    try:
        core.read_namespaced_persistent_volume_claim(name, namespace)
    except api_exception as exc:
        if getattr(exc, "status", None) != 404:
            raise
        core.create_namespaced_persistent_volume_claim(namespace, claim)


def _ensure_network_policy(network: Any, policy: dict[str, Any], core_v1_exc: Any) -> None:
    meta = policy["metadata"]
    name, namespace = meta["name"], meta["namespace"]
    try:
        existing = network.read_namespaced_network_policy(name, namespace)
    except core_v1_exc as exc:
        if getattr(exc, "status", None) != 404:
            raise
        network.create_namespaced_network_policy(namespace, policy)
        return
    body = json.loads(json.dumps(policy))
    body["metadata"]["resourceVersion"] = existing.metadata.resource_version
    network.replace_namespaced_network_policy(name, namespace, body)


def _pod_dict(pod_obj: Any, core: Any) -> dict[str, Any]:
    sanitize = getattr(getattr(core, "api_client", None), "sanitize_for_serialization", None)
    if sanitize is not None:
        return sanitize(pod_obj)
    return pod_obj.to_dict() if hasattr(pod_obj, "to_dict") else dict(pod_obj)


def reconcile_one(custom: Any, core: Any, network: Any, cr: dict[str, Any],
                  api_exception: Any) -> str:
    meta = cr.get("metadata") or {}
    name, namespace = meta["name"], meta.get("namespace") or "default"
    if _ttl_expired(cr):
        custom.delete_namespaced_custom_object(GROUP, VERSION, namespace, PLURAL, name)
        LOG.info("sandbox %s/%s expired by ttlSeconds; deleted CR", namespace, name)
        return "Expired"

    _ensure_network_policy(network, build_network_policy(cr), api_exception)
    if _persistence(cr)["enabled"]:
        _ensure_pvc(core, build_pvc(cr), api_exception)

    pod = build_pod(cr)
    pname = pod["metadata"]["name"]
    desired_generation = (pod["metadata"].get("annotations") or {}).get("aplat.local/generation")
    try:
        existing = core.read_namespaced_pod(pname, namespace)
    except api_exception as exc:
        if getattr(exc, "status", None) != 404:
            raise
        existing = None
    if existing is not None:
        current_generation = (existing.metadata.annotations or {}).get("aplat.local/generation")
        if desired_generation and current_generation and current_generation != desired_generation:
            core.delete_namespaced_pod(pname, namespace)
            LOG.info("sandbox %s/%s generation changed; recreating pod", namespace, name)
            existing = None
    if existing is None:
        try:
            core.create_namespaced_pod(namespace, pod)
            LOG.info("sandbox %s/%s created pod %s", namespace, name, pname)
        except api_exception as exc:
            if getattr(exc, "status", None) != 409:
                raise
        pod_obj = _pod_dict(core.read_namespaced_pod(pname, namespace), core)
    else:
        pod_obj = _pod_dict(existing, core)
    phase = pod_phase(pod_obj)
    new_status = {
        "phase": phase,
        "podName": pname,
        "podIP": ((pod_obj.get("status") or {}).get("podIP") or ""),
        "observedGeneration": meta.get("generation", 0),
        "message": _pod_message(pod_obj),
        "updatedAt": datetime.now(timezone.utc).isoformat(),
    }
    old_status = cr.get("status") or {}
    comparable = {k: v for k, v in new_status.items() if k != "updatedAt"}
    old_comparable = {k: old_status.get(k) for k in comparable}
    if comparable != old_comparable:
        custom.patch_namespaced_custom_object_status(
            GROUP, VERSION, namespace, PLURAL, name, {"status": new_status},
            _content_type="application/merge-patch+json",
        )
        LOG.info("sandbox %s/%s phase=%s", namespace, name, phase)
    return phase


def reconcile_all(custom: Any, core: Any, network: Any, api_exception: Any) -> dict[str, int]:
    items = custom.list_cluster_custom_object(GROUP, VERSION, PLURAL).get("items", [])
    counts: dict[str, int] = {}
    for cr in items:
        meta = cr.get("metadata") or {}
        label = f"{meta.get('namespace', 'default')}/{meta.get('name', '?')}"
        try:
            phase = reconcile_one(custom, core, network, cr, api_exception)
        except Exception as exc:  # noqa: BLE001 - one bad CR must not stop the loop
            LOG.exception("reconcile %s failed: %s", label, exc)
            counts["Error"] = counts.get("Error", 0) + 1
            continue
        counts[phase] = counts.get(phase, 0) + 1
    return counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="aplat Kubernetes AgentSandbox operator")
    parser.add_argument("--interval", type=float, default=1.0, help="reconcile interval in seconds")
    parser.add_argument("--once", action="store_true", help="reconcile once and exit")
    parser.add_argument("--kubeconfig", default=None, help="kubeconfig path for local runs")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        from kubernetes import client, config
        from kubernetes.client.rest import ApiException
    except ImportError as exc:  # pragma: no cover - exercised in cluster image
        raise SystemExit("kubernetes client missing; install agent-runtime[k8s]") from exc
    try:
        config.load_incluster_config()
    except Exception:  # noqa: BLE001 - not in cluster: use kubeconfig
        config.load_kube_config(config_file=args.kubeconfig)
    custom = client.CustomObjectsApi()
    core = client.CoreV1Api()
    network = client.NetworkingV1Api()
    while True:
        try:
            counts = reconcile_all(custom, core, network, ApiException)
            LOG.info("reconcile: %s", counts)
        except Exception as exc:  # noqa: BLE001 - CRD may not be installed yet
            LOG.warning("reconcile loop error: %s", exc)
        if args.once:
            return 0
        time.sleep(max(0.2, args.interval))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
