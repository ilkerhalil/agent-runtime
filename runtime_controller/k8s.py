"""A box is one Kubernetes Job and the Secret it owns. These objects are the only state.

The Job is created suspended, gets its Secret and is then resumed. A finalizer keeps it until
its LLM key is deleted, also when the TTL controller or a person removes it.
"""

from typing import Any

from kubernetes import client
from kubernetes.client.rest import ApiException

from .config import Settings
from .provider import BoxSpec, BoxState, Phase

APP = "agent-box"
RUN_ID_LABEL = "platform.local/run-id"
FINALIZER = "platform.local/llm-key"
UID = 10001


def name_of(run_id: str) -> str:
    return "box-" + run_id.removeprefix("run_")


def job_manifest(settings: Settings, spec: BoxSpec) -> dict[str, Any]:
    name = name_of(spec.run_id)
    labels = {
        "app": APP,
        RUN_ID_LABEL: spec.run_id,
        "platform.local/tenant": spec.tenant,
        "platform.local/agent": spec.agent,
    }
    env: list[dict[str, Any]] = [{"name": k, "value": v} for k, v in spec.env.items()]
    env += [
        {"name": key, "valueFrom": {"secretKeyRef": {"name": name, "key": key}}}
        for key in ("RUN_TOKEN", "LLM_KEY")
    ]
    env += [{"name": "HOME", "value": "/work"}, {"name": "TMPDIR", "value": "/work"}]
    resources = {
        "requests": {"cpu": settings.cpu_request, "memory": settings.memory_request},
        "limits": {
            "cpu": settings.cpu_limit,
            "memory": settings.memory_limit,
            "ephemeral-storage": "256Mi",
        },
    }
    container = {
        "name": "box",
        "image": settings.box_image,
        "imagePullPolicy": "IfNotPresent",
        "env": env,
        "resources": resources,
        "securityContext": {
            "allowPrivilegeEscalation": False,
            "readOnlyRootFilesystem": True,
            "capabilities": {"drop": ["ALL"]},
        },
        "volumeMounts": [{"name": "work", "mountPath": "/work"}],
    }
    pod = {
        "restartPolicy": "Never",
        "automountServiceAccountToken": False,
        "enableServiceLinks": False,
        "terminationGracePeriodSeconds": 30,
        "securityContext": {
            "runAsNonRoot": True,
            "runAsUser": UID,
            "runAsGroup": UID,
            "fsGroup": UID,
            "seccompProfile": {"type": "RuntimeDefault"},
        },
        "containers": [container],
        "volumes": [{"name": "work", "emptyDir": {"sizeLimit": "128Mi"}}],
    }
    return {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {"name": name, "labels": labels, "finalizers": [FINALIZER]},
        "spec": {
            "suspend": True,
            "backoffLimit": 0,
            "activeDeadlineSeconds": spec.deadline_seconds,
            "ttlSecondsAfterFinished": settings.ttl_seconds_after_finished,
            "template": {"metadata": {"labels": labels}, "spec": pod},
        },
    }


def _state(job: Any) -> BoxState:
    status = job.status
    phase: Phase = "pending"
    reason = None
    for condition in status.conditions or []:
        if condition.status != "True":
            continue
        if condition.type == "Complete":
            phase = "succeeded"
        elif condition.type == "Failed":
            phase, reason = "failed", condition.reason
    if phase == "pending" and status.ready:
        phase = "running"
    return BoxState(
        run_id=job.metadata.labels[RUN_ID_LABEL],
        phase=phase,
        reason=reason,
        created_at=job.metadata.creation_timestamp,
        started=not job.spec.suspend,
        deleting=job.metadata.deletion_timestamp is not None,
        holds_key=FINALIZER in (job.metadata.finalizers or []),
    )


class KubernetesJobs:
    def __init__(self, settings: Settings, api: client.ApiClient) -> None:
        self.settings = settings
        self.batch = client.BatchV1Api(api)
        self.core = client.CoreV1Api(api)

    def _read(self, run_id: str) -> Any:
        try:
            return self.batch.read_namespaced_job(name_of(run_id), self.settings.namespace)
        except ApiException as exc:
            if exc.status == 404:
                return None
            raise

    def _patch(self, run_id: str, body: dict[str, Any]) -> None:
        self.batch.patch_namespaced_job(name_of(run_id), self.settings.namespace, body)

    def create(self, spec: BoxSpec) -> bool:
        try:
            self.batch.create_namespaced_job(
                self.settings.namespace, job_manifest(self.settings, spec)
            )
        except ApiException as exc:
            if exc.status == 409:
                return False
            raise
        return True

    def start(self, run_id: str, secrets: dict[str, str]) -> None:
        job = self._read(run_id)
        if job is None:
            raise LookupError(f"the box of {run_id} was deleted")
        owner = {
            "apiVersion": "batch/v1",
            "kind": "Job",
            "name": job.metadata.name,
            "uid": job.metadata.uid,
        }
        secret = {
            "apiVersion": "v1",
            "kind": "Secret",
            "metadata": {
                "name": job.metadata.name,
                "labels": {"app": APP, RUN_ID_LABEL: run_id},
                "ownerReferences": [owner],
            },
            "immutable": True,
            "stringData": secrets,
        }
        try:
            self.core.create_namespaced_secret(self.settings.namespace, secret)
        except ApiException as exc:
            if exc.status != 409:  # a concurrent request made it
                raise
        self._patch(run_id, {"spec": {"suspend": False}})

    def get(self, run_id: str) -> BoxState | None:
        job = self._read(run_id)
        return None if job is None else _state(job)

    def list(self) -> list[BoxState]:
        jobs = self.batch.list_namespaced_job(self.settings.namespace, label_selector=f"app={APP}")
        return [_state(job) for job in jobs.items]

    def release(self, run_id: str) -> None:
        try:
            self._patch(run_id, {"metadata": {"finalizers": None}})
        except ApiException as exc:
            if exc.status != 404:
                raise

    def delete(self, run_id: str) -> None:
        state = self.get(run_id)
        if state is None:
            return
        try:
            # Suspending kills the pod now, even while the finalizer still holds the Job.
            if not state.ended:
                self._patch(run_id, {"spec": {"suspend": True}})
            self.batch.delete_namespaced_job(
                name_of(run_id), self.settings.namespace, propagation_policy="Background"
            )
        except ApiException as exc:
            if exc.status != 404:
                raise
