"""A box is one Kubernetes Job per run and attempt and the Secret it owns. These objects are
the only state.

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
ATTEMPT_LABEL = "platform.local/attempt"
FINALIZER = "platform.local/llm-key"
UID = 10001


def name_of(run_id: str, attempt: int) -> str:
    return f"box-{run_id.removeprefix('run_')}-{attempt}"


def job_manifest(settings: Settings, spec: BoxSpec) -> dict[str, Any]:
    name = name_of(spec.run_id, spec.attempt)
    labels = {
        "app": APP,
        RUN_ID_LABEL: spec.run_id,
        ATTEMPT_LABEL: str(spec.attempt),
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
        "image": spec.image or settings.box_image,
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
        attempt=int(job.metadata.labels[ATTEMPT_LABEL]),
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

    def _read(self, run_id: str, attempt: int) -> Any:
        try:
            return self.batch.read_namespaced_job(name_of(run_id, attempt), self.settings.namespace)
        except ApiException as exc:
            if exc.status == 404:
                return None
            raise

    def _patch(self, run_id: str, attempt: int, body: dict[str, Any]) -> None:
        self.batch.patch_namespaced_job(name_of(run_id, attempt), self.settings.namespace, body)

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

    def start(self, run_id: str, attempt: int, secrets: dict[str, str]) -> None:
        job = self._read(run_id, attempt)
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
        self._patch(run_id, attempt, {"spec": {"suspend": False}})

    def get(self, run_id: str, attempt: int) -> BoxState | None:
        job = self._read(run_id, attempt)
        return None if job is None else _state(job)

    def _select(self, selector: str) -> list[BoxState]:
        jobs = self.batch.list_namespaced_job(self.settings.namespace, label_selector=selector)
        return [_state(job) for job in jobs.items]

    def of_run(self, run_id: str) -> list[BoxState]:
        return sorted(self._select(f"{RUN_ID_LABEL}={run_id}"), key=lambda box: box.attempt)

    def list(self) -> list[BoxState]:
        return self._select(f"app={APP}")

    def release(self, run_id: str, attempt: int) -> None:
        try:
            self._patch(run_id, attempt, {"metadata": {"finalizers": None}})
        except ApiException as exc:
            if exc.status != 404:
                raise

    def delete(self, run_id: str, attempt: int) -> None:
        state = self.get(run_id, attempt)
        if state is None:
            return
        try:
            # Suspending kills the pod now, even while the finalizer still holds the Job.
            if not state.ended:
                self._patch(run_id, attempt, {"spec": {"suspend": True}})
            # Foreground: the Job stays until its pod is gone, so the next attempt can wait.
            self.batch.delete_namespaced_job(
                name_of(run_id, attempt), self.settings.namespace, propagation_policy="Foreground"
            )
        except ApiException as exc:
            if exc.status != 404:
                raise
