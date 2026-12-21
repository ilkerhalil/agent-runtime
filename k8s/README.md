# Kubernetes AgentSandbox operator

`agent_runtime.k8s_operator` is a small Kubernetes operator for the platform's agent sandbox.
It watches `AgentSandbox` custom resources (`platform.aplat.local/v1alpha1`) and reconciles each
one into:

- a **single Pod** with two containers — `runtime` (`:8403`) and `gateway` (`:8402`) — sharing
  loopback and `/data`. `/data` is a **PersistentVolumeClaim** (`<name>-data`, default `1Gi`) for
  session/memory persistence across Pod recreation; set `spec.persistence.enabled: false` to use an
  in-memory `emptyDir` (`64Mi`) instead;
- a **PersistentVolumeClaim** for `/data` (when persistence is enabled), with the same
  ownerReferences as the Pod and NetworkPolicy;
- ownerReferences on both the Pod and the NetworkPolicy, so deleting the CR garbage-collects them;
- status updates (`phase`: `Pending` / `Starting` / `Ready` / `Failed`, `podName`, `podIP`,
  `observedGeneration`, `message`, `updatedAt`).

## Security boundary

- Pod: `automountServiceAccountToken: false`, `runAsNonRoot`, uid/gid `10001`, `seccompProfile:
  RuntimeDefault`, no hostNetwork/hostPath, `restartPolicy: Never`.
- Each container: `readOnlyRootFilesystem: true`, `allowPrivilegeEscalation: false`,
  `capabilities.drop: [ALL]`, non-root, CPU/memory requests+limits, `/healthz` probes.
- `NetworkPolicy` (`<name>-egress`): `policyTypes: [Egress]` with **no egress rule**, i.e. deny all
  outbound traffic from the sandbox (loopback between runtime and gateway still works, DNS and
  external IPs fail). No Service is created for the sandbox; invocation in the drill is via
  `kubectl exec`.
- The `aplat-sandbox` namespace is labeled `pod-security.kubernetes.io/enforce: restricted`.
- The gateway sidecar is only on `127.0.0.1:8402`; runtime reaches it with `GATEWAY_URL`.

## Files

| File | Purpose |
|---|---|
| `crd.yaml` | `AgentSandbox` CRD (`spec.agent`, optional `traceId`, images, `modelMode`, URLs, `ttlSeconds`, `persistence`, labels; `status` subresource) |
| `rbac.yaml` | namespaces `aplat-operator` / `aplat-sandbox` (restricted), ServiceAccount, ClusterRole + binding |
| `operator.yaml` | operator Deployment (single replica, non-root, read-only rootfs, cap-drop ALL) |
| `Dockerfile` | operator image with `agent-runtime[k8s]` (`kubernetes` client) |
| `examples/sandbox.yaml` | sample `AgentSandbox` (`demo-sandbox`, `claim-triage`, stub model) |

## Install (kind)

```bash
cd ~/projects/agent-platform
docker build -q -f agent-runtime/k8s/Dockerfile -t aplat-operator:local agent-runtime
kind create cluster --name aplat --wait 120s
kind load docker-image aplat-runtime:local aplat-gateway:local aplat-operator:local --name aplat
kubectl --context kind-aplat apply -f agent-runtime/k8s/crd.yaml
kubectl --context kind-aplat wait --for=condition=established crd/agentsandboxes.platform.aplat.local --timeout=60s
kubectl --context kind-aplat apply -f agent-runtime/k8s/rbac.yaml
kubectl --context kind-aplat apply -f agent-runtime/k8s/operator.yaml
kubectl --context kind-aplat -n aplat-operator rollout status deployment/aplat-operator --timeout=120s
kubectl --context kind-aplat apply -f agent-runtime/k8s/examples/sandbox.yaml
kubectl --context kind-aplat -n aplat-sandbox get agentsandbox,pods,networkpolicy
```

Run the same flow end-to-end (builds/loads images, waits for `Ready`, runs a task inside the pod
via `kubectl exec`, proves direct-IP and DNS egress fail, verifies the pod securityContext and
ownerReference GC, prints `K8S_OK`):

```bash
.venv/bin/python scripts/k8s_demo.py
```

Delete the cluster when finished: `kind delete cluster --name aplat`.

## Behaviour notes and limits

- The operator is a single-replica **polling** reconciler (default 1s); it is not a leader-elected
  controller.
- Changing `spec` bumps `metadata.generation`; the operator detects the generation annotation on
  the Pod, deletes and recreates it. `ttlSeconds` deletes the CR after the age expires (GC removes
  the Pod/NetworkPolicy).
- Ingress is not restricted by the NetworkPolicy (kubelet probes must reach the Pod); the sandbox
  has no Service and runtime is only invoked through `kubectl exec` in the drill. The egress
  deny-all policy is what isolates it from the network.
- Kind's default kindnet enforces the egress NetworkPolicy (verified with both `1.1.1.1` and
  `example.com` failing inside the pod). On other CNIs, check that your CNI enforces
  `NetworkPolicy` Egress.
- When persistence is enabled (default) `/data` is a `PersistentVolumeClaim`; the runtime SQLite
  `session`/`memory` tables survive Pod recreation (generation change). Deleting the CR/TTL expiry
  garbage-collects the PVC too, so longer-lived memory requires keeping the CR long enough or
  backing up the PVC. Session history is capped at the last 20 user/assistant text messages and
  never stores system prompts, tool calls or raw tool payloads. `persistence.enabled: false` uses an
  in-memory `emptyDir`.
- Unit tests for the manifest builders/status mapping/reconcile loop use fake Kubernetes clients:
  `agent-runtime/tests/test_k8s_operator.py`; the live drill is `scripts/k8s_demo.py`.
