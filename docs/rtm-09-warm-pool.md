# RTM-09: warm box pool

**State:** measured, not built. Boxes stay Kubernetes Jobs.

## Numbers

Single-node laptop numbers (k3s 1.30.4 in one container, WSL2, sequential starts). Not the
numbers of a cluster. `python tests/load/warmpool.py --runs 20` repeats them.

| seconds (20 starts each)  |  p50 |  p95 |
|---------------------------|------|------|
| Job: request to process   | 0.55 | 0.66 |
| - of it scheduling        | 0.03 | 0.04 |
| - of it container start   | 0.52 | 0.62 |
| Job: imports              | 1.73 | 2.55 |
| Job: package check        | 0.00 | 0.01 |
| Job: request to checked   | 2.29 | 3.12 |
| Warm pool: claim to ready | 0.03 | 0.04 |

Idle: 95 MiB per warm box (imports already loaded; pool of 3), 20 MiB for the sandbox
controller. The box image was already on the node, so no image pull is in these numbers.

So a pool that only saves scheduling and container start gains about 0.5 s of 2.3 s. Most of
the time is Python imports, which a pool saves too only if the waiting box has done them.

The box image gets a harmless command and no secrets. "Request to process" is from the API call
to the first statement of the process (Job: create suspended, Secret, resume, as the controller
does it). A claimed box
still has to get its run and check its package.

## Why no pool: no safe way to give a waiting box its secrets

A warm box runs before the run is known. `run_token` and `LLM_KEY` must reach that one box after
the claim, and not through something the namespace can read. agent-sandbox v1.0.15 offers no
such way (paths in its source tree):

- `SandboxClaim.spec.env` is `name` and `value` only, no Secret reference, so the token would sit
  in a custom resource; and such a claim "will always be cold-started"
  (`extensions/api/v1beta1/sandboxclaim_types.go`;
  `claimForcesColdStart` in `extensions/controllers/sandboxclaim_controller.go`).
- `spec.volumeClaimTemplates` also forces a cold start (same files).
- `spec.additionalPodMetadata` is labels and annotations: readable by whoever can read pods.
- A running pod's spec takes no new Secret, and a Secret named in the template would reach every
  pooled pod.
- The project's late-binding example leaves delivery to the application: the worker opens an HTTP
  listener and the dispatcher POSTs the session to the pod IP, in plain text, protected by a
  NetworkPolicy (`site/content/docs/use-cases/anthropic-managed-agents/_index.md`).

## Option, and the question security has to answer

Our own delivery: the waiting box opens a listener with a key made in the pod; after the claim
the controller sends the run's environment over TLS, once, to the claimed pod's IP; a
NetworkPolicy lets only the controller in.

**Open question:** may a box, which runs agent code and has no ingress today, accept a
connection that carries its credentials, and what proves to the controller that the key it is
talking to belongs to the pod it claimed (the pod could publish it as an annotation; is that
enough)?

Also needed then: `networkPolicyManagement: Unmanaged` on the `SandboxTemplate` (the project's
default policy allows the public internet), the escape checks repeated on pooled pods (not done
here), and a used box deleted, never returned (deleting the claim does that).
