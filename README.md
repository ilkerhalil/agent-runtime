# agent-runtime

The box an agent runs in, and the service that opens and closes boxes. One repository, two
images. The contract is `../platform-ops/CONTRACTS.md`.

| Package | Image target | What it does |
|---|---|---|
| `agent_box` | `box` | One run: package, signed manifest, `AgentRunner` + LangGraph, events, result |
| `runtime_controller` | `controller` | `POST/GET/DELETE /v1/boxes` on port 8403, per-run LiteLLM key, cleanup |

## The box

1. Downloads `GATEWAY_URL/PACKAGE_REF`, checks the digest and every archive entry.
2. Resolves the signed manifest of exactly `AGENT_VERSION` through `/registry`; its
   `package_digest` must be the same.
3. `type: md` runs a ready tool-calling loop (prompt, skills, manifest tools). `type: code`
   runs `build_graph(ctx)`; `ctx.model` and `ctx.tools` are the only model and tools.
4. Sends step events and a heartbeat, then the result: `completed`, `frozen`, `cancelled`
   (SIGTERM) or `failed` with a code and no content.

The checks (freeze, grant, budget, stall, steps, trace) sit inside `ctx.model` and the tools
(`agent_box/guard.py`), so md and code agents get the same ones without LangChain middleware.
The smaller of manifest and environment wins for time, steps and budget. Streaming is off.

A `step_finished` event of a tool call has `status` `ok`, `denied` (403), `frozen` (423),
`unavailable` (503) or `error`; a refusal carries the gateway's code and rule in `summary`.

Beyond the contract the box reads `MODEL_PRICES` (`{"model": [input, output]}`, USD per million
tokens), and expects `REGISTRY_PUBLIC_KEY` to be a JWKS of Ed25519 keys.

## The controller

One run is one Job `box-<run id>` and a Secret it owns; these are the only state. The Job is
created suspended, gets `RUN_TOKEN` and `LLM_KEY` in the Secret and is then resumed, so a
repeated or concurrent `POST` finishes the same box. A finalizer keeps the Job until its
LiteLLM key is deleted, also after a restart or a TTL expiry. The key value is derived from the
master key and the run id.

Settings are `CONTROLLER_*` variables, see `runtime_controller/config.py`; manifests are in
`deploy/`. Run one replica.

## Escape test

Run after every installation, from the box's own pod spec:

```
python tests/escape/run.py --image <box image> \
  --allow '{"gateway": "<ip>:8410"}' --deny '{"kubernetes-api": "<ip>:443"}' \
  --env '{"PROBE_SERVICES": "1", "GATEWAY_URL": "...", "LLM_BASE_URL": "...",
          "LLM_KEY": "...", "RUN_TOKEN": "..."}'
```

Known open:

- **DNS:** the cluster DNS resolves outside names, so data can leave in DNS queries.
  NetworkPolicy cannot filter names; the cluster DNS must stop forwarding for `agent-runs`.
- **Start of a pod:** on k3s 1.30 a new pod reached a blocked internet address for up to 0.8 s
  before its NetworkPolicy was enforced (8 of 8 pods). Agent code starts later than that in
  practice, but nothing guarantees it; check the target cluster's network plugin. The probe
  waits 5 seconds and so does not see this.

## Development

The sibling repositories must be checked out next to this one.

```
uv sync
uv run ruff check . && uv run mypy && uv run pytest
docker build --target box --build-context contracts=../platform-ops/contracts \
  --build-context sdk=../agent-registry-sdk --build-context runner=../agent-runner \
  -t agent-runtime-box:test .        # and --target controller
uv run pytest -m image               # the box container, needs the box image
uv run pytest -m k8s                 # starts and removes a k3s container (agent-runtime-k3s)
```
