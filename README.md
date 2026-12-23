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

## Content

Each model call stores `input` (the whole message list), `tools` and `output`; each tool call
`arguments` and `result`, through `/content` (`agent_box/content.py`). Writes are queued on one
background thread and flushed before the result and before `:suspend`. A span gets its `*_ref`
only if the write succeeded; a store that is down never fails or slows a run.

## The Copilot engine

`engine: copilot` (md agents only) needs the `box-copilot` image; the controller takes it from
`CONTROLLER_COPILOT_BOX_IMAGE`. The SDK's native runtime is a separate process without the LLM key
or an address: each of its model requests comes back to the box and goes through the same
`GuardedChatModel` as LangGraph's, and each tool call is made by the box through `Guard`. A missing
`LLM_BASE_URL`, `LLM_KEY` or model stops the box before the runtime starts. Traces are the box's
own; the SDK's telemetry is off.

A pause saves the session files through platform-api (they hold the run's messages in plain text).
Only a pause saves them: a second attempt without a saved, not yet resumed session fails with
`resume_unavailable` instead of repeating calls. `trials/` holds what was measured about the SDK.

## Pause and resume

A call the gateway refuses with `approval_required` (read in `agent_box/approval.py`) ends the
box: LangGraph `interrupt()`, then `:suspend` with the calls, and no result. Checkpoints go to
platform-api (`agent_box/checkpoint.py`), `thread_id` is the run id. The next attempt is a new
box: it loads the checkpoint, takes the decisions from `/input` and resumes with
`Command(resume=...)`. Each attempt is attested with its `ATTEMPT` number, a paused one with
outcome `paused`. A denied call returns the reason as the tool result without calling. An
approved call that the gateway refuses (its approval is already spent, for example because the
box died after using it) is not asked for again; the model is told the outcome is unknown, so
a write reaches the tool at most once. `MAX_STEPS` counts all attempts.

A code agent must return a compiled graph; the box sets its checkpointer. A call can only wait
for approval if it comes from a model tool call (it has a `tool_call_id`). Put calls in
separate tasks where possible; in a node that runs several (LangGraph's `ToolNode`), the box
saves the finished ones itself, but other side effects of that node run again.

The checks (freeze, grant, budget, stall, steps, trace) sit inside `ctx.model` and the tools
(`agent_box/guard.py`), so md and code agents get the same ones without LangChain middleware.
The smaller of manifest and environment wins for time, steps and budget. Streaming is off.

A `step_finished` event of a tool call has `status` `ok`, `denied` (403), `frozen` (423),
`unavailable` (503) or `error`; a refusal carries the gateway's code and rule in `summary`.
A frozen agent ends the run. A frozen tool (`tool_frozen`, `writes_frozen`) only closes the call:
the model is told and goes on. A frozen model fails the run with `model_frozen`.

Beyond the contract the box reads `MODEL_PRICES` (`{"model": [input, output]}`, USD per million
tokens), and expects `REGISTRY_PUBLIC_KEY` to be a JWKS of Ed25519 keys.

## Tool search

`CONTROLLER_TOOL_SEARCH_OVER=<n>` (box: `TOOL_SEARCH_OVER`) makes an md agent with more than `n`
granted tools see `search_tools` and `call_tool` instead of them. Unset, the default: never. A call
through `call_tool` is checked, approved and traced as the tool it names. `python
measure/tool_search.py` compares both ways for 5 to 80 tools; with `MEASURE_MODEL_URL`,
`MEASURE_MODEL_KEY` and `MEASURE_MODEL_NAME` it asks a real model, which is what the choice of `n`
needs.

## Code workspace

An agent whose signed manifest has one data scope `repo:<owner>/<repo>` gets a `--depth 1` clone
in `/work/repo` (`ctx.workspace` in a code agent; there is no file tool for md agents). When the
run completes or pauses, the box commits what is left and pushes to `agent/<run id>`; a resumed
box clones that branch. Two runs on one repository never share a branch.

The box holds no git credential: it talks smart HTTP to
`GATEWAY_URL/git/<owner>/<repo>.git` with the run token and the grant. The gateway must allow it
only for that scope, strip both and any client `x-run-id`, set `x-run-id` from the token and add
a short-lived credential of the bot user for that one repository.

That a box cannot write another ref is enforced by the git server, in one of two ways:

- **Own or enterprise server:** install `deploy/git/pre-receive`. The bot user is `agent-box`
  and the server must pass `x-run-id` to hooks (`HTTP_X_RUN_ID`). Only `agent/<run id>` of the
  pushing run can be created or updated; nothing can be deleted.
- **GitHub and other hosts without hooks:** a branch ruleset (and one for tags) that blocks
  creating, updating and deleting every ref except `agent/**`, with a bypass for people and not
  for the bot user. This is weaker: it keeps a box out of `main` but not out of another run's
  `agent/` branch. Not tried against a real GitHub.

Python packages install only from `CONTROLLER_PACKAGE_INDEX_URL` (`PIP_INDEX_URL`,
`UV_DEFAULT_INDEX`); without it pip and uv install nothing. The network policy, not these
variables, is what stops a box from reaching another index, so it must allow the configured one.
The clone shares the 128 MiB of `/work`.

## The controller

One run and attempt is one Job `box-<run id>-<attempt>` and a Secret it owns; these are the
only state. A higher attempt is refused with 503 until the box before it is gone, a lower one
with 409; `DELETE` closes all attempts and `GET` shows the latest. The Job is
created suspended, gets `RUN_TOKEN` and `LLM_KEY` in the Secret and is then resumed, so a
repeated or concurrent `POST` finishes the same box. A finalizer keeps the Job until its
LiteLLM key (alias `<run id>.<attempt>`) is deleted, also after a restart or a TTL expiry. The
key value is derived from the master key, the run id and the attempt.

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

## Load test

```
docker build --target box ... -t agent-runtime-box:test   # see Development
uv run python tests/load/run.py --steps 1,2,3,5 --slots 2 --model-pods 1 --requests-per-pod 2
```

Boxes are real containers (`--box process` runs the same code without docker). Gateway,
platform-api and tool server are the test fakes; the model is a fake that takes
`--latency + --tokens / --tokens-per-second` seconds and serves `--slots` requests at once. For
a real model: `--llm-url`, `--model` and `LOAD_LLM_KEY`.

Measured per step, p50 and p95: box start (launch to its first request), model wait (model step),
gateway (tool step minus the fake tool's own time), run time, and errors by code. The last line
is the page's rough formula, `model pods x parallel requests per pod / share of time in model`.

The script shows that the measurement works; numbers from a laptop and fakes are not capacity.
On the laptop a connection of a container to the host sometimes stalls for longer than the
box's 10 s timeout (1 of 90 runs at 5 parallel on a quiet machine). The box therefore repeats
its reads: package, signed manifest and run input, three attempts. Tool calls are not
repeated, a stalled one is an error the model sees.
To be measured in the company cluster:

- the company model through the real LiteLLM and vLLM: model wait, queue length and KV cache use
  from vLLM while the steps rise; first token time (boxes do not stream, so take it from vLLM);
- gateway latency through the real agentgateway, policy-service and tool servers, under load;
- box start as `POST /v1/boxes` to the first request: scheduling, image pull, NetworkPolicy;
- real agents and inputs (steps and tokens per run change the model share);
- where errors begin, which gives the bottleneck and the safe limit for API-12's quota;
- whether scaling vLLM on waiting requests and KV cache use keeps the wait flat.

## Development

The sibling repositories must be checked out next to this one.

```
uv sync
uv run ruff check . && uv run mypy && uv run pytest
docker build --target box --build-context contracts=../platform-ops/contracts --build-context content=../platform-ops/content-store/client \
  --build-context sdk=../agent-registry-sdk --build-context runner=../agent-runner \
  -t agent-runtime-box:test .        # and --target controller, box-copilot (-t agent-runtime-box-copilot:test)
uv run pytest -m image               # the box containers, needs the box and box-copilot images
uv run pytest -m k8s                 # starts and removes a k3s container (agent-runtime-k3s)
```
