# Engine trials (RTM-01, feasibility half of RTM-07)

Throwaway-grade code, not part of any image we ship. No company model was used: every number
below is against `fake_model.py`. **No engine decision is made here.**

## Run

```
uv sync && uv run pytest && uv run ruff check . && uv run mypy   # scorer and cases, no docker
uv run python run_trial.py            # builds the image, runs all groups, results/ (needs docker)
uv run python run_trial.py langgraph  # one group: locked, defaults, langgraph, pause
```

The image build downloads the Copilot runtime (1.0.129) from GitHub releases, anonymously. A closed
build network needs a mirror (`COPILOT_CLI_DOWNLOAD_BASE_URL`). At run time the job container sits
on a docker `--internal` network with the fake model only; it resolves names through the fake,
which logs every query, and `strace` logs every `connect()`.

### Benchmark against the company LiteLLM (when we have it)

```
BENCH_BASE_URL=https://<litellm>/v1 BENCH_API_KEY=... BENCH_MODELS=model-a,model-b \
  uv run python benchmark.py --details results/bench.json
```

25 Turkish cases (`cases.py`): right tool 4, right arguments 5, no tool 4, missing information 4,
several tools 4, refusal 4. Tools are stubs; nothing is executed.

- right tool: the same set of tool names as expected (none for no-tool, missing-info, refusal)
- right args: only for cases that expect a call; extra or missing arguments are wrong
- broken JSON: calls whose arguments are not a JSON object
- asked: missing-info cases answered without a call and with a `?` (rough)
- a refusal is scored only as "called no tool"; read the answers in `--details`
- a request that fails is counted under `errors`, not as a wrong answer

The scoring is proven in `tests/test_benchmark.py`: a good fake scores 25/25 and 13/13, a
wrong-tool fake 0, a broken-JSON fake is counted as broken and gets no argument point.

## Copilot SDK: what is true

`microsoft-copilot-sdk` 2.0.16 (MIT, classified "Alpha"; `github-copilot-sdk` 1.x is marked
deprecated). It drives a native runtime, a separate download. 2.x settings, as used here:

| What | Setting |
|---|---|
| Client | `CopilotClient(mode="empty", runtime=..., github={"use_logged_in_user": False})` |
| Own endpoint | `inference={"providers": [{"name", "type": "openai", "wire_api": "completions", "base_url", "api_key"}], "models": [{"id", "provider"}]}`, `model="<provider>/<id>"` |
| No GitHub model backend | `github={"capi": {"enabled": False}}` |
| Allowed tools | `tools={"available_tools": ["custom:x", "builtin:bash"], "definitions": [...]}` (required in empty mode, as is `base_directory` or `session_fs`) |
| Pre-tool hook | `hooks={"handlers": {"on_pre_tool_use": f}}` returning `{"permissionDecision": "allow" \| "deny", ...}` |
| Telemetry | client `observability={"telemetry": {"otlp_endpoint", "otlp_protocol", "capture_content"}}` |
| Separate process | `RuntimeConnection.for_spawned_stdio()`; the default is in-process |

The Notion page's names are right in substance; the 2.x options are grouped as above
(`inference.providers`, `github.capi.enabled`).

## Observed

| Question | Result |
|---|---|
| Starts and finishes a job without a GitHub login | yes, stdio and in-process |
| Custom tool not in `available_tools` | handler not called: "Tool 'delete_order' does not exist" |
| `bash` not in `available_tools` | not run (no marker file): "Tool 'bash' does not exist" |
| `bash` listed, hook allows (control) | runs, marker file created |
| Hook returns `deny` | shell and custom tool not run; the model gets the reason |
| **Hook raises or returns nothing, approve-all permission handler** | **the call runs (fail-open)** |
| Hook raises, no permission handler, or one that rejects | the call does not run |
| Hook allows, permission handler rejects | runs: `allow` skips the permission handler |
| Client killed with a tool call open, new runtime process on a copy of the session files | the result is accepted and the session finishes; the tool is not invoked again (`pause_job.py`) |
| Custom tool, no permission handler, hook allows | runs: `allow` does not ask the permission handler |
| No provider, capi off | `create_session` fails: "A model selection is required" |
| No provider, capi on, no login | fails: "This session is not signed in" |
| Hosts tried (empty and coding-agent mode with a provider) | only the fake model and its OTLP paths |
| Control: a GitHub token and capi on | tries `api.github.com` (recorded by the sinkhole) |
| Telemetry, `capture_content=False` | spans and metrics hold no prompt, arguments or results |
| Telemetry, `capture_content=True` (control) | they do |
| Session files under `base_directory` | `events.jsonl` and `workspace.yaml` hold the prompt in plain text, also in empty mode |
| System prompt in empty mode | 7777 characters, "You are GitHub Copilot, an AI coding agent built by GitHub...", plus reminder and date messages |

So an adapter must: let the hook catch everything and answer `deny`; give a permission handler that
rejects; keep `base_directory` on the box's throwaway disk; replace the system prompt
(`system_message`). `agent_box/copilot.py` does all four.

## Same job, both engines, same fake

| | LangGraph 1.3.6 / LangChain 1.7.1 | Copilot SDK 2.0.16 |
|---|---|---|
| Tool called, answer returned | yes | yes |
| First model request | 372 bytes, no system prompt | 8671 bytes, 7777 characters of system prompt |
| Time per scenario (not a benchmark) | 0.01 to 0.1 s | 0.3 to 0.7 s |
| Unknown tool or shell | error text to the model | error text to the model |
| Pre-tool check denies | tool not run | tool not run |
| Pre-tool check raises | run fails (fail-closed) | falls through to the permission handler |
| Required argument missing | **tool is called with `{}`** (dict schema is not validated) | not called, error to the model |
| Arguments not JSON | **run ends with an empty answer, no error** | parse error to the model, which goes on |
| Limit of 3 on an endless tool loop | `ToolCallLimitMiddleware` ends with a message | `max_tool_turns` raises an error |
| Network | only the fake | only the fake |
| Files written | none (no checkpointer) | session state with the prompt |
| Token usage reported | yes | yes (`assistant.usage`) |

## Still to measure with the company model

- The benchmark table per candidate model, on LiteLLM and vLLM.
- Both engines on a real model: tool calling through LiteLLM with `wire_api="completions"`,
  streaming, parallel tool calls, context limits (`max_prompt_tokens`), reasoning models.
- Whether a small model copes with Copilot's system prompt, and what replacing it changes.
- The network record again in the cluster, against the real LiteLLM (RTM-01 "no call bypasses it").

## Not tried

MCP servers configured in the SDK,
a hook that hangs, `permissionDecision: "ask"`, sub-agents, built-in file tools.
