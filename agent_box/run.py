"""One run: package, signed manifest, AgentRunner, engine, result."""

import base64
import contextvars
import functools
import importlib.util
import json
import sys
import threading
import time
from collections.abc import Callable
from typing import Any
from urllib.parse import urlsplit

import httpx
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from docket.runtime import AgentFrozen, AgentRuntime, ResolutionError, _default_fetch
from docket.signers import Ed25519Signer
from docket_runner import (
    AgentRunner,
    HttpTransport,
    ManifestRejected,
    McpSession,
    OpenAICompatModel,
    RunContext,
    RunnerError,
    SkillLibrary,
    Telemetry,
    ToolNotAllowed,
    ToolRegistry,
    ToolSpec,
)
from platform_content_client import ContentClient

from . import package
from .approval import Decisions, Paused
from .checkpoint import PlatformSaver
from .content import Content
from .engine import AgentContext, answer, build_graph, input_text, system_prompt
from .env import BoxEnv
from .guard import BoxError, Guard, GuardedChatModel
from .platform import ATTEMPTS, Platform, PlatformError
from .tool_search import offered_tools
from .workspace import Workspace, repo_of

MODEL_TIMEOUT = 120.0
# Longer than the gateway waits (310 s), which knows how long each tool may take.
TOOL_TIMEOUT = 320.0


def verifier(jwks: str) -> Ed25519Signer:
    """REGISTRY_PUBLIC_KEY is a JWKS of Ed25519 keys; old and new together during a rotation."""
    keys = {
        key["kid"]: Ed25519PublicKey.from_public_bytes(base64.urlsafe_b64decode(key["x"] + "=="))
        for key in json.loads(jwks)["keys"]
    }
    return Ed25519Signer(verify_keys=keys)


def _retried[T](read: Callable[[], T], unanswered: Callable[[Exception], bool]) -> T:
    """One stalled connection must not fail the run. Only for reads; a refusal is final."""
    for attempt in range(1, ATTEMPTS):
        try:
            return read()
        except (package.PackageError, ResolutionError) as exc:
            if not unanswered(exc):
                raise
        time.sleep(attempt)
    return read()


def fetch_package(url: str, token: str) -> bytes:
    def unanswered(exc: Exception) -> bool:
        cause = exc.__cause__
        if isinstance(cause, httpx.HTTPStatusError):
            return cause.response.status_code >= 500
        return isinstance(cause, httpx.HTTPError)

    return _retried(lambda: package.fetch(url, token), unanswered)


def fetch_registry(url: str, api_key: str, timeout: float) -> dict[str, Any]:
    def unanswered(exc: Exception) -> bool:
        # The freeze list is read again and again and has its own limit for a stale copy.
        status = getattr(exc, "status", None)
        return "/resolve?" in url and (status is None or status >= 500)

    found: dict[str, Any] = _retried(lambda: _default_fetch(url, api_key, timeout), unanswered)
    return found


class Run:
    def __init__(
        self,
        env: BoxEnv,
        platform: Platform,
        content: Content,
        tracer: Any,
        stop: threading.Event,
    ) -> None:
        self.env = env
        self.platform = platform
        self.content = content
        self.tracer = tracer
        self.stop = stop
        self.cost_usd = 0.0
        self.deadline = time.monotonic() + env.max_seconds

    def _check_stop(self) -> None:
        if self.stop.is_set():
            raise BoxError("cancelled", "the box was told to stop")

    def execute(self) -> Any:
        env = self.env
        url = f"{env.gateway_url}/{env.package_ref}"
        if env.package_ref != package.package_ref(env.package_digest):
            raise package.PackageError("package_invalid", "PACKAGE_REF does not match the digest")
        files = package.read_archive(fetch_package(url, env.run_token), env.package_digest)
        spec = package.read_spec(files, env.tenant, env.agent, env.version)
        _check_engine(spec, env)
        root = env.work_dir / "package"
        package.unpack(files, root)
        run_input, resume = self.platform.input()
        self.decisions = Decisions(resume)
        claims = env.claims

        keys = verifier(env.registry_public_key)
        runtime = AgentRuntime(
            base_url=f"{env.gateway_url}/registry",
            api_key=env.run_token,
            tenant=env.tenant,
            cache_dir=env.work_dir / "cache",
            fetch=fetch_registry,
            verifier=keys,
            grant_verifier=keys,
        )
        telemetry = Telemetry(
            tracer=self.tracer,
            attributes={
                "platform.subject.hash": claims["sub"],
                "platform.chain": claims["chain"],
                # Taint is decided by the gateway; the box starts clean and cannot know more.
                "platform.tainted": False,
            },
        )
        runner = AgentRunner(
            runtime=runtime,
            tools=ToolRegistry(),
            # Only its name is used here: the engine makes the calls (guard.GuardedChatModel).
            model=OpenAICompatModel(env.llm_base_url, spec["model"]),
            telemetry=telemetry,
            prices=env.model_prices,
            skills=SkillLibrary(root / "skills"),
            grant_verifier=keys,
        )

        def handler(ctx: RunContext) -> Any:
            return self._handle(ctx, spec, run_input)

        self._check_stop()
        result = runner.run(
            env.agent,
            handler,
            env=env.env,
            run_id=env.run_id,
            version=env.version,
            attempt=env.attempt,
            subject_type=claims["subject_type"],
            subject=claims["sub"],
        )
        return result.output

    def _handle(self, ctx: RunContext, spec: dict[str, Any], run_input: dict[str, Any]) -> Any:
        env = self.env
        self._check_stop()
        if ctx.manifest.effective_package_digest != env.package_digest:
            raise package.PackageError(
                "package_digest_mismatch", "the signed manifest names another package"
            )
        ctx.budget.limit_usd = min(ctx.budget.limit_usd, env.budget_usd, spec["budget_usd_per_run"])
        max_steps = min(env.max_steps, spec["limits"]["max_steps"])
        max_seconds = min(env.max_seconds, spec["limits"]["max_seconds"])
        self.deadline = min(self.deadline, time.monotonic() + max_seconds)
        guard = Guard(ctx, max_steps, self.platform, self.content, self.decisions)
        done = threading.Event()
        outcome: list[Any] = []

        def work() -> None:
            try:
                self._connect_tools(ctx)
                model = GuardedChatModel(
                    guard,
                    model=spec["model"],
                    base_url=env.llm_base_url,
                    api_key=env.llm_key,
                    temperature=0,
                    timeout=min(max_seconds, MODEL_TIMEOUT),
                )
                # A code agent picks its tools by name, so it keeps them.
                over = env.tool_search_over if spec["type"] == "md" else None
                tools = offered_tools(guard, ctx.allowed_tools, over)
                workspace = self._workspace(ctx)
                skills = {name: ctx.skill(name) for name in spec["skills"]}
                root = env.work_dir / "package"
                schema = spec.get("output_schema")
                try:
                    if spec["engine"] == "copilot":
                        from . import copilot  # the SDK is only in the box-copilot image

                        output = copilot.answer(
                            env,
                            guard,
                            model,
                            tools,
                            system_prompt(root, skills),
                            input_text(run_input),
                            schema,
                            self.platform,
                        )
                    else:
                        context = AgentContext(model, tools, workspace.path if workspace else None)
                        graph = build_graph(spec, root, context, skills)
                        graph.checkpointer = PlatformSaver(self.platform)
                        output = answer(graph, run_input, schema, guard, env.run_id)
                    guard.check()
                except Paused:
                    # The box ends here: what it wrote lives on in its branch.
                    if workspace:
                        workspace.publish()
                    raise
                if workspace:
                    workspace.publish()
                outcome.append((output, None))
            except BaseException as exc:  # noqa: B036 - handed to the waiting thread
                outcome.append((None, guard.failure or exc))
            finally:
                done.set()

        # The graph runs aside so that SIGTERM and the time limit end the run even while a
        # call hangs; the copied context keeps its spans inside invoke_agent.
        threading.Thread(target=contextvars.copy_context().run, args=(work,), daemon=True).start()
        try:
            while not done.wait(0.05):
                self._check_stop()
                if time.monotonic() >= self.deadline:
                    raise BoxError("time_limit", "the run exceeded max_seconds")
                guard.check()
        except BaseException as exc:
            raise guard.fail(exc) from None
        finally:
            self.cost_usd = ctx.budget.spent_usd
        output, error = outcome[0]
        if error is not None:
            raise error
        return output

    def _call_tool(self, session: McpSession, name: str, args: dict[str, Any]) -> Any:
        result = session.call_tool(name, args)
        self.content.result(result)  # here, while the call's span is open
        return result

    def _workspace(self, ctx: RunContext) -> Workspace | None:
        repo = repo_of(ctx.scopes)
        if repo is None:
            return None
        env = self.env
        url = f"{env.gateway_url}/git/{repo}.git"
        headers = ctx.mcp_headers(env.run_token)
        workspace = Workspace(url, env.work_dir / "repo", env.run_id, env.agent, headers)
        workspace.clone()
        return workspace

    def _connect_tools(self, ctx: RunContext) -> None:
        """Register the manifest's tools from the gateway's MCP server."""
        if not ctx.allowed_tools:
            return
        url = f"{self.env.gateway_url}/mcp"
        session = McpSession(HttpTransport(url, headers=ctx.mcp_headers(self.env.run_token),
                                           timeout=TOOL_TIMEOUT))  # fmt: skip
        session.initialize()
        live = {tool.name: tool for tool in session.list_tools()}
        for name in ctx.allowed_tools:
            if name not in live:
                raise ToolNotAllowed(f"the gateway does not offer {name!r}")
            ctx.tools.register(
                ToolSpec(
                    name=name,
                    handler=functools.partial(self._call_tool, session, name),
                    description=live[name].description,
                    parameters=live[name].input_schema,
                )
            )


def _check_engine(spec: dict[str, Any], env: BoxEnv) -> None:
    if spec["engine"] == "langgraph":
        return
    # A code agent is a LangGraph graph; the other engine only runs what is written in md.
    if spec["type"] != "md" or importlib.util.find_spec("copilot") is None:
        raise BoxError("engine_unsupported", "this box cannot run the engine of the package")
    if not (spec["model"] and env.llm_key and urlsplit(env.llm_base_url).netloc):
        raise BoxError("provider_missing", "LLM_BASE_URL, LLM_KEY and a model are required")


def _status(exc: BaseException, stopped: bool) -> tuple[str, str]:
    """Run status and error code. Messages and traces are never reported: they may hold content."""
    cause = exc.__cause__
    if isinstance(exc, AgentFrozen) or getattr(exc, "code", None) == "agent_frozen":
        return "frozen", "agent_frozen"
    if isinstance(exc, ManifestRejected) and getattr(cause, "status", None) == 423:
        return "frozen", "agent_frozen"
    if getattr(exc, "status_code", None) == 423:  # the model gate
        if "model is frozen" in str(exc):
            return "failed", "model_frozen"
        return "frozen", "agent_frozen"
    if stopped:
        return "cancelled", "cancelled"
    if isinstance(exc, (RunnerError, package.PackageError, PlatformError)):
        return "failed", exc.code
    return "failed", "agent_error"


def run(env: BoxEnv, tracer: Any, stop: threading.Event, heartbeat: float = 20.0) -> bool:
    """Run once and report. True if platform-api got the result."""
    platform = Platform(env.gateway_url, env.run_id, env.run_token, heartbeat)
    content = Content(ContentClient(env.gateway_url, env.run_id, env.run_token))
    current = Run(env, platform, content, tracer, stop)
    output, error = None, None
    try:
        output = current.execute()
        status = "completed"
    except Paused as pause:
        content.flush()  # :suspend ends the run token
        cost = round(current.cost_usd, 8)
        answered = platform.suspend(pause.requests, cost)
        # 401 and 409: a cancel or freeze closed the run, or :suspend already took effect.
        if answered in (200, 401, 409):
            return True
        print(f"run {env.run_id}: not suspended, HTTP {answered}", file=sys.stderr)
        error = {"code": "suspend_failed", "message": "the run ended: suspend_failed"}
        return platform.result("failed", None, error, cost)
    except BaseException as exc:  # noqa: B036 - every ending is reported
        status, code = _status(exc, stop.is_set())
        error = {"code": code, "message": f"the run ended: {code}"}
        print(f"run {env.run_id}: {status} {code} ({type(exc).__name__})", file=sys.stderr)
    content.flush()
    return platform.result(status, output, error, round(current.cost_usd, 8))
