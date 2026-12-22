"""One run: package, signed manifest, AgentRunner, engine, result."""

import base64
import contextvars
import functools
import json
import sys
import threading
import time
from typing import Any

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from docket.runtime import AgentFrozen, AgentRuntime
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

from . import package
from .engine import AgentContext, answer, build_graph
from .env import BoxEnv
from .guard import BoxError, Guard, GuardedChatModel
from .platform import Platform, PlatformError

MODEL_TIMEOUT = 120.0


def verifier(jwks: str) -> Ed25519Signer:
    """REGISTRY_PUBLIC_KEY is a JWKS of Ed25519 keys; old and new together during a rotation."""
    keys = {
        key["kid"]: Ed25519PublicKey.from_public_bytes(base64.urlsafe_b64decode(key["x"] + "=="))
        for key in json.loads(jwks)["keys"]
    }
    return Ed25519Signer(verify_keys=keys)


class Run:
    def __init__(self, env: BoxEnv, platform: Platform, tracer: Any, stop: threading.Event) -> None:
        self.env = env
        self.platform = platform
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
        files = package.read_archive(package.fetch(url, env.run_token), env.package_digest)
        spec = package.read_spec(files, env.tenant, env.agent, env.version)
        if spec["engine"] != "langgraph":
            raise BoxError("engine_unsupported", "only the langgraph engine is available")
        root = env.work_dir / "package"
        package.unpack(files, root)
        run_input = self.platform.input()
        claims = env.claims

        keys = verifier(env.registry_public_key)
        runtime = AgentRuntime(
            base_url=f"{env.gateway_url}/registry",
            api_key=env.run_token,
            tenant=env.tenant,
            cache_dir=env.work_dir / "cache",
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
        guard = Guard(ctx, max_steps, self.platform)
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
                context = AgentContext(model, [guard.tool(name) for name in ctx.allowed_tools])
                skills = {name: ctx.skill(name) for name in spec["skills"]}
                graph = build_graph(spec, env.work_dir / "package", context, skills)
                output = answer(graph, run_input, spec.get("output_schema"), max_steps)
                guard.check()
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

    def _connect_tools(self, ctx: RunContext) -> None:
        """Register the manifest's tools from the gateway's MCP server."""
        if not ctx.allowed_tools:
            return
        url = f"{self.env.gateway_url}/mcp"
        session = McpSession(HttpTransport(url, headers=ctx.mcp_headers(self.env.run_token)))
        session.initialize()
        live = {tool.name: tool for tool in session.list_tools()}
        for name in ctx.allowed_tools:
            if name not in live:
                raise ToolNotAllowed(f"the gateway does not offer {name!r}")
            ctx.tools.register(
                ToolSpec(
                    name=name,
                    handler=functools.partial(session.call_tool, name),
                    description=live[name].description,
                    parameters=live[name].input_schema,
                )
            )


def _status(exc: BaseException, stopped: bool) -> tuple[str, str]:
    """Run status and error code. Messages and traces are never reported: they may hold content."""
    cause = exc.__cause__
    if isinstance(exc, AgentFrozen) or getattr(exc, "code", None) == "agent_frozen":
        return "frozen", "agent_frozen"
    if isinstance(exc, ManifestRejected) and getattr(cause, "status", None) == 423:
        return "frozen", "agent_frozen"
    if stopped:
        return "cancelled", "cancelled"
    if isinstance(exc, (RunnerError, package.PackageError, PlatformError)):
        return "failed", exc.code
    return "failed", "agent_error"


def run(env: BoxEnv, tracer: Any, stop: threading.Event, heartbeat: float = 20.0) -> bool:
    """Run once and report. True if platform-api got the result."""
    platform = Platform(env.gateway_url, env.run_id, env.run_token, heartbeat)
    current = Run(env, platform, tracer, stop)
    output, error = None, None
    try:
        output = current.execute()
        status = "completed"
    except BaseException as exc:  # noqa: B036 - every ending is reported
        status, code = _status(exc, stop.is_set())
        error = {"code": code, "message": f"the run ended: {code}"}
        print(f"run {env.run_id}: {status} {code} ({type(exc).__name__})", file=sys.stderr)
    return platform.result(status, output, error, round(current.cost_usd, 8))
