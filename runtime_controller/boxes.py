"""Open and close boxes, and clean up after the ones that ended."""

import contextlib
import json
import logging
from datetime import UTC, datetime
from typing import Any

from agent_box import package

from .config import Settings
from .litellm import LiteLLMKeys
from .provider import BoxSpec, BoxState, SandboxProvider

log = logging.getLogger(__name__)


class UnknownModel(Exception):
    """No price is configured, so the box could not enforce a budget."""


class Boxes:
    def __init__(self, settings: Settings, provider: SandboxProvider, keys: LiteLLMKeys) -> None:
        self.settings = settings
        self.provider = provider
        self.keys = keys

    def _package_spec(self, request: dict[str, Any]) -> dict[str, Any]:
        digest = request["package_digest"]
        if request["package_ref"] != package.package_ref(digest):
            raise package.PackageError("package_invalid", "package_ref does not match the digest")
        token = self.settings.package_store_token
        url = f"{self.settings.package_store_url.rstrip('/')}/{request['package_ref']}"
        data = package.fetch(url, token.get_secret_value() if token else None)
        files = package.read_archive(data, digest)
        return package.read_spec(files, request["tenant"], request["agent"], request["version"])

    def open(self, request: dict[str, Any]) -> tuple[BoxState, bool]:
        """The box of the run and whether this call made it. Idempotent on run_id: a repeated
        or concurrent request finishes a half-made box instead of making another."""
        run_id = request["run_id"]
        state = self.provider.get(run_id)
        if state is not None and (state.started or state.deleting or state.ended):
            return state, False

        spec = self._package_spec(request)
        model = spec["model"]
        price = self.settings.model_prices.get(model)
        if price is None:
            raise UnknownModel(model)
        limits = request["limits"]
        max_seconds = min(limits["max_seconds"], spec["limits"]["max_seconds"])
        max_steps = min(limits["max_steps"], spec["limits"]["max_steps"])
        budget = min(limits["budget_usd"], spec["budget_usd_per_run"])
        deadline = max_seconds + self.settings.deadline_grace_seconds
        s = self.settings
        box = BoxSpec(
            run_id=run_id,
            tenant=request["tenant"],
            agent=request["agent"],
            deadline_seconds=deadline,
            env={
                "RUN_ID": run_id,
                "TRACEPARENT": request["traceparent"],
                "PACKAGE_REF": request["package_ref"],
                "PACKAGE_DIGEST": request["package_digest"],
                "TENANT": request["tenant"],
                "AGENT": request["agent"],
                "AGENT_VERSION": request["version"],
                "RUN_ENV": request["env"],
                "MAX_SECONDS": str(max_seconds),
                "MAX_STEPS": str(max_steps),
                "BUDGET_USD": str(budget),
                "GATEWAY_URL": s.gateway_url,
                "LLM_BASE_URL": s.llm_base_url,
                "REGISTRY_PUBLIC_KEY": s.registry_public_key,
                "OTEL_EXPORTER_OTLP_ENDPOINT": s.otel_exporter_otlp_endpoint,
                "MODEL_PRICES": json.dumps({model: price}),
            },
        )
        created = state is None and self.provider.create(box)
        try:
            key = self.keys.ensure(box, spec["owner"], model, budget)
            self.provider.start(run_id, {"RUN_TOKEN": request["run_token"], "LLM_KEY": key})
        except Exception:
            if created:
                self._abandon(run_id)
            raise
        current = self.provider.get(run_id)
        assert current is not None
        return current, created

    def get(self, run_id: str) -> BoxState | None:
        state = self.provider.get(run_id)
        return None if state is None or state.deleting else state

    def close(self, run_id: str) -> bool:
        """Stop the box and delete its key. False if there is no box."""
        state = self.provider.get(run_id)
        if state is None:
            return False
        self.provider.delete(run_id)
        try:
            self._drop_key(run_id)
        except Exception:
            log.warning("key of %s not deleted yet", run_id, exc_info=True)
        return True

    def _abandon(self, run_id: str) -> None:
        """Remove the box this request made and could not start, so that a retry makes a new
        one. A key that cannot be deleted now expires by itself."""
        state = self.provider.get(run_id)
        if state is None or state.started:
            return
        with contextlib.suppress(Exception):
            self.keys.delete(run_id)
        self.provider.delete(run_id)
        self.provider.release(run_id)

    def _drop_key(self, run_id: str) -> None:
        self.keys.delete(run_id)
        self.provider.release(run_id)

    def reconcile(self) -> None:
        """Delete the keys of boxes that ended or are going away, and remove left-over Jobs."""
        for state in self.provider.list():
            try:
                if state.holds_key and (state.ended or state.deleting):
                    self._drop_key(state.run_id)
                elif not state.started and not state.deleting and self._stale(state):
                    self.close(state.run_id)
            except Exception:
                log.warning("cleanup of %s failed, will retry", state.run_id, exc_info=True)

    def _stale(self, state: BoxState) -> bool:
        if state.created_at is None:
            return False
        return (datetime.now(UTC) - state.created_at).total_seconds() > (
            self.settings.unstarted_seconds
        )
