"""Open and close boxes, and clean up after the ones that ended."""

import contextlib
import json
import logging
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit

from agent_box import package

from .config import Settings
from .litellm import LiteLLMKeys
from .provider import BoxSpec, BoxState, SandboxProvider

log = logging.getLogger(__name__)


class StaleAttempt(Exception):
    """The run already has a box of a later attempt."""


class EarlierBoxAlive(Exception):
    """The box of an earlier attempt is still closing; ask again."""


class UnknownModel(Exception):
    """No price is configured, so the box could not enforce a budget."""


def package_index(url: str | None) -> dict[str, str]:
    """What makes pip and uv use this index and no other. The network policy is what stops a
    box from reaching another one."""
    if url is None:
        return {"PIP_NO_INDEX": "1", "UV_OFFLINE": "1"}
    env = {"PIP_INDEX_URL": url, "UV_DEFAULT_INDEX": url}
    parts = urlsplit(url)
    if parts.scheme == "http":
        env |= {"PIP_TRUSTED_HOST": parts.netloc, "UV_INSECURE_HOST": parts.netloc}
    return env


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
        """The box of this attempt and whether this call made it. Idempotent on run_id and
        attempt: a repeated or concurrent request finishes a half-made box instead of making
        another. A run never has two boxes alive."""
        run_id, attempt = request["run_id"], request.get("attempt", 1)
        boxes = {box.attempt: box for box in self.provider.of_run(run_id)}
        state = boxes.get(attempt)
        if state is not None and (state.started or state.deleting or state.ended):
            return state, False
        if any(other > attempt for other in boxes):
            raise StaleAttempt(run_id)
        if alive := [old for other, old in boxes.items() if other < attempt and not old.ended]:
            for old in alive:
                self._close(old)
            raise EarlierBoxAlive(run_id)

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
            attempt=attempt,
            tenant=request["tenant"],
            agent=request["agent"],
            deadline_seconds=deadline,
            image=s.copilot_box_image if spec["engine"] == "copilot" else None,
            env={
                "RUN_ID": run_id,
                "TRACEPARENT": request["traceparent"],
                "PACKAGE_REF": request["package_ref"],
                "PACKAGE_DIGEST": request["package_digest"],
                "TENANT": request["tenant"],
                "AGENT": request["agent"],
                "AGENT_VERSION": request["version"],
                "RUN_ENV": request["env"],
                "ATTEMPT": str(attempt),
                "MAX_SECONDS": str(max_seconds),
                "MAX_STEPS": str(max_steps),
                "BUDGET_USD": str(budget),
                "GATEWAY_URL": s.gateway_url,
                "LLM_BASE_URL": s.llm_base_url,
                "REGISTRY_PUBLIC_KEY": s.registry_public_key,
                "OTEL_EXPORTER_OTLP_ENDPOINT": s.otel_exporter_otlp_endpoint,
                "MODEL_PRICES": json.dumps({model: price}),
                **package_index(s.package_index_url),
                **(
                    {}
                    if s.tool_search_over is None
                    else {"TOOL_SEARCH_OVER": str(s.tool_search_over)}
                ),
            },
        )
        created = state is None and self.provider.create(box)
        try:
            key = self.keys.ensure(box, spec["owner"], model, budget)
            secrets = {"RUN_TOKEN": request["run_token"], "LLM_KEY": key}
            self.provider.start(run_id, attempt, secrets)
        except Exception:
            if created:
                self._abandon(run_id, attempt)
            raise
        current = self.provider.get(run_id, attempt)
        assert current is not None
        return current, created

    def get(self, run_id: str) -> BoxState | None:
        """The box of the latest attempt."""
        boxes = [box for box in self.provider.of_run(run_id) if not box.deleting]
        return boxes[-1] if boxes else None

    def close(self, run_id: str) -> bool:
        """Stop the boxes of all attempts and delete their keys. False if there is none."""
        boxes = self.provider.of_run(run_id)
        for box in boxes:
            self._close(box)
        return bool(boxes)

    def _close(self, box: BoxState) -> None:
        self.provider.delete(box.run_id, box.attempt)
        if not box.holds_key:
            return
        try:
            self._drop_key(box.run_id, box.attempt)
        except Exception:
            log.warning("key of %s not deleted yet", box.run_id, exc_info=True)

    def _abandon(self, run_id: str, attempt: int) -> None:
        """Remove the box this request made and could not start, so that a retry makes a new
        one. A key that cannot be deleted now expires by itself."""
        state = self.provider.get(run_id, attempt)
        if state is None or state.started:
            return
        with contextlib.suppress(Exception):
            self.keys.delete(run_id, attempt)
        self.provider.delete(run_id, attempt)
        self.provider.release(run_id, attempt)

    def _drop_key(self, run_id: str, attempt: int) -> None:
        self.keys.delete(run_id, attempt)
        self.provider.release(run_id, attempt)

    def reconcile(self) -> None:
        """Delete the keys of boxes that ended or are going away, and remove left-over Jobs."""
        for state in self.provider.list():
            try:
                if state.holds_key and (state.ended or state.deleting):
                    self._drop_key(state.run_id, state.attempt)
                elif not state.started and not state.deleting and self._stale(state):
                    self._close(state)
            except Exception:
                log.warning("cleanup of %s failed, will retry", state.run_id, exc_info=True)

    def _stale(self, state: BoxState) -> bool:
        if state.created_at is None:
            return False
        return (datetime.now(UTC) - state.created_at).total_seconds() > (
            self.settings.unstarted_seconds
        )
