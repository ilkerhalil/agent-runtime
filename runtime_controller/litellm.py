"""The per-run LiteLLM key."""

import hashlib
import hmac

import httpx

from .provider import BoxSpec


class KeyServiceError(Exception):
    """LiteLLM did not do what was asked."""


def _alias(run_id: str, attempt: int) -> str:
    return f"{run_id}.{attempt}"


class LiteLLMKeys:
    def __init__(self, url: str, master_key: str) -> None:
        self._master = master_key
        self._http = httpx.Client(
            base_url=url.rstrip("/"),
            headers={"Authorization": f"Bearer {master_key}"},
            timeout=10,
        )

    def key_for(self, run_id: str, attempt: int) -> str:
        """Derived, not random: concurrent and repeated requests of one attempt agree on the
        key without the controller keeping anything."""
        alias = _alias(run_id, attempt).encode()
        return "sk-box-" + hmac.new(self._master.encode(), alias, hashlib.sha256).hexdigest()

    def _post(self, path: str, body: dict[str, object]) -> httpx.Response:
        try:
            return self._http.post(path, json=body)
        except httpx.HTTPError as exc:
            raise KeyServiceError(f"LiteLLM unreachable: {type(exc).__name__}") from exc

    def ensure(self, box: BoxSpec, team: str, model: str, budget_usd: float) -> str:
        key = self.key_for(box.run_id, box.attempt)
        response = self._post(
            "/key/generate",
            {
                "key": key,
                "key_alias": _alias(box.run_id, box.attempt),
                "team_id": team,
                "models": [model],
                "max_budget": budget_usd,
                "duration": f"{box.deadline_seconds}s",
                "allowed_routes": ["/chat/completions", "/v1/chat/completions"],
                # LiteLLM's freeze hook reads who the agent is from here.
                "metadata": {"tenant": box.tenant, "agent": box.agent, "run_id": box.run_id},
            },
        )
        if response.is_success or (
            response.status_code == 400 and "already exists" in response.text
        ):
            return key
        raise KeyServiceError(f"LiteLLM refused the key: HTTP {response.status_code}")

    def delete(self, run_id: str, attempt: int) -> None:
        response = self._post("/key/delete", {"key_aliases": [_alias(run_id, attempt)]})
        if not response.is_success and response.status_code != 404:
            raise KeyServiceError(f"LiteLLM did not delete the key: HTTP {response.status_code}")
