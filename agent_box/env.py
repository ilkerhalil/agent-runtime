"""The box environment of CONTRACTS.md, plus MODEL_PRICES."""

import base64
import json
import os
from collections.abc import MutableMapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SECRETS = ("RUN_TOKEN", "LLM_KEY")


@dataclass(frozen=True)
class BoxEnv:
    run_id: str
    run_token: str = field(repr=False)
    llm_key: str = field(repr=False)
    package_ref: str
    package_digest: str
    tenant: str
    agent: str
    version: str
    env: str
    max_seconds: int
    max_steps: int
    budget_usd: float
    gateway_url: str
    llm_base_url: str
    registry_public_key: str
    model_prices: dict[str, tuple[float, float]]
    work_dir: Path
    # The model searches its tools instead of seeing them when it has more than this many.
    tool_search_over: int | None = None
    attempt: int = 1

    @property
    def claims(self) -> dict[str, Any]:
        """Claims of the run token, unverified: the gateway and platform-api verify it."""
        payload = self.run_token.split(".")[1]
        claims: dict[str, Any] = json.loads(base64.urlsafe_b64decode(payload + "=="))
        return claims


def load(environ: MutableMapping[str, str] | None = None) -> BoxEnv:
    """Read the environment and take the secrets out of it, so that agent code and the
    clients it might build do not pick them up."""
    environ = os.environ if environ is None else environ
    secrets = {name: environ.pop(name) for name in SECRETS}
    llm = environ["LLM_BASE_URL"].rstrip("/")
    prices = json.loads(environ["MODEL_PRICES"])
    return BoxEnv(
        run_id=environ["RUN_ID"],
        run_token=secrets["RUN_TOKEN"],
        llm_key=secrets["LLM_KEY"],
        package_ref=environ["PACKAGE_REF"],
        package_digest=environ["PACKAGE_DIGEST"],
        tenant=environ["TENANT"],
        agent=environ["AGENT"],
        version=environ["AGENT_VERSION"],
        env=environ["RUN_ENV"],
        attempt=int(environ.get("ATTEMPT", "1")),
        max_seconds=int(environ["MAX_SECONDS"]),
        max_steps=int(environ["MAX_STEPS"]),
        budget_usd=float(environ["BUDGET_USD"]),
        gateway_url=environ["GATEWAY_URL"].rstrip("/"),
        llm_base_url=llm if llm.endswith("/v1") else llm + "/v1",
        registry_public_key=environ["REGISTRY_PUBLIC_KEY"],
        model_prices={name: (float(i), float(o)) for name, (i, o) in prices.items()},
        work_dir=Path(environ.get("WORK_DIR", "/work")),
        tool_search_over=(
            int(environ["TOOL_SEARCH_OVER"]) if "TOOL_SEARCH_OVER" in environ else None
        ),
    )
