"""Settings, read from CONTROLLER_* environment variables."""

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CONTROLLER_")

    service_token: SecretStr

    litellm_url: str
    litellm_master_key: SecretStr
    package_store_url: str
    package_store_token: SecretStr | None = None

    namespace: str = "agent-runs"
    box_image: str
    # The box-copilot image, for packages with `engine: copilot`; without it they fail.
    copilot_box_image: str | None = None
    # Passed to every box.
    gateway_url: str
    llm_base_url: str
    registry_public_key: str  # JWKS of docket's Ed25519 keys
    otel_exporter_otlp_endpoint: str
    model_prices: dict[str, tuple[float, float]]  # USD per million input and output tokens
    # The only Python package index of a box; without it pip and uv install nothing.
    package_index_url: str | None = None
    # A box with more granted tools than this searches them (GTW-12). Unset: never.
    tool_search_over: int | None = None

    cpu_request: str = "100m"
    cpu_limit: str = "1"
    memory_request: str = "256Mi"
    memory_limit: str = "768Mi"
    # Time the Job gets on top of max_seconds, so the box can report its own time limit.
    deadline_grace_seconds: int = 60
    ttl_seconds_after_finished: int = 600
    reconcile_seconds: float = 5.0
    # A Job that was never started by now is left over from a failed request.
    unstarted_seconds: float = 60.0
