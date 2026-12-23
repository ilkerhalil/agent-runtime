# Images from one file, built from this folder (box-copilot also runs `engine: copilot`):
#   docker build --target box|box-copilot|controller \
#     --build-context contracts=../platform-ops/contracts \
#     --build-context content=../platform-ops/content-store/client \
#     --build-context sdk=../agent-registry-sdk --build-context runner=../agent-runner .
ARG PYTHON=python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14
FROM ghcr.io/astral-sh/uv@sha256:10787c682e4184e4f290de1171fd4703dc63de99221f10fe1c99002ce7fa9acc AS uv

FROM ${PYTHON} AS build
COPY --from=uv /uv /bin/uv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_PYTHON_DOWNLOADS=never UV_COMPILE_BYTECODE=1
COPY --from=contracts . /src/platform-ops/contracts
COPY --from=content . /src/platform-ops/content-store/client
COPY --from=sdk . /src/agent-registry-sdk
COPY --from=runner . /src/agent-runner
WORKDIR /src/agent-runtime
COPY pyproject.toml uv.lock README.md ./

FROM build AS build-box
RUN uv sync --frozen --no-dev --extra box --no-install-project
COPY agent_box ./agent_box
COPY runtime_controller ./runtime_controller
RUN uv sync --frozen --no-dev --extra box --no-editable

FROM build AS build-box-copilot
RUN uv sync --frozen --no-dev --extra box --extra copilot --no-install-project
# The native runtime, from GitHub releases; COPILOT_CLI_DOWNLOAD_BASE_URL names a mirror. The SDK
# stages it in a 0700 directory, which the non-root user cannot read.
ARG COPILOT_CLI_DOWNLOAD_BASE_URL
RUN XDG_CACHE_HOME=/opt/cache /opt/venv/bin/python -m copilot download-runtime \
    && chmod -R a+rX /opt/cache
COPY agent_box ./agent_box
COPY runtime_controller ./runtime_controller
RUN uv sync --frozen --no-dev --extra box --extra copilot --no-editable

FROM build AS build-controller
RUN uv sync --frozen --no-dev --extra controller --no-install-project
COPY agent_box ./agent_box
COPY runtime_controller ./runtime_controller
RUN uv sync --frozen --no-dev --extra controller --no-editable

FROM ${PYTHON} AS runtime
ENV PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
RUN useradd --uid 10001 --no-create-home app && mkdir /work && chown app /work
USER 10001

FROM runtime AS controller
COPY --from=build-controller /opt/venv /opt/venv
EXPOSE 8403
CMD ["python", "-m", "runtime_controller"]

FROM runtime AS box-base
USER root
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
USER 10001
WORKDIR /work
CMD ["python", "-m", "agent_box"]

FROM box-base AS box-copilot
COPY --from=build-box-copilot /opt/venv /opt/venv
COPY --from=build-box-copilot /opt/cache /opt/cache
ENV XDG_CACHE_HOME=/opt/cache COPILOT_SKIP_CLI_DOWNLOAD=1

FROM box-base AS box
COPY --from=build-box /opt/venv /opt/venv
