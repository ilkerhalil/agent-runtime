# The trial box for both engines. The build downloads the Copilot runtime from GitHub releases
# (anonymous); at run time the container has no route out.
ARG PYTHON=python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14
FROM ghcr.io/astral-sh/uv@sha256:10787c682e4184e4f290de1171fd4703dc63de99221f10fe1c99002ce7fa9acc AS uv

FROM ${PYTHON} AS build
COPY --from=uv /uv /bin/uv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_PYTHON_DOWNLOADS=never
WORKDIR /src
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev
ENV XDG_CACHE_HOME=/opt/cache
# The SDK stages the runtime in a 0700 directory, unreadable for the non-root user.
RUN /opt/venv/bin/python -m copilot download-runtime --in-process && chmod -R a+rX /opt/cache

FROM ${PYTHON}
ENV PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 XDG_CACHE_HOME=/opt/cache \
    COPILOT_SKIP_CLI_DOWNLOAD=1 HOME=/tmp/home
RUN apt-get update && apt-get install -y --no-install-recommends strace \
    && rm -rf /var/lib/apt/lists/* && useradd --uid 10001 --no-create-home app
COPY --from=build /opt/venv /opt/venv
COPY --from=build /opt/cache /opt/cache
COPY *.py /app/
WORKDIR /app
USER 10001
