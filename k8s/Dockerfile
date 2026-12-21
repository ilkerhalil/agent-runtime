FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin aplat-operator
WORKDIR /app
COPY pyproject.toml ./
COPY agent_runtime ./agent_runtime
RUN pip install --no-cache-dir '.[k8s]'
USER 10001:10001
CMD ["python", "-m", "agent_runtime.k8s_operator", "--interval", "1.0"]
