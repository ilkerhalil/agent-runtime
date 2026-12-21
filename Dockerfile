FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin runner
WORKDIR /app
COPY pyproject.toml ./
COPY agent_runtime ./agent_runtime
RUN pip install --no-cache-dir . && chown -R runner:runner /app
USER 10001:10001
EXPOSE 8403
CMD ["uvicorn", "agent_runtime.app:app", "--host", "0.0.0.0", "--port", "8403"]
