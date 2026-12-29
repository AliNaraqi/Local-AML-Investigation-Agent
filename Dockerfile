# Local AML Investigation Agent.
#
# Dependencies are installed in a separate layer from the source so that editing
# code does not re-resolve the environment — which on this dependency set means
# re-downloading torch-adjacent wheels.
#
# No model weights are baked in: Ollama runs as its own service and its models
# live in a named volume, so the image stays small and the weights survive a
# rebuild.
FROM python:3.11-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MLFLOW_DISABLE_AGENT_HINT=1

WORKDIR /app

# libgomp is required by both LightGBM and XGBoost at runtime.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src/aml/__init__.py src/aml/__init__.py
RUN pip install --no-cache-dir -e ".[detection,agent]"

COPY src/ src/
COPY dashboard/ dashboard/
RUN pip install --no-cache-dir -e ".[detection,agent]"

# Bound to localhost by default; docker-compose publishes it explicitly.
EXPOSE 8501
CMD ["streamlit", "run", "dashboard/app.py", \
     "--server.address", "0.0.0.0", \
     "--server.port", "8501", \
     "--server.headless", "true", \
     "--browser.gatherUsageStats", "false"]
