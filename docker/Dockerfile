FROM python:3.13-slim
WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    PATH="/app/.venv/bin:$PATH"

RUN pip install --no-cache-dir uv

# Dependency installation
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project --no-cache

# Application code and README
COPY README.md ./
COPY shawarma_mlops/ shawarma_mlops/
RUN uv sync --locked --no-dev --no-cache

# Model and artifacts
COPY models/ ./models/
COPY artifacts/ ./artifacts/
RUN chmod -R a+rX /app/models /app/artifacts

RUN useradd --create-home shawarma_group
USER shawarma_group

EXPOSE 5001
CMD ["uvicorn", "shawarma_mlops.serve.serve:app", "--host", "0.0.0.0", "--port", "5001"]