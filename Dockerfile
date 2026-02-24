FROM python:3.12-slim AS base

# The image has no git metadata; the build passes the commit for bundle lineage.
ARG SOURCE_REVISION=""

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    CREDIT_RISK_MODEL=/app/artifacts/model.joblib \
    CREDIT_RISK_SOURCE_REVISION=$SOURCE_REVISION

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
RUN pip install ".[serve]"

# Named volumes copy ownership from the image on first mount, so the
# unprivileged user can write models and synthetic data into them.
RUN useradd --create-home appuser \
    && mkdir -p /app/artifacts /app/data \
    && chown appuser /app/artifacts /app/data
USER appuser


FROM base AS app

USER root
RUN pip install ".[app]"
COPY app ./app
USER appuser

EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]


FROM base AS api

EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

# Mount a trained bundle at /app/artifacts, e.g. -v $(pwd)/artifacts:/app/artifacts
CMD ["uvicorn", "credit_risk.serving.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
