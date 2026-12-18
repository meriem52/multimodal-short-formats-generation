# syntax=docker/dockerfile:1.7
# ---------- build stage: resolve deps with uv into a venv ----------
FROM python:3.12-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
WORKDIR /build
COPY requirements/app.txt requirements.txt
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv /opt/venv && \
    VIRTUAL_ENV=/opt/venv uv pip install -r requirements.txt

# ---------- runtime stage ----------
FROM python:3.12-slim AS runtime
ARG APP_VERSION=dev
LABEL org.opencontainers.image.title="smart-short-generator" \
      org.opencontainers.image.description="Multimodal Shorts/Reels generator (Gradio + FastAPI)" \
      org.opencontainers.image.source="https://github.com/meriem52/multimodal-short-formats-generation" \
      org.opencontainers.image.version="${APP_VERSION}"

RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg tini && \
    rm -rf /var/lib/apt/lists/* && \
    useradd --create-home --uid 10001 app

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    GRADIO_ANALYTICS_ENABLED=False \
    GRADIO_TEMP_DIR=/tmp/gradio \
    SHORTS_OUTPUT_DIR=/data/shorts \
    APP_VERSION=${APP_VERSION}

COPY --from=builder /opt/venv /opt/venv
WORKDIR /srv
COPY --chown=app:app app/ app/
COPY --chown=app:app scripts/__init__.py scripts/interface.py scripts/
RUN mkdir -p /data/shorts /tmp/gradio && chown -R app:app /data /tmp/gradio

USER 10001
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:7860/healthz').status==200 else 1)"

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860", "--proxy-headers", "--forwarded-allow-ips", "*"]
