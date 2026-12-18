"""ASGI application: serves the Gradio UI plus ops endpoints.

Endpoints
---------
/          Gradio interface
/healthz   liveness probe
/readyz    readiness probe (checks that ffmpeg is available)
/metrics   Prometheus metrics
"""

from __future__ import annotations

import os
import shutil
import time

import gradio as gr
from fastapi import FastAPI, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from scripts.interface import THEME, build_interface

APP_VERSION = os.getenv("APP_VERSION", "dev")

REQUESTS = Counter(
    "shorts_http_requests_total", "HTTP requests", ["method", "path", "status"]
)
LATENCY = Histogram(
    "shorts_http_request_duration_seconds", "HTTP request latency", ["method", "path"]
)

OPS_PATHS = {"/healthz", "/readyz", "/metrics"}


def create_app() -> FastAPI:
    api = FastAPI(title="Smart Short Generator", version=APP_VERSION)

    @api.middleware("http")
    async def prometheus_middleware(request: Request, call_next):
        # Keep label cardinality low: group every UI/asset route under "/ui".
        path = request.url.path if request.url.path in OPS_PATHS else "/ui"
        start = time.perf_counter()
        response = await call_next(request)
        LATENCY.labels(request.method, path).observe(time.perf_counter() - start)
        REQUESTS.labels(request.method, path, str(response.status_code)).inc()
        return response

    @api.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok", "version": APP_VERSION}

    @api.get("/readyz")
    def readyz(response: Response) -> dict:
        ffmpeg = shutil.which("ffmpeg") is not None
        if not ffmpeg:
            response.status_code = 503
        return {"status": "ready" if ffmpeg else "not-ready", "ffmpeg": ffmpeg}

    @api.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return gr.mount_gradio_app(api, build_interface(), path="/", theme=THEME)


app = create_app()
