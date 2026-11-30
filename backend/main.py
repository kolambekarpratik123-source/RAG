"""FastAPI app.

    uvicorn backend.main:app --host 127.0.0.1 --port 8000

There is no login, so keep it on 127.0.0.1.
"""
from __future__ import annotations

import logging
import threading

import PII_2 as engine
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.routes import router
from core.pii_adapter import PrivacyGateError
from core.security import UnsafeFileError
from rag_engine.generator import PrivacyViolation
from rag_engine.service import Conflict, NotFound, RagService

log = logging.getLogger("pii_rag")


def create_app(service: RagService | None = None) -> FastAPI:
    app = FastAPI(title="Private Document Research Assistant", version="1.0")
    app.add_middleware(CORSMiddleware, allow_methods=["*"], allow_headers=["*"],
                       allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"])
    lock = threading.Lock()
    holder = {"service": service}

    def get_service() -> RagService:
        with lock:  # built on first use: loading the models takes a while
            if holder["service"] is None:
                holder["service"] = RagService()
            return holder["service"]

    app.state.get_service = get_service
    app.include_router(router)

    @app.get("/health")
    def health():
        return {"status": "ok", "ocr_available": bool(engine.TESSERACT_CMD),
                "models_loaded": holder["service"] is not None}

    for error, code in ((NotFound, 404), (Conflict, 409), (UnsafeFileError, 400),
                        (PrivacyGateError, 422), (PrivacyViolation, 403)):
        def handler(_: Request, exc: Exception, code=code):
            return JSONResponse({"error": str(exc)}, status_code=code)

        app.add_exception_handler(error, handler)

    @app.exception_handler(Exception)
    def unexpected(_: Request, exc: Exception):
        log.error("Unhandled %s", type(exc).__name__)  # never log the message: it may hold document text
        return JSONResponse({"error": "Something went wrong on the server."}, status_code=500)

    return app


app = create_app()
