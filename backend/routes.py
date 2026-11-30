"""HTTP routes. Plain def endpoints run in FastAPI's thread pool, so model work never blocks the loop."""
from __future__ import annotations

import base64
from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile

from backend import schemas as s
from core.security import UnsafeFileError
from rag_engine.service import RagService

router = APIRouter(prefix="/api")


def service(request: Request) -> RagService:
    return request.app.state.get_service()


Service = Annotated[RagService, Depends(service)]


def _read(upload: UploadFile, svc: RagService) -> bytes:
    limit = svc.settings.max_upload_mb * 1024 * 1024
    data = upload.file.read(limit + 1)
    if len(data) > limit:
        raise UnsafeFileError(f"The file is larger than {svc.settings.max_upload_mb} MB.")
    return data


@router.post("/redact", response_model=s.RedactOut)
def redact(svc: Service, file: Annotated[UploadFile, File()]):
    data, name, report = svc.redact(file.filename or "", _read(file, svc))
    return {"filename": name, "content_base64": base64.b64encode(data).decode(), "report": report.__dict__}


@router.get("/collections", response_model=list[s.Collection])
def list_collections(svc: Service):
    return svc.list_collections()


@router.post("/collections", response_model=s.Collection, status_code=201)
def create_collection(svc: Service, body: s.CollectionIn):
    return svc.create_collection(body.name)


@router.delete("/collections/{cid}", response_model=s.Ok)
def delete_collection(svc: Service, cid: str):
    svc.delete_collection(cid)
    return s.Ok()


@router.get("/collections/{cid}/documents", response_model=list[s.Document])
def list_documents(svc: Service, cid: str):
    return svc.list_documents(cid)


@router.post("/documents", response_model=s.Document, status_code=201)
def ingest(svc: Service, file: Annotated[UploadFile, File()], collection_id: Annotated[str, Form()],
           sanitize: Annotated[bool, Form()] = True):
    return svc.ingest(collection_id, file.filename or "", _read(file, svc), sanitize)


@router.get("/documents/{doc_id}/chunks", response_model=list[dict[str, Any]])
def chunks(svc: Service, doc_id: str):
    return svc.document_chunks(doc_id)


@router.post("/documents/{doc_id}/reindex", response_model=s.Document)
def reindex(svc: Service, doc_id: str):
    return svc.reindex_document(doc_id)


@router.delete("/documents/{doc_id}", response_model=s.Ok)
def delete_document(svc: Service, doc_id: str):
    svc.delete_document(doc_id)
    return s.Ok()


@router.get("/audit", response_model=list[dict[str, Any]])
def audit(svc: Service):
    return svc.audit_logs()


@router.post("/chat", response_model=s.ChatOut)
def chat(svc: Service, body: s.ChatIn):
    return svc.chat(body.collection_id, body.question, body.session_id, body.mode, body.top_k)


@router.get("/chat/{session_id}/messages", response_model=list[dict[str, Any]])
def messages(svc: Service, session_id: str):
    return svc.messages(session_id)


@router.post("/feedback", response_model=s.Ok)
def feedback(svc: Service, body: s.FeedbackIn):
    svc.feedback(body.message_id, body.rating)
    return s.Ok()


@router.post("/benchmark", response_model=dict[str, Any])
def benchmark(svc: Service, body: s.BenchmarkIn):
    return svc.benchmark(body.k, body.judge)


@router.get("/analytics", response_model=dict[str, Any])
def analytics(svc: Service):
    return svc.analytics()
