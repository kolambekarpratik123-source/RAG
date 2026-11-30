"""The one service both FastAPI and standalone Streamlit call."""
from __future__ import annotations

import shutil
import sqlite3
import time
from pathlib import Path

from core.config import Settings, get_settings
from core.database import Database, new_id
from core.llm_providers import BaseLLMProvider, make_provider
from core.pii_adapter import Disambiguator, PIIAdapter, RedactionReport, run_async
from core.security import clean_name, private_tempdir, validate_file
from rag_engine import generator
from rag_engine.ingestion import build_chunks, extract_pages
from rag_engine.retriever import HybridRetriever, make_models


class NotFound(LookupError):
    pass


class Conflict(ValueError):
    pass


class RagService:
    def __init__(self, settings: Settings | None = None, provider: BaseLLMProvider | None = None, models=None):
        self.settings = settings or get_settings()
        root = Path(self.settings.data_dir)
        self.store = root / "documents"
        self.store.mkdir(parents=True, exist_ok=True)
        self.db = Database(root / "rag.sqlite3")
        self.provider = provider or make_provider(self.settings)
        embedder, reranker = models or make_models(self.settings)
        self.retriever = HybridRetriever(root / "chroma", embedder, reranker)
        dis = None
        if self.settings.disambiguation_enabled:
            dis = Disambiguator(provider or make_provider(self.settings, fast=True), self.settings)
        self.pii = PIIAdapter(self.settings, dis)

    # -- helpers
    def _collection(self, cid: str) -> dict:
        found = self.db.collection(cid)
        if not found:
            raise NotFound("Collection not found.")
        return found

    def _document(self, doc_id: str) -> dict:
        found = self.db.document(doc_id)
        if not found:
            raise NotFound("Document not found.")
        return found

    # -- redaction
    def redact(self, name: str, data: bytes) -> tuple[bytes, str, RedactionReport]:
        """Sanitize only. Nothing is kept on disk afterwards."""
        ext = validate_file(name, data, self.settings.max_upload_mb)
        with private_tempdir() as tmp:
            src, dst = tmp / f"original{ext}", tmp / f"redacted{ext}"
            src.write_bytes(data)
            report = self.pii.redact_file(src, dst)
            return dst.read_bytes(), f"{Path(clean_name(name)).stem}_redacted{ext}", report

    # -- collections
    def create_collection(self, name: str) -> dict:
        name = name.strip()
        if not name:
            raise Conflict("The collection name is empty.")
        try:
            return self.db.add_collection(name)
        except sqlite3.IntegrityError:
            raise Conflict("A collection with this name already exists.") from None

    def list_collections(self) -> list[dict]:
        return self.db.collections()

    def delete_collection(self, cid: str) -> None:
        self._collection(cid)
        self.retriever.delete_collection(cid)
        for doc in self.db.documents(cid):
            Path(doc["stored_path"]).unlink(missing_ok=True)
        self.db.delete_collection(cid)

    # -- documents
    def ingest(self, cid: str, name: str, data: bytes, sanitize: bool = True) -> dict:
        """Sanitize, then extract, chunk and index. The original is never kept."""
        self._collection(cid)
        ext = validate_file(name, data, self.settings.max_upload_mb)
        original, doc_id = clean_name(name), new_id()
        doc_name = original
        with private_tempdir() as tmp:
            src = tmp / f"original{ext}"
            src.write_bytes(data)
            report = None
            ready = src
            if sanitize:
                ready = tmp / f"redacted{ext}"
                report = self.pii.redact_file(src, ready)
                doc_name = self.pii.safe_doc_name(original, doc_id)
            taken = {d["doc_name"] for d in self.db.documents(cid)}
            stem, n = Path(doc_name).stem, 2
            while doc_name in taken:
                doc_name, n = f"{stem} ({n}){ext}", n + 1
            pages = extract_pages(ready)
            chunks = build_chunks(pages, doc_id, doc_name, cid, sanitize,
                                  self.settings.chunk_size, self.settings.chunk_overlap)
            if not chunks:
                raise Conflict("No readable text was found. If this is a scan, install Tesseract OCR.")
            stored = self.store / f"{doc_id}{ext}"
            shutil.copyfile(ready, stored)
        try:
            doc = self.db.add_document(doc_id, cid, doc_name, str(stored), sanitize, len(pages), len(chunks),
                                       sum(c.injection_flagged for c in chunks))
            self.retriever.add(cid, chunks)
        except Exception:
            self.db.delete_document(doc_id)
            stored.unlink(missing_ok=True)
            raise
        if report:
            self.db.add_audit(doc_id, original, doc_name, report)
        return {**doc, "report": report.__dict__ if report else None}

    def list_documents(self, cid: str) -> list[dict]:
        self._collection(cid)
        return self.db.documents(cid)

    def document_chunks(self, doc_id: str) -> list[dict]:
        doc = self._document(doc_id)
        return self.retriever.chunks(doc["collection_id"], doc_id)

    def delete_document(self, doc_id: str) -> None:
        doc = self._document(doc_id)
        self.retriever.delete_document(doc["collection_id"], doc_id)
        self.db.delete_document(doc_id)
        Path(doc["stored_path"]).unlink(missing_ok=True)

    def reindex_document(self, doc_id: str) -> dict:
        doc = self._document(doc_id)
        chunks = build_chunks(extract_pages(Path(doc["stored_path"])), doc_id, doc["doc_name"],
                              doc["collection_id"], bool(doc["is_redacted"]),
                              self.settings.chunk_size, self.settings.chunk_overlap)
        self.retriever.delete_document(doc["collection_id"], doc_id)
        self.retriever.add(doc["collection_id"], chunks)
        self.db.update_chunk_counts(doc_id, len(chunks), sum(c.injection_flagged for c in chunks))
        return self.db.document(doc_id)

    def audit_logs(self) -> list[dict]:
        return self.db.audits()

    # -- chat
    def chat(self, cid: str, question: str, session_id: str | None = None, mode: str = "hybrid_rerank",
             top_k: int | None = None) -> dict:
        return run_async(self.achat(cid, question, session_id, mode, top_k))

    async def achat(self, cid, question, session_id=None, mode="hybrid_rerank", top_k=None) -> dict:
        self._collection(cid)
        if not question.strip():
            raise Conflict("The question is empty.")
        if session_id is None:
            session_id = self.db.add_session(cid)
        else:
            session = self.db.session(session_id)
            if not session or session["collection_id"] != cid:
                raise NotFound("Chat session not found.")
        question, removed = self.pii.redact_query(question.strip())
        history = [m["content"] for m in self.db.messages(session_id) if m["role"] == "user"]
        standalone = await generator.rewrite_followup(question, history, self.provider)

        t0 = time.perf_counter()
        found = self.retriever.search(cid, standalone, mode, top_k or self.settings.top_k)
        t1 = time.perf_counter()
        result = await generator.answer(standalone, found, self.provider, self.settings.min_dense_score)
        t2 = time.perf_counter()

        self.db.add_message(session_id, "user", question)
        mid = self.db.add_message(session_id, "assistant", result.text, mode, (t1 - t0) * 1000, (t2 - t1) * 1000,
                                  int(result.citations.verified), int(result.refused))
        return {"session_id": session_id, "message_id": mid, "answer": result.text, "refused": result.refused,
                "badge": result.badge, "valid_citations": result.citations.valid,
                "invalid_citations": result.citations.invalid, "question_used": standalone,
                "pii_removed_from_question": removed, "sources": [h.to_dict() for h in found.hits],
                "retrieval_ms": (t1 - t0) * 1000, "generation_ms": (t2 - t1) * 1000}

    def messages(self, session_id: str) -> list[dict]:
        if not self.db.session(session_id):
            raise NotFound("Chat session not found.")
        return self.db.messages(session_id)

    def feedback(self, message_id: str, rating: int) -> None:
        message = self.db.message(message_id)
        if not message or message["role"] != "assistant":
            raise NotFound("Answer not found.")
        if rating not in (-1, 1):
            raise Conflict("The rating must be 1 or -1.")
        self.db.add_feedback(message_id, rating)

    def analytics(self) -> dict:
        return self.db.analytics()

    def benchmark(self, k: int = 5, judge: bool = False) -> dict:
        from rag_engine.evaluator import run_benchmark

        return run_benchmark(self.settings, self.retriever.embedder, self.retriever.reranker, k=k,
                             judge=self.provider if judge else None)
