"""One interface over both modes: in-process (standalone) or FastAPI over HTTP (api)."""
from __future__ import annotations

import base64
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402

from core.config import get_settings  # noqa: E402
from core.pii_adapter import RedactionReport  # noqa: E402

MODES = ["hybrid_rerank", "hybrid", "dense"]


class ApiError(RuntimeError):
    pass


class ApiClient:
    """Mirrors the RagService methods the pages use."""

    def __init__(self, url: str):
        self._http = httpx.Client(base_url=url, timeout=600)

    def _call(self, method: str, path: str, **kw):
        try:
            r = self._http.request(method, path, **kw)
        except httpx.HTTPError as exc:
            raise ApiError(f"Can't reach the API at {self._http.base_url}: {exc}") from exc
        if r.is_error:
            try:
                body = r.json()
                raise ApiError(str(body.get("error") or body.get("detail")))
            except ValueError:
                raise ApiError(f"HTTP {r.status_code}") from None
        return r.json()

    def redact(self, name, data):
        out = self._call("POST", "/api/redact", files={"file": (name, data)})
        return base64.b64decode(out["content_base64"]), out["filename"], RedactionReport(**out["report"])

    def list_collections(self):
        return self._call("GET", "/api/collections")

    def create_collection(self, name):
        return self._call("POST", "/api/collections", json={"name": name})

    def delete_collection(self, cid):
        self._call("DELETE", f"/api/collections/{cid}")

    def ingest(self, cid, name, data, sanitize=True):
        return self._call("POST", "/api/documents", files={"file": (name, data)},
                          data={"collection_id": cid, "sanitize": str(sanitize).lower()})

    def list_documents(self, cid):
        return self._call("GET", f"/api/collections/{cid}/documents")

    def document_chunks(self, doc_id):
        return self._call("GET", f"/api/documents/{doc_id}/chunks")

    def delete_document(self, doc_id):
        self._call("DELETE", f"/api/documents/{doc_id}")

    def reindex_document(self, doc_id):
        return self._call("POST", f"/api/documents/{doc_id}/reindex")

    def audit_logs(self):
        return self._call("GET", "/api/audit")

    def chat(self, cid, question, session_id=None, mode="hybrid_rerank", top_k=5):
        return self._call("POST", "/api/chat", json={"collection_id": cid, "question": question,
                                                     "session_id": session_id, "mode": mode, "top_k": top_k})

    def feedback(self, message_id, rating):
        self._call("POST", "/api/feedback", json={"message_id": message_id, "rating": rating})

    def analytics(self):
        return self._call("GET", "/api/analytics")

    def benchmark(self, k=5, judge=False):
        return self._call("POST", "/api/benchmark", json={"k": k, "judge": judge})


@st.cache_resource(show_spinner="Loading the language models (first start can take a minute)...")
def _service():
    from rag_engine.service import RagService

    return RagService()


@st.cache_resource
def _api(url: str):
    return ApiClient(url)


def get_client():
    mode = st.session_state.get("deployment_mode", get_settings().deployment_mode)
    return _api(get_settings().api_url) if mode == "api" else _service()


def mode_toggle() -> None:
    options = {"standalone": "Direct core", "api": "FastAPI over HTTP"}
    current = st.session_state.get("deployment_mode", get_settings().deployment_mode)
    picked = st.sidebar.radio("Execution mode", list(options), format_func=options.get,
                              index=list(options).index(current))
    st.session_state["deployment_mode"] = picked


def pick_collection(client, label="Collection"):
    rows = client.list_collections()
    if not rows:
        st.info("No collections yet. Create one in the Collection Manager.")
        return None
    return st.selectbox(label, rows, format_func=lambda c: f"{c['name']} ({c['documents']} documents)")
