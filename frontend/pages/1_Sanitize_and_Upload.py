import sys
import tempfile
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from client import get_client, mode_toggle, pick_collection  # noqa: E402

st.set_page_config(page_title="Sanitize and Upload", layout="wide")
mode_toggle()
st.title("Sanitize and upload")


def preview(name: str, data: bytes, key: str) -> None:
    from PII_2 import pymupdf

    from rag_engine.ingestion import extract_pages

    ext = Path(name).suffix.lower()
    if ext == ".pdf":
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            page = 1 if doc.page_count == 1 else st.number_input("Page", 1, doc.page_count, key=key)
            st.image(doc[int(page) - 1].get_pixmap(dpi=100).tobytes("png"))
    elif ext in {".png", ".jpg", ".jpeg"}:
        st.image(data)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"file{ext}"
            path.write_bytes(data)
            st.text_area("Text", extract_pages(path)[0][1][:20000], height=400, key=key, disabled=True)


client = get_client()
upload = st.file_uploader("Document", type=["pdf", "docx", "txt", "md", "csv", "png", "jpg", "jpeg"])
if upload:
    data = upload.getvalue()
    token = (upload.file_id, st.session_state["deployment_mode"])
    if st.session_state.get("redact_token") != token:
        st.session_state.pop("redacted", None)
        try:
            with st.spinner("Finding personal data..."):
                st.session_state["redacted"] = client.redact(upload.name, data)
            st.session_state["redact_token"] = token
        except Exception as exc:
            st.error(str(exc))
    if "redacted" in st.session_state:
        out, name, report = st.session_state["redacted"]
        for warning in report.warnings:
            st.warning(warning)
        left, right = st.columns(2)
        with left:
            st.subheader("Original")
            preview(upload.name, data, "before")
        with right:
            st.subheader("Redacted")
            preview(name, out, "after")
        st.subheader(f"Audit report: {report.redactions} redactions")
        st.dataframe([{"Entity type": k, "Count": v} for k, v in sorted(report.entities.items())],
                     hide_index=True)
        if report.vetoed:
            st.caption(f"{report.vetoed} low-confidence detections were kept as false positives.")
        st.download_button("Download redacted file", out, file_name=name)
        st.divider()
        collection = pick_collection(client)
        if collection and st.button("Index sanitized document into RAG collection", type="primary"):
            try:
                with st.spinner("Indexing..."):
                    doc = client.ingest(collection["id"], upload.name, data)
                st.success(f"Indexed {doc['doc_name']}: {doc['chunks']} chunks from {doc['pages']} page(s).")
            except Exception as exc:
                st.error(str(exc))
else:
    st.session_state.pop("redacted", None)
    st.session_state.pop("redact_token", None)
