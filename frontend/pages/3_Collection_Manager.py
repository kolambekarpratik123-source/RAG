import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from client import get_client, mode_toggle, pick_collection  # noqa: E402

st.set_page_config(page_title="Collection Manager", layout="wide")
mode_toggle()
st.title("Collection manager")
client = get_client()
with st.form("new", clear_on_submit=True):
    name = st.text_input("New collection name")
    if st.form_submit_button("Create"):
        try:
            client.create_collection(name)
            st.success("Created.")
        except Exception as exc:
            st.error(str(exc))

collection = pick_collection(client)
if collection:
    for doc in client.list_documents(collection["id"]):
        status = "sanitized" if doc["is_redacted"] else "NOT sanitized"
        with st.expander(f"{doc['doc_name']}: {doc['chunks']} chunks, {status}"):
            if doc["flagged_chunks"]:
                st.warning(f"{doc['flagged_chunks']} chunk(s) look like prompt injection and are withheld "
                           "from the model.")
            a, b = st.columns(2)
            if a.button("Re-index", key="r" + doc["id"]):
                try:
                    client.reindex_document(doc["id"])
                    st.success("Re-indexed from the stored copy.")
                except Exception as exc:
                    st.error(str(exc))
            if b.button("Delete document", key="d" + doc["id"]):
                client.delete_document(doc["id"])
                st.rerun()
            st.dataframe([{"Page": c["page_number"], "Chunk": c["chunk_index"], "Flagged": c["injection_flagged"],
                           "Text": c["text"]} for c in client.document_chunks(doc["id"])], hide_index=True)
    confirm = st.checkbox("I want to delete this whole collection")
    if st.button("Delete collection", disabled=not confirm):
        client.delete_collection(collection["id"])
        st.rerun()

st.subheader("PII audit history")
logs = client.audit_logs()
st.dataframe([{"When": a["created_at"], "Original": a["original_filename"], "Stored as": a["redacted_filename"],
               "Entities": a["total_entities"],
               "Breakdown": ", ".join(f"{k}: {v}" for k, v in a["breakdown"].items()),
               "Warnings": " ".join(a["warnings"])} for a in logs], hide_index=True)
