"""Home page.  streamlit run frontend/app.py"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from client import get_client, get_settings, mode_toggle  # noqa: E402

st.set_page_config(page_title="Private Research Assistant", layout="wide")
mode_toggle()
st.title("Private Document Research Assistant")
st.write("Documents are redacted on this computer before anything is indexed or sent to a language model.")
st.warning("Automatic detection is best effort and can miss personal data. Check the redacted preview before "
           "relying on it.")
try:
    stats = get_client().analytics()
    a, b, c = st.columns(3)
    a.metric("Collections", stats["collections"])
    b.metric("Documents indexed", stats["documents"])
    c.metric("PII entities blocked", stats["entities_total"])
except Exception as exc:
    st.error(f"Couldn't load the workspace: {exc}")
st.caption(f"LLM provider: {get_settings().llm_provider}. Use the pages in the sidebar, starting with "
           "Collection Manager.")
