import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from client import get_client, mode_toggle  # noqa: E402

st.set_page_config(page_title="RAG and Privacy Benchmark", layout="wide")
mode_toggle()
st.title("RAG and privacy benchmark")
st.write("Indexes the synthetic sample PDFs with and without redaction and scores every retrieval mode on both. "
         "The unredacted copy stays in this process and only meets the offline mock model.")
k = st.slider("K", 1, 10, 5)
judge = st.checkbox("Also run the LLM judge (heuristic, local models only)")
if st.button("Run benchmark", type="primary"):
    try:
        with st.spinner("Running..."):
            st.session_state["bench"] = get_client().benchmark(k, judge)
    except Exception as exc:
        st.error(str(exc))

if "bench" in st.session_state:
    from rag_engine.evaluator import MODES, table_rows

    result = st.session_state["bench"]
    frame = pd.DataFrame(table_rows(result))
    red, raw = result["arms"]["redacted"], result["arms"]["unredacted"]
    a, b, c = st.columns(3)
    a.metric("PII entities protected", red["entities_protected"])
    b.metric("Planted PII in the redacted index", f"{len(red['planted_pii_in_index'])}/{result['planted_pii']}")
    c.metric("Planted PII in the unredacted index", f"{len(raw['planted_pii_in_index'])}/{result['planted_pii']}")
    st.subheader("Retrieval modes, redacted corpus")
    st.plotly_chart(px.bar(frame[frame.corpus == "redacted"].melt(
        id_vars="mode", value_vars=["precision", "recall", "mrr", "ndcg"]),
        x="variable", y="value", color="mode", barmode="group", range_y=[0, 1]))
    st.subheader("Privacy versus utility")
    metric = st.selectbox("Metric", ["recall", "ndcg", "faithfulness", "recall_non_pii_questions"])
    st.plotly_chart(px.bar(frame, x="mode", y=metric, color="corpus", barmode="group", range_y=[0, 1]))
    st.dataframe(frame, hide_index=True)
    st.dataframe(pd.DataFrame(result["delta"]).T)
    if judge:
        st.caption("Heuristic LLM judge, 1 to 5. Not part of the deterministic metrics.")
        st.dataframe([{"mode": m, **{x: v for x, v in red["modes"][m]["summary"].items()
                                     if x.startswith("heuristic")}} for m in MODES], hide_index=True)
    st.download_button("Export CSV", frame.to_csv(index=False), file_name="benchmark.csv")
