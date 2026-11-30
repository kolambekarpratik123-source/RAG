import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from client import get_client, mode_toggle  # noqa: E402

st.set_page_config(page_title="System Analytics", layout="wide")
mode_toggle()
st.title("System analytics")
stats = get_client().analytics()
answers = pd.DataFrame(stats["answers"])
cols = st.columns(5)
cols[0].metric("PII entities blocked", stats["entities_total"])
cols[1].metric("Documents indexed", stats["documents"])
cols[2].metric("Answers", len(answers))
cols[3].metric("Thumbs up", stats["thumbs_up"])
cols[4].metric("Thumbs down", stats["thumbs_down"])
st.caption("Counts cover documents that are still in a collection; deleting a document deletes its audit record.")
if stats["entities_by_type"]:
    st.subheader("Entities blocked by category")
    st.plotly_chart(px.bar(x=list(stats["entities_by_type"]), y=list(stats["entities_by_type"].values()),
                           labels={"x": "Entity type", "y": "Count"}))
if len(answers):
    st.subheader("Latency (ms)")
    st.plotly_chart(px.box(answers.melt(id_vars="mode", value_vars=["retrieval_ms", "generation_ms"],
                                        var_name="stage", value_name="ms"), x="mode", y="ms", color="stage"))
    answered = answers[answers["refused"] == 0]
    if len(answered):
        st.metric("Answers with verified citations", f"{answered['citations_valid'].mean():.0%}")
else:
    st.info("No questions asked yet.")
