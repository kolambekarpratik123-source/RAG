import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from client import MODES, get_client, mode_toggle, pick_collection  # noqa: E402

st.set_page_config(page_title="Private Research Chat", layout="wide")
mode_toggle()
st.title("Private research chat")
client = get_client()
collection = pick_collection(client)
if not collection:
    st.stop()
mode = st.sidebar.selectbox("Retrieval mode", MODES)
top_k = st.sidebar.slider("Top-K chunks", 1, 10, 5)
key = (collection["id"], st.session_state["deployment_mode"])
if st.session_state.get("chat_key") != key or st.sidebar.button("New conversation"):
    st.session_state.update(chat_key=key, chat_session=None, turns=[])


def show(turn: dict, index: int) -> None:
    with st.chat_message("user"):
        st.text(turn["question"])
    r = turn["result"]
    with st.chat_message("assistant"):
        st.text(r["answer"])
        if r["badge"] == "Citations Verified":
            st.success(r["badge"])
        elif r["refused"]:
            st.info(r["badge"])
        else:
            st.warning(f"{r['badge']}: {r['invalid_citations'] or 'no citations given'}")
        if r["pii_removed_from_question"]:
            st.caption(f"{r['pii_removed_from_question']} personal detail(s) were removed from your question.")
        if r["question_used"] != turn["question"]:
            st.caption(f"Searched for: {r['question_used']}")
        st.caption(f"Retrieval {r['retrieval_ms']:.0f} ms, generation {r['generation_ms']:.0f} ms")
        with st.expander(f"Sources ({len(r['sources'])})"):
            for hit in r["sources"]:
                st.markdown(f"**{hit['doc_name']}, p. {hit['page_number']}**")
                if hit["injection_flagged"]:
                    st.warning("Looks like a prompt injection, so it was not shown to the model.")
                st.text(hit["text"])
                st.caption(", ".join(f"{s}: {hit[s]:.4f}" for s in
                                     ("dense_score", "bm25_score", "rrf_score", "rerank_score")
                                     if hit[s] is not None))
        rating = st.feedback("thumbs", key=f"fb_{r['message_id']}")
        if rating is not None and turn.get("rated") != rating:
            client.feedback(r["message_id"], 1 if rating == 1 else -1)
            turn["rated"] = rating


for i, turn in enumerate(st.session_state["turns"]):
    show(turn, i)
question = st.chat_input("Ask about this collection")
if question:
    try:
        with st.spinner("Searching..."):
            result = client.chat(collection["id"], question, st.session_state["chat_session"], mode, top_k)
        st.session_state["chat_session"] = result["session_id"]
        st.session_state["turns"].append({"question": question, "result": result})
        st.rerun()
    except Exception as exc:
        st.error(str(exc))
