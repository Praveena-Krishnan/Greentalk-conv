# app/streamlit_app.py
import streamlit as st
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1] / "scripts"))
from qa_pipeline import answer_query

st.set_page_config(page_title="GreenTalk Prototype", layout="centered")
st.title("GreenTalk — Climate QA (Prototype)")

if "history" not in st.session_state:
    st.session_state.history = []

with st.form("ask_form"):
    question = st.text_input("Ask a climate question (e.g., 'What are Scope 1, 2, 3 emissions?')", "")
    submitted = st.form_submit_button("Ask")
    if submitted and question.strip():
        with st.spinner("Retrieving sources and generating answer..."):
            res = answer_query(question, k=3)
        st.session_state.history.append({"q": question, "a": res["answer"], "sources": res["sources"]})

for item in reversed(st.session_state.history):
    st.markdown(f"**Q:** {item['q']}")
    st.markdown(f"**A:** {item['a']}")
    st.markdown(f"**Sources:** {', '.join(item['sources'])}")
    st.markdown("---")
