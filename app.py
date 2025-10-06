import streamlit as st
from rag_gemini import answer_query

st.set_page_config(page_title="GreenTalk RAG Chatbot", layout="wide")

st.title("🌱 GreenTalk - RAG Chatbot (Gemini)")
st.write("Ask climate & sustainability questions, powered by RAG + Gemini.")

# Session state for chat history
if "history" not in st.session_state:
    st.session_state.history = []

# User input
query = st.text_input("Ask a question:")

if query:
    with st.spinner("Thinking..."):
        out = answer_query(query)
        st.session_state.history.append({"q": query, "a": out["answer"], "s": out["sources"]})

# Display chat history
for chat in reversed(st.session_state.history):
    st.markdown(f"**You:** {chat['q']}")
    st.markdown(f"**Bot:** {chat['a']}")
    st.markdown(f"_Sources: {', '.join(chat['s'])}_")
    st.markdown("---")
