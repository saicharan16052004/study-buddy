import os
import streamlit as st
import rag

st.set_page_config(page_title="Study Buddy", page_icon="📚", layout="centered")
st.title("📚 Study Buddy")
st.caption("Upload your notes or textbook (PDF) and ask questions. Answers come only from your document.")

api_key = None
try:
    api_key = st.secrets.get("GEMINI_API_KEY")
except Exception:
    pass
api_key = api_key or os.getenv("GEMINI_API_KEY")

with st.sidebar:
    st.header("Setup")
    if not api_key:
        api_key = st.text_input("Gemini API key", type="password",
                                help="Free key from Google AI Studio")
    uploaded = st.file_uploader("Upload a PDF", type="pdf")
    top_k = st.slider("Chunks to retrieve", 2, 8, 4)
    if st.button("Clear chat"):
        st.session_state.messages = []

if uploaded:
    if st.session_state.get("file_name") != uploaded.name:
        with st.spinner("Reading and indexing your PDF..."):
            pages = rag.load_pdf(uploaded.read())
            chunks = rag.chunk_pages(pages)
            if not chunks:
                st.error("No text found. This may be a scanned PDF.")
                st.stop()
            st.session_state.chunks = chunks
            st.session_state.index = rag.build_index(chunks)
            st.session_state.file_name = uploaded.name
            st.session_state.messages = []
        st.sidebar.success(f"Indexed {len(chunks)} chunks from {len(pages)} pages")

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander("Sources"):
                for s in m["sources"]:
                    st.markdown(f"**Page {s['page']}** (match {s['score']:.2f})")
                    st.caption(s["text"][:400] + "...")

question = st.chat_input("Ask a question about your notes...")
if question:
    if not uploaded:
        st.warning("Upload a PDF first.")
    elif not api_key:
        st.warning("Add your Gemini API key in the sidebar.")
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching your notes..."):
                hits = rag.retrieve(question, st.session_state.index,
                                    st.session_state.chunks, k=top_k)
                try:
                    reply = rag.answer(question, hits, api_key)
                except Exception as e:
                    reply = f"Error calling the LLM: {e}"
            st.markdown(reply)
            found = "couldn't find this" not in reply.lower()
            sources = hits if found else []
            if sources:
                with st.expander("Sources"):
                    for s in sources:
                        st.markdown(f"**Page {s['page']}** (match {s['score']:.2f})")
                        st.caption(s["text"][:400] + "...")

        st.session_state.messages.append(
            {"role": "assistant", "content": reply, "sources": sources}
        )
