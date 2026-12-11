import streamlit as st

from components.chat import init_session, render_messages
from components.sidebar import render_sidebar
from utils.clients import get_llm_client, get_model, stream_text
from utils.rag import index_document, retrieve

st.title("📚 RAG")
init_session("rag_messages")
init_session("rag_files")
settings = render_sidebar("rag_messages")

with st.sidebar:
    for file in st.file_uploader("Upload .txt or .md", type=["txt", "md"], accept_multiple_files=True) or []:
        if file.name not in st.session_state.rag_files:
            with st.spinner(f"Indexing {file.name}..."):
                n = index_document(file.read().decode("utf-8", errors="ignore"), file.name)
            st.session_state.rag_files.append(file.name)
            st.success(f"{file.name}: {n} chunks")

render_messages(st.session_state.rag_messages)

if question := st.chat_input("Ask about your documents..."):
    st.session_state.rag_messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    chunks = retrieve(question)
    context = "\n\n---\n\n".join(chunks) if chunks else "No documents indexed yet."
    system = f"Answer using ONLY the context below. If it is not there, say so.\n\nContext:\n{context}"
    with st.chat_message("assistant"):
        stream = get_llm_client().chat.completions.create(
            model=get_model(),
            max_tokens=1024,
            temperature=settings["temperature"],
            stream=True,
            extra_body={"reasoning": {"enabled": False}},
            messages=[{"role": "system", "content": system}, *st.session_state.rag_messages],
        )
        reply = st.write_stream(stream_text(stream))
    st.session_state.rag_messages.append({"role": "assistant", "content": reply})
