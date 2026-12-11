import streamlit as st

from components.chat import init_session, render_messages
from components.sidebar import render_sidebar
from utils.clients import get_llm_client, get_model, stream_text

st.title("💬 Chat")
init_session("chat_messages")
settings = render_sidebar("chat_messages")
render_messages(st.session_state.chat_messages)

if user_input := st.chat_input("Type a message..."):
    st.session_state.chat_messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)
    with st.chat_message("assistant"):
        stream = get_llm_client().chat.completions.create(
            model=get_model(),
            max_tokens=1024,
            temperature=settings["temperature"],
            stream=True,
            extra_body={"reasoning": {"enabled": False}},
            messages=[{"role": "system", "content": "You are a helpful assistant."}, *st.session_state.chat_messages],
        )
        reply = st.write_stream(stream_text(stream))
    st.session_state.chat_messages.append({"role": "assistant", "content": reply})
