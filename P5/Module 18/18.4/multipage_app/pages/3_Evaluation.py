import json

import streamlit as st

from components.sidebar import render_sidebar
from utils.clients import get_llm_client, get_model

st.title("📏 Evaluation")
render_sidebar()

context = st.text_area("Context", "RAG retrieves relevant documents at inference time.")
answer = st.text_area("Answer", "RAG fetches documents when a question is asked and uses them to answer.")

if st.button("Score faithfulness"):
    with st.spinner("Judging..."):
        response = get_llm_client().chat.completions.create(
            model=get_model(),
            max_tokens=128,
            temperature=0,
            response_format={"type": "json_object"},
            extra_body={"reasoning": {"enabled": False}},
            messages=[
                {"role": "system", "content": 'Score how faithfully the answer is grounded in the context. '
                                              'Return JSON: {"score": <float 0-1>, "reason": "<one sentence>"}'},
                {"role": "user", "content": f"Context:\n{context}\n\nAnswer:\n{answer}"},
            ],
        )
        result = json.loads(response.choices[0].message.content)
    st.metric("Faithfulness", f"{float(result.get('score', 0)):.2f}")
    st.caption(result.get("reason", ""))
