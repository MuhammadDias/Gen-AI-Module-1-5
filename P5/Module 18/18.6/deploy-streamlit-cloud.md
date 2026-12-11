# 18.6 Deploying to Streamlit Cloud

1. Push your app to a public GitHub repo.
2. Create `requirements.txt`:
   ```bash
   pip freeze > requirements.txt
   ```
   or pin the versions manually (see [requirements.txt](requirements.txt) in this folder).
3. Add `.streamlit/secrets.toml` to `.gitignore`:
   ```bash
   echo ".streamlit/secrets.toml" >> .gitignore
   ```
4. Go to <https://share.streamlit.io> → **New app** → select your repo/branch/file
   → **Advanced settings** → add secrets (same format as `secrets.toml`) → **Deploy**.

For this project the secret is `OPEN_ROUTER_API_KEY` (the book uses `ANTHROPIC_API_KEY` and `OPENAI_API_KEY`).

## Runtime tips

- Streamlit Cloud gives you 1 GB RAM on the free tier.
- Use `@st.cache_resource` for ChromaDB - it persists between reruns.
- For persistent vector stores on Cloud, use Pinecone or Qdrant instead of local ChromaDB.
- Set `PYTHONPATH` if using a `src/` layout by adding this to `.streamlit/config.toml`:
  ```toml
  [runner]
  pythonPath = "src"
  ```
