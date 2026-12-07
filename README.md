# RAG Document Assistant

A Streamlit app for asking questions about uploaded PDF documents using semantic and keyword retrieval.

## Project structure

```text
app.py                  Streamlit application entry point
src/rag_project/        Reusable RAG code
scripts/                Developer utilities
tests/                  Manual checks and retrieval test scripts
data/documents/         Local PDF samples (ignored by Git)
data/chroma_db/         Local index for manual scripts only (ignored by Git)
```

## Run locally

1. Create and activate a Python virtual environment.
2. Install dependencies with `pip install -r requirements.txt`.
3. Copy `.env.example` to `.env` and add your Google API key.
4. Start the app from the project root with `streamlit run app.py`.

The app accepts PDFs through the upload control. Uploaded text, its Chroma index, and chat history stay in Streamlit session memory; the app does not write them to the repository or a persistent Chroma folder. They are lost when the session or app restarts.

## Deploy on Streamlit Community Cloud

1. Push the `feat/v2` branch to GitHub and select this repository and branch in Streamlit Community Cloud.
2. Set the app entrypoint to `app.py` and select Python 3.12 in Advanced settings.
3. Add this to the app's **Secrets** field (replace the placeholder with your key; do not commit the real value):

   ```toml
   GOOGLE_API_KEY = "your_real_api_key"
   ```

The app reads the key from Streamlit secrets in the cloud and from `.env` locally. Retrieved document text is sent to the Gemini API to generate answers. Do not use sensitive documents with Gemini's unpaid service; review the [Gemini API data terms](https://ai.google.dev/gemini-api/terms) for the applicable handling rules. Set the app's visibility to private in Streamlit settings if only invited users should access it.

## Developer utilities

- `python scripts/list_models.py` lists available Gemini models.
- Scripts under `tests/` are exploratory/manual checks and may require a populated local Chroma index and API key.
