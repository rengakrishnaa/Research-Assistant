# Research Paper Assistant

A Python and Streamlit application that lets readers upload academic papers, retrieve relevant passages, and generate answers with page-level citations.

## Features

- Search across multiple uploaded PDFs with semantic similarity.
- Generate grounded answers with Groq or Ollama and inspect supporting excerpts.
- Explore retrieval without a model API key using Evidence search.
- Try the included fictional research note; its illustrative data is clearly labeled.
- Keep each browser session's paper library private.

## Architecture

```mermaid
flowchart LR
    PDF[PDF documents] --> Parse[pypdf extraction]
    Parse --> Split[Text chunking]
    Split --> Embed[MiniLM embeddings]
    Embed --> DB[(ChromaDB)]
    Q[User question] --> Search[Semantic search]
    DB --> Search
    Search --> Rank[Page-diverse ranking]
    Rank --> LLM[Groq or Ollama]
    LLM --> Answer[Answer and page citations]
    Rank --> Evidence[Evidence search]
```

Streamlit handles all UI and session state. LangChain splits and retrieves document chunks, ChromaDB stores vectors and page metadata, and MiniLM produces CPU embeddings using ONNX Runtime. The default ONNX encoder avoids installing the much larger PyTorch runtime for a lightweight deployment. Groq or Ollama generate text from the retrieved excerpts.

## Run locally

Use Python 3.12.

```bash
python -m venv .venv
```

Activate the environment (`.venv\Scripts\activate` on Windows or `source .venv/bin/activate` on Linux/macOS), then install and run:

```bash
python -m pip install -r requirements.txt
python run.py
```

The first indexing request downloads the MiniLM embedding model. Evidence search works without AI credentials.

### Enable AI answers

Copy `.env.example` to `.env` and configure a provider.

- **Groq (cloud):** obtain an API key from [Groq](https://console.groq.com), set `GROQ_API_KEY`, and select Groq cloud. Questions, excerpts, and recent conversation are sent to Groq.
- **Ollama (local):** install Ollama, run `ollama pull llama3.2:3b`, keep Ollama running, and select Local Ollama.

If a provider model becomes unavailable, set `GROQ_MODEL` or `OLLAMA_MODEL` to an available model.

### Deploy on Streamlit Community Cloud

1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) using GitHub.
2. Choose this repository, the `main` branch, and `app/main.py` as the entrypoint.
3. Select Python 3.12 in Advanced settings.
4. To enable Groq answers, add `GROQ_API_KEY = "your-key"` to the app's secrets. Evidence search also works without this setting.
5. Deploy and share the generated `.streamlit.app` URL.

Secrets belong in the cloud settings or local `.env`, which Git ignores.

## Paper libraries and citations

The default library is private to a browser session. PDF uploads are limited to 25 MB each. Scanned documents need a text layer (OCR) before indexing.

Numbered citations correspond to source excerpts beneath the answer. Verify generated claims against the original paper.

For a trusted single-user local installation, set `PERSIST_PAPERS=true` to reuse the on-disk Chroma library. Avoid shared persistent mode on public deployments.

If you have an existing library indexed with the original sentence-transformers backend, install `requirements-local.txt` and set `EMBEDDING_BACKEND=huggingface` to preserve the original encoder. Custom embedding models can be configured with `EMBEDDING_MODEL` after installing the optional dependencies. Reindex when changing embedding models.

## Testing

```bash
python -m unittest discover -s tests -v
```

The regression tests generate a PDF and use deterministic embeddings and a simulated text model, so they do not require API credentials or model downloads.
