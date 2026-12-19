---
title: Research Paper Assistant
emoji: 📚
colorFrom: blue
colorTo: purple
sdk: streamlit
sdk_version: 1.38.0
python_version: "3.12"
app_file: app/main.py
pinned: false
---

# Research Paper Assistant

Upload academic PDFs, ask questions about their findings, compare papers, and inspect the excerpts that support generated answers.

## Run locally

Use Python 3.11 or 3.12.

```bash
python -m venv .venv
```

Activate the environment (`.venv\Scripts\activate` on Windows, `source .venv/bin/activate` on Linux/macOS), then install dependencies.

```bash
python -m pip install -r requirements.txt
python run.py
```

Streamlit prints the local URL when it starts. The first PDF indexing request downloads the sentence-transformer model and may take a few minutes.

## Configure an AI provider

Copy `.env.example` to `.env` and configure either provider.

- **Ollama (local)**: install Ollama, run `ollama pull llama3.2:3b`, and keep Ollama running. Select Local Ollama in the sidebar.
- **Groq (cloud)**: obtain an API key from [Groq](https://console.groq.com), set `GROQ_API_KEY`, and select Groq cloud in the sidebar. Questions, retrieved excerpts and recent conversation context are sent to Groq when selected.

The app does not automatically switch providers. If a configured model is retired or unavailable, set `GROQ_MODEL` or `OLLAMA_MODEL` to an available model.

## Paper libraries and citations

Upload one or more text-based PDF files and press Index papers. The default library is isolated per browser session. Reloading or reconnecting after the session expires may require uploading again.

For a trusted single-user local installation, set `PERSIST_PAPERS=true` to reuse the on-disk Chroma library between restarts. Existing persistent libraries use `.chroma` by default. Do not enable this on public multi-user instances, since persistent mode shares its library among viewers.

Numbered citations correspond to Source excerpts beneath each answer. Review the evidence and the original paper before relying on model-generated claims. Scanned PDFs without a text layer need OCR before indexing.

## Deploy

The included Hugging Face Spaces metadata uses Streamlit and Python 3.12. Configure `GROQ_API_KEY` using your deployment's secret settings if you want cloud generation.

[Existing hosted application](https://huggingface.co/spaces/Krishrk/research-paper-assistant)

## Run the regression tests

```bash
python -m unittest discover -s tests -v
```

The tests use a generated PDF and deterministic embeddings, so they do not need AI credentials or a model download.
