"""Streamlit research paper assistant."""
import logging
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st
from dotenv import load_dotenv

from app.models import ModelConfigurationError
from app.tasks import generate_answer_stream, retrieve_context, rerank_results
from app.vectorstore import delete_paper, get_all_papers, ingest_paper

load_dotenv()
st.set_page_config(page_title="Research Paper Assistant", page_icon="📚", layout="wide")

if "library_id" not in st.session_state:
    st.session_state.library_id = uuid4().hex
if "messages" not in st.session_state:
    st.session_state.messages = []
if "history" not in st.session_state:
    st.session_state.history = []
if "notice" not in st.session_state:
    st.session_state.notice = []

persistent = os.getenv("PERSIST_PAPERS", "").lower() in {"1", "true"}
library_id = None if persistent else st.session_state.library_id


def upload(file, name):
    name = name.strip()
    try:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "upload.pdf"
            path.write_bytes(file.getbuffer())
            return ingest_paper(path, name, library_id)
    except OSError:
        logging.exception("Could not save temporary upload")
        return {"success": False, "error": "Could not read or temporarily save this upload."}


def show_sources(sources):
    if not sources:
        return
    with st.expander("Source excerpts"):
        for source in sources:
            st.text(f"[{source['number']}] {source['paper_name']} · Page {source['page_number']}")
            st.text(source["excerpt"])


def show_message(message):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        show_sources(message.get("sources", []))


def answer_question(query, use_local):
    history = st.session_state.history
    search_query = query
    if history:
        search_query = f"{history[-1]['question']}\n{query}"
    with st.spinner("Searching your papers…"):
        retrieved = retrieve_context(search_query, top_k=12, session_id=library_id)
        chunks = rerank_results(retrieved, query, top_k=6)
    final = {}
    with st.chat_message("assistant"):
        def text_stream():
            for item in generate_answer_stream(query, chunks, history, use_local):
                if isinstance(item, dict):
                    final.update(item)
                else:
                    yield item

        st.write_stream(text_stream())
        sources = final["sources"]
        show_sources(sources)
    st.session_state.messages.append({
        "role": "assistant", "content": final["answer"], "sources": sources,
    })
    if sources:
        history.append({"question": query, "answer": final["answer"]})
        del history[:-10]


st.title("Research Paper Assistant")
st.caption("Read across your research library and trace answers to their source pages.")

with st.sidebar:
    st.header("Research library")
    st.caption("Persistent local library" if persistent else "Private to this browser session")
    uploads = st.file_uploader("Add PDF papers", type=["pdf"], accept_multiple_files=True)
    names = [
        st.text_input("Paper title", value=Path(file.name).stem, key=f"title_{index}_{file.name}")
        for index, file in enumerate(uploads)
    ]
    if st.button("Index papers", type="primary", disabled=not uploads, use_container_width=True):
        notices = []
        with st.spinner("Extracting text and indexing papers…"):
            for file, name in zip(uploads, names):
                result = upload(file, name)
                if result["success"]:
                    notices.append(("success", f"{result['paper_name']} — {result['pages']} pages, {result['chunks_stored']} excerpts"))
                else:
                    notices.append(("error", f"{file.name}: {result['error']}"))
        st.session_state.notice = notices

    for kind, message in st.session_state.notice:
        (st.success if kind == "success" else st.error)(message)
    if st.session_state.notice and st.button("Dismiss upload results"):
        st.session_state.notice = []
        st.rerun()

    try:
        papers = get_all_papers(library_id)
    except Exception:
        logging.exception("Could not open library")
        papers = []
        st.error("The paper library could not be opened. Check the server configuration.")

    st.subheader(f"Papers ({len(papers)})")
    if not papers:
        st.caption("Your library is empty.")
    for paper in papers:
        label, remove = st.columns([4, 1])
        label.text(paper)
        if remove.button("×", key=f"remove_{paper}", help=f"Remove {paper}"):
            try:
                if delete_paper(paper, library_id):
                    st.session_state.messages = []
                    st.session_state.history = []
                    st.session_state.notice = []
                    st.rerun()
            except Exception:
                logging.exception("Paper deletion failed")
                st.error("Could not remove this paper. Try again.")

    st.divider()
    st.subheader("AI provider")
    provider_options = ["Local Ollama", "Groq cloud"]
    provider = st.radio("Model provider", provider_options, index=1 if os.getenv("GROQ_API_KEY") else 0)
    use_local = provider == "Local Ollama"
    if use_local:
        st.caption(f"Model: {os.getenv('OLLAMA_MODEL', 'llama3.2:3b')}. Requires a running Ollama server.")
    else:
        st.caption("Questions, excerpts, and conversation context are sent to Groq.")
        if not os.getenv("GROQ_API_KEY"):
            st.warning("Set GROQ_API_KEY in your environment to enable Groq.")

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.history = []
        st.rerun()

if not st.session_state.messages:
    st.info("Upload one or more text-based PDFs, then ask a question about their methods, findings, or conclusions.")

for message in st.session_state.messages:
    show_message(message)

query = st.chat_input("Ask a question about your papers", disabled=not papers)
if query and query.strip():
    query = query.strip()
    message = {"role": "user", "content": query}
    st.session_state.messages.append(message)
    show_message(message)
    try:
        answer_question(query, use_local)
    except ModelConfigurationError as error:
        st.error(str(error))
        st.session_state.messages.append({"role": "assistant", "content": str(error)})
    except Exception:
        logging.exception("Question answering failed")
        message = "The answer could not be generated. Check the selected model provider and try again."
        st.error(message)
        st.session_state.messages.append({"role": "assistant", "content": message})
