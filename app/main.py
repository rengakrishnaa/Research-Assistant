"""Research workspace built with native Streamlit widgets."""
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
from app.tasks import build_sources, generate_answer_stream, retrieve_context, rerank_results
from app.vectorstore import delete_paper, get_all_papers, ingest_paper

load_dotenv()
st.set_page_config(
    page_title="Research Paper Assistant",
    page_icon=":material/library_books:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# The theme is defined in .streamlit/config.toml. These few rules just adjust spacing.
st.markdown("""
<style>
.block-container {max-width: 1120px; padding-top: 2.8rem; padding-bottom: 2rem;}
[data-testid="stSidebar"] .block-container {padding-top: 2rem;}
[data-testid="stMetricValue"] {font-size: 1.8rem;}
[data-testid="stChatMessage"] {border-radius: 12px;}
h1 {letter-spacing: -0.045em;}
</style>
""", unsafe_allow_html=True)

for key, default in {
    "library_id": uuid4().hex,
    "messages": [],
    "history": [],
    "notice": [],
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

persistent = os.getenv("PERSIST_PAPERS", "").lower() in {"1", "true"}
library_id = None if persistent else st.session_state.library_id
SAMPLE_PAPER = Path(__file__).parent / "assets" / "sample-research-note.pdf"
SAMPLE_TITLE = "Sample research note (fictional)"
SUGGESTED_QUESTIONS = (
    "What is the main contribution?",
    "How was the experiment designed?",
    "What are the key findings and limitations?",
)


def upload(file, name):
    try:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "upload.pdf"
            path.write_bytes(file.getbuffer())
            return ingest_paper(path, name, library_id)
    except OSError:
        logging.exception("Could not save temporary upload")
        return {"success": False, "error": "Could not read or temporarily save this upload."}


def notice_for(result, fallback_name):
    if result["success"]:
        return ("success", f"{result['paper_name']} · {result['pages']} pages · {result['chunks_stored']} excerpts")
    return ("error", f"{fallback_name}: {result['error']}")


def show_sources(sources):
    if not sources:
        return
    with st.expander(f"Source evidence · {len(sources)} excerpts"):
        for source in sources:
            with st.container(border=True):
                st.text(f"[{source['number']}] {source['paper_name']} · Page {source['page_number']}")
                # Plain text prevents document-provided Markdown from being rendered.
                st.text(source["excerpt"])


def show_message(message):
    if message["role"] == "assistant":
        with st.chat_message("assistant", avatar=":material/auto_stories:"):
            st.markdown(message["content"])
            show_sources(message.get("sources", []))
    else:
        with st.chat_message("user"):
            st.markdown(message["content"])


def answer_question(query, provider):
    history = st.session_state.history
    search_query = f"{history[-1]['question']}\n{query}" if history else query
    with st.spinner("Retrieving the most relevant passages…"):
        retrieved = retrieve_context(search_query, top_k=12, session_id=library_id)
        chunks = rerank_results(retrieved, query, top_k=6)

    if provider == "Evidence search":
        answer = (
            "Here are the passages most relevant to your question. "
            "Open the source evidence to read their text and page references."
            if chunks else "No relevant passages were found in your library."
        )
        message = {"role": "assistant", "content": answer, "sources": build_sources(chunks)}
        show_message(message)
        st.session_state.messages.append(message)
        return

    final = {}
    with st.chat_message("assistant", avatar=":material/auto_stories:"):
        def text_stream():
            for item in generate_answer_stream(query, chunks, history, provider == "Local Ollama"):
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


with st.sidebar:
    st.markdown("### :material/library_books: Paper library")
    st.caption("Private to your session" if not persistent else "Persistent local library")
    with st.expander("Add PDF papers", expanded=True, icon=":material/upload_file:"):
        uploads = st.file_uploader(
            "Upload text-based PDFs (25 MB each)",
            type=["pdf"], accept_multiple_files=True,
        )
        names = [
            st.text_input("Paper title", value=Path(file.name).stem, key=f"title_{index}_{file.name}")
            for index, file in enumerate(uploads)
        ]
        if st.button("Index papers", type="primary", disabled=not uploads, use_container_width=True):
            with st.spinner("Extracting and indexing your documents…"):
                st.session_state.notice = [
                    notice_for(upload(file, name), file.name)
                    for file, name in zip(uploads, names)
                ]

    for kind, message in st.session_state.notice:
        (st.success if kind == "success" else st.error)(message)
    if st.session_state.notice and st.button("Dismiss results", use_container_width=True):
        st.session_state.notice = []
        st.rerun()

    try:
        papers = get_all_papers(library_id)
    except Exception:
        logging.exception("Could not open library")
        papers = []
        st.error("The paper library could not be opened.")

    st.subheader(f"Indexed papers ({len(papers)})")
    if not papers:
        st.caption("No documents indexed yet.")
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
    st.markdown("### :material/tune: Research settings")
    provider_options = ["Evidence search", "Groq cloud", "Local Ollama"]
    provider = st.radio(
        "Answer mode", provider_options,
        index=1 if os.getenv("GROQ_API_KEY") else 0,
    )
    if provider == "Evidence search":
        st.caption("Retrieve source passages without an AI API key.")
    elif provider == "Local Ollama":
        st.caption(f"Model {os.getenv('OLLAMA_MODEL', 'llama3.2:3b')}. Requires a running Ollama server.")
    else:
        st.caption("Questions, excerpts and conversation context are sent to Groq.")
        if not os.getenv("GROQ_API_KEY"):
            st.warning("Configure GROQ_API_KEY in the deployment secrets to generate AI answers.")
    if st.button("Clear conversation", use_container_width=True, icon=":material/restart_alt:"):
        st.session_state.messages = []
        st.session_state.history = []
        st.rerun()

st.title("Research Paper Assistant")
st.markdown("Explore academic papers, compare findings, and verify every answer with page-level evidence.")

stats = st.columns(3)
stats[0].metric("Indexed papers", len(papers), border=True)
question_count = stats[1].empty()
question_count.metric("Questions asked", sum(msg["role"] == "user" for msg in st.session_state.messages), border=True)
stats[2].metric("Answer mode", provider, border=True)

st.divider()

suggested_query = None
if not papers:
    with st.container(border=True):
        st.subheader("Start with a paper")
        st.write("Add a PDF in your library, or use the included fictional research note to explore the retrieval workflow.")
        if st.button("Try the sample paper", type="primary", icon=":material/description:"):
            with st.spinner("Indexing the sample research note…"):
                result = ingest_paper(SAMPLE_PAPER, SAMPLE_TITLE, library_id)
            st.session_state.notice = [notice_for(result, SAMPLE_TITLE)]
            st.rerun()

    cols = st.columns(3)
    for col, icon, title, detail in zip(
        cols,
        (":material/upload_file:", ":material/search:", ":material/format_quote:"),
        ("1. Add a paper", "2. Ask a question", "3. Check the evidence"),
        (
            "Upload one or more text-based academic PDFs.",
            "Find relevant passages or generate a grounded answer.",
            "Read the retrieved excerpts and their page numbers.",
        ),
    ):
        with col.container(border=True):
            st.markdown(f"**{icon} {title}**")
            st.caption(detail)

elif not st.session_state.messages:
    st.subheader("Ask your first question")
    columns = st.columns(3)
    for column, question in zip(columns, SUGGESTED_QUESTIONS):
        if column.button(question, use_container_width=True):
            suggested_query = question

for message in st.session_state.messages:
    show_message(message)

typed_query = st.chat_input("Ask a question about your papers…", disabled=not papers)
query = suggested_query or typed_query
if query and query.strip():
    query = query.strip()
    message = {"role": "user", "content": query}
    st.session_state.messages.append(message)
    question_count.metric("Questions asked", sum(msg["role"] == "user" for msg in st.session_state.messages), border=True)
    show_message(message)
    try:
        answer_question(query, provider)
    except ModelConfigurationError as error:
        st.error(str(error))
        st.session_state.messages.append({"role": "assistant", "content": str(error)})
    except Exception:
        logging.exception("Question answering failed")
        message = "The answer could not be generated. Check the selected mode and try again."
        st.error(message)
        st.session_state.messages.append({"role": "assistant", "content": message})
