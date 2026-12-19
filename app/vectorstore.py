"""PDF indexing and retrieval."""
import os
from pathlib import Path
from threading import RLock
from uuid import uuid4

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.models import get_embeddings

CHROMA_PATH = os.getenv("CHROMA_PATH", str(Path(__file__).resolve().parents[1] / ".chroma"))
COLLECTION_NAME = "research_papers"
_write_lock = RLock()


class LazyEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return get_embeddings().embed_documents(texts)

    def embed_query(self, text):
        return get_embeddings().embed_query(text)


def get_vectorstore(session_id=None):
    """Provide an isolated ephemeral library, or the persistent local library."""
    name = COLLECTION_NAME
    options = {"persist_directory": CHROMA_PATH}
    if session_id:
        name = f"session_{session_id}"
        options = {}
    return Chroma(collection_name=name, embedding_function=LazyEmbeddings(), **options)


def load_and_split_pdf(pdf_path, paper_name):
    pages = PyPDFLoader(str(pdf_path)).load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900, chunk_overlap=120,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(page for page in pages if page.page_content.strip())
    for index, chunk in enumerate(chunks):
        chunk.metadata = {
            "paper_name": paper_name,
            "page_number": chunk.metadata.get("page", 0) + 1,
            "chunk_index": index,
            "total_chunks": len(chunks),
            "total_pages": len(pages),
        }
    return chunks


def ingest_paper(pdf_path, paper_name, session_id=None):
    """Index a paper once, rolling back any partially inserted chunks on failure."""
    paper_name = paper_name.strip()
    if not paper_name:
        return {"success": False, "error": "Enter a paper name."}
    try:
        chunks = load_and_split_pdf(pdf_path, paper_name)
        if not chunks:
            return {"success": False, "error": "No extractable text. Use a text-based PDF or apply OCR first."}
        vectorstore = get_vectorstore(session_id)
        with _write_lock:
            if vectorstore.get(where={"paper_name": paper_name}, include=[])["ids"]:
                return {"success": False, "error": "A paper with this name already exists. Choose another name or remove the original."}
            ids = [str(uuid4()) for _ in chunks]
            try:
                vectorstore.add_documents(chunks, ids=ids)
            except Exception:
                inserted = vectorstore.get(ids=ids, include=[])["ids"]
                if inserted:
                    vectorstore.delete(ids=inserted)
                raise
        return {
            "success": True, "paper_name": paper_name,
            "chunks_stored": len(chunks), "pages": chunks[0].metadata["total_pages"],
        }
    except Exception:
        import logging
        logging.exception("PDF ingestion failed")
        return {"success": False, "error": "Could not index this PDF. Check that it is readable, unencrypted, and that the embedding model is available."}


def search_papers(query, top_k=5, session_id=None, paper_name=None):
    options = {"filter": {"paper_name": paper_name}} if paper_name else {}
    return get_vectorstore(session_id).similarity_search(query, k=top_k, **options)


def search_papers_with_scores(query, top_k=5, session_id=None):
    return get_vectorstore(session_id).similarity_search_with_score(query, k=top_k)


def get_all_papers(session_id=None):
    metadata = get_vectorstore(session_id).get(include=["metadatas"])["metadatas"] or []
    return sorted({item["paper_name"] for item in metadata if item and "paper_name" in item})


def delete_paper(paper_name, session_id=None):
    with _write_lock:
        vectorstore = get_vectorstore(session_id)
        ids = vectorstore.get(where={"paper_name": paper_name}, include=[])["ids"]
        if not ids:
            return False
        vectorstore.delete(ids=ids)
        return True
