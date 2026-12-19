"""Model configuration and lazy embedding initialization."""
import os
from functools import lru_cache
from threading import Lock

from dotenv import load_dotenv

load_dotenv()


class ModelConfigurationError(ValueError):
    pass


def get_llm(use_local: bool = True):
    """Select the requested provider. Cloud requests require explicit selection."""
    if use_local:
        from langchain_ollama import OllamaLLM

        return OllamaLLM(
            model=os.getenv("OLLAMA_MODEL", "llama3.2:3b"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            temperature=0.1,
        )

    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise ModelConfigurationError("Set GROQ_API_KEY to use the Groq provider.")

    from langchain_groq import ChatGroq
    from langchain_core.output_parsers import StrOutputParser

    return ChatGroq(
        model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
        groq_api_key=key,
        temperature=0.1,
        max_tokens=2048,
        timeout=60,
        max_retries=2,
    ) | StrOutputParser()


_embedding_lock = Lock()


class MiniLMEmbeddings:
    """Adapt Chroma's CPU ONNX encoder to the LangChain interface."""

    def __init__(self):
        from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

        self.encoder = ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])

    def embed_documents(self, texts):
        with _embedding_lock:
            return [vector.tolist() for vector in self.encoder(texts)]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


@lru_cache(maxsize=1)
def get_embeddings():
    """Use the lightweight CPU encoder unless a custom model is configured."""
    if os.getenv("EMBEDDING_BACKEND") != "huggingface" and not os.getenv("EMBEDDING_MODEL"):
        return MiniLMEmbeddings()

    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ),
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
