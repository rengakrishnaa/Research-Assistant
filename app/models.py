"""Model configuration and lazy embedding initialization."""
import os
from functools import lru_cache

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


@lru_cache(maxsize=1)
def get_embeddings():
    """Share one CPU embedding model across requests."""
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ),
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
