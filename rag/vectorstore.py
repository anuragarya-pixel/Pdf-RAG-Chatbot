"""Step 2 of the pipeline: turn chunks into embeddings and store them in ChromaDB."""

import uuid
from typing import Optional

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from rag import config
from rag import sqlite_fix  # noqa: F401  (must run before chromadb is imported)
from langchain_chroma import Chroma


class LocalEmbeddings(Embeddings):
    """Small LangChain wrapper around FastEmbed.

    FastEmbed runs the embedding model on the CPU with ONNX, so it is free,
    needs no API key and avoids installing PyTorch (good for Streamlit Cloud).
    """

    def __init__(self, model_name: str = config.EMBEDDING_MODEL):
        from fastembed import TextEmbedding  # imported here so tests can skip it

        self.model_name = model_name
        self._model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed(text))).tolist()


def get_embeddings(model_name: str = config.EMBEDDING_MODEL) -> Embeddings:
    return LocalEmbeddings(model_name)


def build_vectorstore(
    chunks: list[Document],
    embeddings: Embeddings,
    collection_name: Optional[str] = None,
) -> Chroma:
    """Embed the chunks and store them in an in-memory Chroma collection.

    Each call gets its own collection, so different users of the deployed app
    never see each other's documents.
    """
    if not chunks:
        raise ValueError("No text found to index. Is the PDF a scanned image?")
    store = Chroma(
        collection_name=collection_name or f"pdfs-{uuid.uuid4().hex[:12]}",
        embedding_function=embeddings,
        collection_metadata={"hnsw:space": "cosine"},
    )
    store.add_documents(chunks)
    return store


def delete_vectorstore(store: Optional[Chroma]) -> None:
    """Free the memory used by a collection (called when the user resets)."""
    if store is not None:
        try:
            store.delete_collection()
        except Exception:
            pass
