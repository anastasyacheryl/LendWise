"""Chroma vector store and the retriever used by /ask and by the agent."""
from dataclasses import asdict, dataclass
from typing import Protocol

import chromadb
from chromadb.config import Settings as ChromaSettings
from chromadb.errors import NotFoundError

from .config import RagSettings
from .documents import Chunk

# The section has a different number in each document.
EFFECTIVE_DATE_SECTIONS = [f"{number} Effective date" for number in range(1, 10)]


class IndexNotReadyError(RuntimeError):
    """The vector index is missing or was built with another embedding model."""


class Embedder(Protocol):
    def embed_documents(self, items: list[tuple[str, str]]) -> list[list[float]]: ...
    def embed_query(self, question: str) -> list[float]: ...


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    similarity: float


def _client(settings: RagSettings):
    return chromadb.PersistentClient(path=str(settings.index_dir), settings=ChromaSettings(anonymized_telemetry=False))


def build_index(chunks: list[Chunk], settings: RagSettings, embedder: Embedder) -> int:
    """Embed the chunks and replace the stored collection."""
    vectors = embedder.embed_documents([(f"{c.document} - {c.section}", c.text) for c in chunks])
    settings.index_dir.mkdir(parents=True, exist_ok=True)
    client = _client(settings)
    try:
        client.delete_collection(settings.collection)
    except NotFoundError:
        pass
    collection = client.create_collection(
        settings.collection, embedding_function=None,
        metadata={"hnsw:space": "cosine", "embedding_model": settings.embedding_model},
    )
    collection.add(
        ids=[c.id for c in chunks], embeddings=vectors, documents=[c.text for c in chunks],
        metadatas=[{k: v for k, v in asdict(c).items() if k not in ("id", "text")} for c in chunks],
    )
    return collection.count()


class Retriever:
    def __init__(self, settings: RagSettings, embedder: Embedder):
        self.settings = settings
        self._embedder = embedder
        if not settings.index_dir.exists():
            raise IndexNotReadyError("Policy index not found. Run: python -m app.rag.build_index")
        try:
            self._collection = _client(settings).get_collection(settings.collection, embedding_function=None)
        except NotFoundError as error:
            raise IndexNotReadyError("Policy index not found. Run: python -m app.rag.build_index") from error
        built_with = (self._collection.metadata or {}).get("embedding_model")
        if built_with != settings.embedding_model:
            raise IndexNotReadyError(f"Index was built with {built_with}, not {settings.embedding_model}. Rebuild it.")

    def retrieve(self, question: str, k: int | None = None) -> list[RetrievedChunk]:
        """Return the k most similar policy chunks, best first, then the effective dates of their documents."""
        vector = self._embedder.embed_query(question)
        hits = self._query(vector, k or self.settings.top_k)
        if self.settings.include_effective_dates and hits:
            documents = sorted({hit.chunk.document for hit in hits})
            found = {hit.chunk.id for hit in hits}
            dates = self._query(vector, len(documents), {"$and": [
                {"document": {"$in": documents}}, {"section": {"$in": EFFECTIVE_DATE_SECTIONS}}]})
            hits += [hit for hit in dates if hit.chunk.id not in found]
        return hits

    def _query(self, vector: list[float], n: int, where: dict | None = None) -> list[RetrievedChunk]:
        result = self._collection.query(
            query_embeddings=[vector], n_results=n, where=where, include=["documents", "metadatas", "distances"])
        return [
            RetrievedChunk(Chunk(id=chunk_id, text=text, **metadata), similarity=round(1 - distance, 4))
            for chunk_id, text, metadata, distance in zip(
                result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0])
        ]
