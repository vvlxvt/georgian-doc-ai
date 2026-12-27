from collections.abc import Callable

from app.embeddings import EmbeddingService
from app.models import DocumentChunk
from app.vector_store import VectorStore


class ChunkIndexer:
    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: VectorStore,
    ):
        self.embedding_service = embedding_service
        self.vector_store = vector_store

    def index_chunks(
        self,
        chunks: list[DocumentChunk],
        progress_callback: Callable[[str, str], None] | None = None,
        *,
        document_id: str | None = None,
        prune_stale: bool = True,
    ) -> None:
        """Index new chunks, removing their vectors again if an upsert fails.

        Pass document_id for chunks that are not attached to a session yet.
        """
        if not chunks:
            return

        embeddings = self._embed(chunks, progress_callback)
        self._report_progress(progress_callback, "indexing", "processing")
        indexed_ids = set()

        try:
            for chunk, embedding in zip(chunks, embeddings):
                self._upsert(chunk, embedding, document_id)
                indexed_ids.add(chunk.id)

        except Exception:
            self.delete_vectors(indexed_ids)
            raise

        if prune_stale:
            self.vector_store.delete_by_page(
                page_id=chunks[0].page_id,
                exclude_ids=indexed_ids,
            )
        self._report_progress(progress_callback, "indexing", "completed")

    def refresh_chunks(self, chunks: list[DocumentChunk], document_id: str) -> None:
        """Overwrite vectors of stored chunks, keeping them if an upsert fails."""
        if not chunks:
            return

        for chunk, embedding in zip(chunks, self._embed(chunks)):
            self._upsert(chunk, embedding, document_id)

    def delete_vectors(self, vector_ids: set[str]) -> None:
        for vector_id in vector_ids:
            self.vector_store.delete(vector_id)

    def _embed(
        self,
        chunks: list[DocumentChunk],
        progress_callback: Callable[[str, str], None] | None = None,
    ) -> list[list[float]]:
        page_id = chunks[0].page_id

        if any(chunk.page_id != page_id for chunk in chunks):
            raise ValueError("All chunks must belong to the same page")

        self._report_progress(progress_callback, "embeddings", "processing")
        embeddings = self.embedding_service.embed_many([chunk.text for chunk in chunks])

        if len(embeddings) != len(chunks):
            raise ValueError("Number of embeddings does not match number of chunks")

        self._report_progress(progress_callback, "embeddings", "completed")
        return embeddings

    def _upsert(
        self,
        chunk: DocumentChunk,
        embedding: list[float],
        document_id: str | None,
    ) -> None:
        self.vector_store.upsert(
            vector_id=chunk.id,
            vector=embedding,
            payload={
                "document_id": document_id or chunk.page.document_id,
                "page_id": chunk.page_id,
                "page_number": chunk.page_number,
                "chunk_index": chunk.chunk_index,
                "text": chunk.text,
            },
        )

    @staticmethod
    def _report_progress(
        callback: Callable[[str, str], None] | None,
        step: str,
        status: str,
    ) -> None:
        if callback is not None:
            callback(step, status)
