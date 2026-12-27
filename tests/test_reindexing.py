from uuid import uuid4

import pytest
from qdrant_client import QdrantClient

from app.embeddings import EmbeddingService
from app.indexing import ChunkIndexer
from app.models import Document, DocumentChunk, DocumentPage, PageStatus
from app.qdrant_store import QdrantVectorStore
from app.reindexing import DocumentReindexer


class FakeEmbeddingService(EmbeddingService):
    def embed(self, text):
        return [1.0, 0.0, 0.0]

    def embed_many(self, texts):
        return [self.embed(text) for text in texts]


@pytest.fixture
def store():
    return QdrantVectorStore(QdrantClient(":memory:"), "test_chunks", 3)


@pytest.fixture
def document(session):
    document = Document(filename="test.pdf", file_hash="hash")
    document.pages = [
        DocumentPage(
            page_number=number,
            content_hash=str(number),
            status=PageStatus.PARSED,
            chunks=[
                DocumentChunk(
                    page_number=number, chunk_index=index, text=f"text {index}"
                )
                for index in range(2)
            ],
        )
        for number in (1, 2)
    ]
    document.pages.append(
        DocumentPage(page_number=3, content_hash="3", status=PageStatus.OCR_FAILED)
    )
    session.add(document)
    session.commit()
    return document


def stored_ids(store):
    return {result["id"] for result in store.search([1.0, 0.0, 0.0], limit=100)}


def chunk_ids(document):
    return {chunk.id for page in document.pages for chunk in page.chunks}


def test_reindex_restores_missing_vectors_and_removes_orphans(session, store, document):
    orphan_id, other_id = str(uuid4()), str(uuid4())
    store.upsert(
        orphan_id, [1.0, 0.0, 0.0], {"document_id": document.id, "page_id": "gone"}
    )
    store.upsert(other_id, [1.0, 0.0, 0.0], {"document_id": "other"})
    reindexer = DocumentReindexer(session, ChunkIndexer(FakeEmbeddingService(), store))

    assert reindexer.reindex(document) == 4
    assert reindexer.reindex(document) == 4

    assert stored_ids(store) == chunk_ids(document) | {other_id}
    payloads = [
        result["payload"]
        for result in store.search([1.0, 0.0, 0.0], limit=10, document_id=document.id)
    ]
    assert {payload["page_number"] for payload in payloads} == {1, 2}
    assert {payload["page_id"] for payload in payloads} == {
        page.id for page in document.pages if page.chunks
    }


def test_reindex_failure_keeps_existing_vectors(session, store, document, monkeypatch):
    reindexer = DocumentReindexer(session, ChunkIndexer(FakeEmbeddingService(), store))
    reindexer.reindex(document)
    original_upsert = store.upsert
    calls = []

    def failing_upsert(**kwargs):
        calls.append(kwargs)
        if len(calls) == 2:
            raise RuntimeError("Qdrant is unavailable")
        original_upsert(**kwargs)

    monkeypatch.setattr(store, "upsert", failing_upsert)

    with pytest.raises(RuntimeError, match="Qdrant is unavailable"):
        reindexer.reindex(document)

    assert stored_ids(store) == chunk_ids(document)
