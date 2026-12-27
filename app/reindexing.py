from sqlalchemy import select
from sqlalchemy.orm import Session

from app.indexing import ChunkIndexer
from app.models import Document, DocumentChunk, DocumentPage
from app.repositories import DocumentChunkRepository


class DocumentReindexer:
    """Rebuilds document vectors from the chunks already stored in SQLite."""

    def __init__(self, session: Session, chunk_indexer: ChunkIndexer):
        self.session = session
        self.chunk_indexer = chunk_indexer
        self.chunk_repository = DocumentChunkRepository(session)

    def reindex(self, document: Document) -> int:
        page_ids = self.session.scalars(
            select(DocumentPage.id)
            .where(DocumentPage.document_id == document.id)
            .order_by(DocumentPage.page_number)
        ).all()

        for page_id in page_ids:
            self.chunk_indexer.refresh_chunks(
                self.chunk_repository.get_by_page(page_id),
                document_id=document.id,
            )

        # Prune only after every current vector was written successfully.
        chunk_ids = set(
            self.session.scalars(
                select(DocumentChunk.id)
                .join(DocumentPage, DocumentChunk.page_id == DocumentPage.id)
                .where(DocumentPage.document_id == document.id)
            )
        )
        self.chunk_indexer.vector_store.delete_by_document(
            document.id,
            exclude_ids=chunk_ids,
        )
        return len(chunk_ids)
