from unittest.mock import Mock

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.chunking import TextChunker
from app.indexing import ChunkIndexer
from app.models import Base, Document, DocumentPage, PageStatus
from app.pdf import PDFPage
from app.pipeline import DocumentPipeline
from app.retrieval import Retriever
from app.text import TextNormalizer
from app.vector_store import VectorStore


class FakeEmbeddingService:
    def embed(self, text):
        return [1.0, 0.0, 0.0]

    def embed_many(self, texts):
        return [[1.0, 0.0, 0.0] for _ in texts]


class FakeVectorStore(VectorStore):
    def __init__(self):
        self.items = {}

    def upsert(self, vector_id, vector, payload):
        self.items[vector_id] = {"vector": vector, "payload": payload}

    def search(self, vector, limit=5, document_id=None):
        return [
            {"id": vector_id, "score": 1.0, "payload": item["payload"]}
            for vector_id, item in self.items.items()
            if document_id is None or item["payload"]["document_id"] == document_id
        ][:limit]

    def delete(self, vector_id):
        self.items.pop(vector_id, None)

    def delete_by_page(self, page_id, exclude_ids=None):
        exclude_ids = exclude_ids or set()
        self.items = {
            vector_id: item
            for vector_id, item in self.items.items()
            if item["payload"].get("page_id") != page_id or vector_id in exclude_ids
        }

    def delete_by_document(self, document_id):
        self.items = {
            vector_id: item
            for vector_id, item in self.items.items()
            if item["payload"].get("document_id") != document_id
        }


def create_pipeline(
    session,
    ocr_processor=None,
    chunk_indexer=None,
    progress_callback=None,
    page_progress_callback=None,
):
    if ocr_processor is None:
        ocr_processor = Mock()
    if chunk_indexer is None:
        chunk_indexer = Mock()

    return DocumentPipeline(
        session=session,
        ocr_processor=ocr_processor,
        text_normalizer=TextNormalizer(),
        text_chunker=TextChunker(
            max_length=500,
            overlap=50,
        ),
        chunk_indexer=chunk_indexer,
        progress_callback=progress_callback,
        page_progress_callback=page_progress_callback,
    )


def create_document(session):
    document = Document(
        filename="test.pdf",
        file_hash="a" * 64,
    )

    session.add(document)
    session.commit()

    return document


def create_page(
    page_number=1,
    text="This is a sufficiently long native text for testing.",
):
    return PDFPage(
        page_number=page_number,
        text=text,
        content_hash="",
    )


def get_document_page(session, document, page_number=1):
    return (
        session.query(DocumentPage)
        .filter_by(
            document_id=document.id,
            page_number=page_number,
        )
        .first()
    )


def test_process_native_text(session):
    document = create_document(session)
    pipeline = create_pipeline(session)

    page = create_page()

    reader = Mock()

    pipeline._process_page(
        document=document,
        page=page,
        reader=reader,
    )

    saved_page = get_document_page(
        session=session,
        document=document,
    )

    assert saved_page is not None
    assert saved_page.status == PageStatus.PARSED
    assert saved_page.extraction_method == "native"
    assert saved_page.text == page.text
    assert saved_page.content_hash == pipeline._hash_text(page.text)

    reader.render_page.assert_not_called()


def test_process_reports_page_count_before_and_after_each_page(
    session,
    monkeypatch,
    tmp_path,
):
    page_counts = []
    document_path = tmp_path / "counted.pdf"
    document_path.write_bytes(b"PDF fixture")

    class FakeReader:
        def __init__(self, path, progress_callback=None):
            pass

        def pages(self):
            for page_number in (1, 2, 3):
                yield PDFPage(
                    page_number=page_number,
                    text=f"Sufficient native text for page {page_number}.",
                    content_hash=f"{page_number:064d}",
                    total_pages=3,
                )

        def render_page(self, page_number):
            raise AssertionError("Native text pages should not need rendering")

    monkeypatch.setattr("app.pipeline.PDFReader", FakeReader)
    pipeline = create_pipeline(
        session,
        chunk_indexer=Mock(),
        page_progress_callback=lambda remaining, total: page_counts.append(
            (remaining, total)
        ),
    )

    pipeline.process(str(document_path))

    assert page_counts == [(3, 3), (2, 3), (1, 3), (0, 3)]


def test_process_page_indexes_chunks_and_makes_them_retrievable(session):
    vector_store = FakeVectorStore()
    embedding_service = FakeEmbeddingService()
    pipeline = create_pipeline(
        session,
        chunk_indexer=ChunkIndexer(embedding_service, vector_store),
    )
    document = create_document(session)

    pipeline._process_page(document, create_page(), Mock())

    results = Retriever(embedding_service, vector_store).search(
        query="Что говорится в документе?",
        document_id=document.id,
    )

    assert len(results) == 1
    assert results[0].payload["page_number"] == 1
    assert results[0].payload["text"] == (
        "This is a sufficiently long native text for testing."
    )


def test_reprocessing_page_replaces_old_database_chunks_and_vectors(session):
    vector_store = FakeVectorStore()
    pipeline = create_pipeline(
        session,
        chunk_indexer=ChunkIndexer(FakeEmbeddingService(), vector_store),
    )
    document = create_document(session)

    pipeline._process_page(
        document,
        create_page(text="First sufficiently long native text for testing."),
        Mock(),
    )
    original_vector_ids = set(vector_store.items)

    pipeline._process_page(
        document,
        create_page(text="Second sufficiently long native text for testing."),
        Mock(),
    )

    page = get_document_page(session, document)
    assert [chunk.text for chunk in page.chunks] == [
        "Second sufficiently long native text for testing."
    ]
    assert not original_vector_ids & set(vector_store.items)
    assert [item["payload"]["text"] for item in vector_store.items.values()] == [
        "Second sufficiently long native text for testing."
    ]


def test_indexing_failure_rolls_back_new_page_and_leaves_no_vectors(session):
    events = []
    chunk_indexer = Mock()
    chunk_indexer.index_chunks.side_effect = RuntimeError("Qdrant is unavailable")
    pipeline = create_pipeline(
        session,
        chunk_indexer=chunk_indexer,
        progress_callback=lambda step, status: events.append((step, status)),
    )
    document = create_document(session)

    with pytest.raises(RuntimeError, match="Qdrant is unavailable"):
        pipeline._process_page(document, create_page(), Mock())

    assert get_document_page(session, document) is None
    assert events == []


def test_reindexing_failure_keeps_previous_chunks_and_vectors(session):
    vector_store = FakeVectorStore()
    pipeline = create_pipeline(
        session,
        chunk_indexer=ChunkIndexer(FakeEmbeddingService(), vector_store),
    )
    document = create_document(session)
    original_text = "First sufficiently long native text for testing."
    pipeline._process_page(document, create_page(text=original_text), Mock())
    original_vector_ids = set(vector_store.items)

    failed_indexer = Mock()
    failed_indexer.index_chunks.side_effect = RuntimeError("Qdrant is unavailable")
    pipeline.chunk_indexer = failed_indexer

    with pytest.raises(RuntimeError, match="Qdrant is unavailable"):
        pipeline._process_page(
            document,
            create_page(text="Second sufficiently long native text for testing."),
            Mock(),
        )

    page = get_document_page(session, document)
    assert [chunk.text for chunk in page.chunks] == [original_text]
    assert set(vector_store.items) == original_vector_ids


def test_database_failure_removes_new_vectors_and_keeps_previous(session, monkeypatch):
    vector_store = FakeVectorStore()
    pipeline = create_pipeline(
        session,
        chunk_indexer=ChunkIndexer(FakeEmbeddingService(), vector_store),
    )
    document = create_document(session)
    original_text = "First sufficiently long native text for testing."
    pipeline._process_page(document, create_page(text=original_text), Mock())
    original_items = dict(vector_store.items)

    with monkeypatch.context() as patch:
        patch.setattr(session, "commit", Mock(side_effect=RuntimeError("disk full")))
        with pytest.raises(RuntimeError, match="disk full"):
            pipeline._process_page(
                document,
                create_page(text="Second sufficiently long native text for testing."),
                Mock(),
            )

    page = get_document_page(session, document)
    assert page.text == original_text
    assert [chunk.text for chunk in page.chunks] == [original_text]
    assert vector_store.items == original_items


@pytest.mark.parametrize("reprocess", [False, True])
def test_database_accepts_other_writers_during_indexing(tmp_path, reprocess):
    engine = create_engine(
        f"sqlite:///{(tmp_path / 'app.db').as_posix()}",
        connect_args={"timeout": 0},
    )
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine)
    vector_store = FakeVectorStore()
    writes = []

    def write_from_another_session():
        with session_factory() as other:
            other.add(Document(filename="other.pdf", file_hash=str(len(writes))))
            other.commit()
        writes.append(True)

    class WritingEmbeddingService(FakeEmbeddingService):
        def embed_many(self, texts):
            write_from_another_session()
            return super().embed_many(texts)

    original_upsert = vector_store.upsert
    original_delete = vector_store.delete

    def upsert(**kwargs):
        write_from_another_session()
        original_upsert(**kwargs)

    def delete(vector_id):
        write_from_another_session()
        original_delete(vector_id)

    vector_store.upsert = upsert
    vector_store.delete = delete

    try:
        with session_factory() as session:
            pipeline = create_pipeline(
                session,
                chunk_indexer=ChunkIndexer(WritingEmbeddingService(), vector_store),
            )
            document = create_document(session)
            pipeline._process_page(document, create_page(), Mock())
            if reprocess:
                pipeline._process_page(
                    document,
                    create_page(text="Changed and sufficiently long native text."),
                    Mock(),
                )
            page = get_document_page(session, document)
            assert {chunk.id for chunk in page.chunks} == set(vector_store.items)
    finally:
        engine.dispose()

    assert len(writes) == (5 if reprocess else 2)


def test_process_page_with_ocr(session):
    document = create_document(session)

    ocr_processor = Mock()
    ocr_processor.recognize.return_value = "Georgian OCR text with enough content."

    pipeline = create_pipeline(
        session=session,
        ocr_processor=ocr_processor,
    )

    page = create_page(
        text="",
    )

    image_bytes = b"test image bytes"

    reader = Mock()
    reader.render_page.return_value = image_bytes

    pipeline._process_page(
        document=document,
        page=page,
        reader=reader,
    )

    saved_page = get_document_page(
        session=session,
        document=document,
    )

    assert saved_page is not None
    assert saved_page.status == PageStatus.OCR
    assert saved_page.extraction_method == "tesseract"
    assert saved_page.text == ("Georgian OCR text with enough content.")
    assert saved_page.content_hash == pipeline._hash_bytes(
        image_bytes,
    )

    reader.render_page.assert_called_once_with(
        page.page_number,
    )

    ocr_processor.recognize.assert_called_once()


def test_process_page_reports_ocr_and_sqlite_stage_changes(session):
    events = []
    ocr_processor = Mock()
    ocr_processor.recognize.return_value = "Recognized text with enough content."

    class ProgressIndexer:
        def delete_vectors(self, vector_ids):
            assert vector_ids == set()

        def index_chunks(self, chunks, progress_callback=None, **kwargs):
            progress_callback("embeddings", "processing")
            progress_callback("embeddings", "completed")
            progress_callback("indexing", "processing")
            progress_callback("indexing", "completed")

    pipeline = create_pipeline(
        session,
        ocr_processor=ocr_processor,
        chunk_indexer=ProgressIndexer(),
        progress_callback=lambda step, status: events.append((step, status)),
    )
    pipeline._process_page(
        create_document(session),
        create_page(text=""),
        Mock(render_page=Mock(return_value=b"page image")),
    )

    assert events == [
        ("ocr", "processing"),
        ("ocr", "completed"),
        ("embeddings", "processing"),
        ("embeddings", "completed"),
        ("indexing", "processing"),
        ("indexing", "completed"),
        ("storage", "processing"),
        ("storage", "completed"),
    ]


def test_process_page_does_not_report_ocr_for_native_text(session):
    events = []
    ocr_processor = Mock()

    pipeline = create_pipeline(
        session,
        ocr_processor=ocr_processor,
        chunk_indexer=Mock(),
        progress_callback=lambda step, status: events.append((step, status)),
    )
    pipeline._process_page(create_document(session), create_page(), Mock())

    assert ("ocr", "processing") not in events
    ocr_processor.recognize.assert_not_called()


def test_process_page_when_ocr_fails(session):
    document = create_document(session)

    ocr_processor = Mock()
    ocr_processor.recognize.side_effect = RuntimeError(
        "Tesseract failed",
    )

    pipeline = create_pipeline(
        session=session,
        ocr_processor=ocr_processor,
    )

    page = create_page(
        text="",
    )

    image_bytes = b"test image bytes"

    reader = Mock()
    reader.render_page.return_value = image_bytes

    pipeline._process_page(
        document=document,
        page=page,
        reader=reader,
    )

    saved_page = get_document_page(
        session=session,
        document=document,
    )

    assert saved_page is not None
    assert saved_page.status == PageStatus.OCR_FAILED
    assert saved_page.extraction_method == "tesseract"
    assert saved_page.error == "OCR failed: Tesseract failed"
    assert saved_page.content_hash == pipeline._hash_bytes(
        image_bytes,
    )


def test_ocr_failure_reports_nonterminal_failed_stage(session):
    events = []
    ocr_processor = Mock()
    ocr_processor.recognize.side_effect = RuntimeError("Tesseract failed")
    pipeline = create_pipeline(
        session,
        ocr_processor=ocr_processor,
        progress_callback=lambda step, status: events.append((step, status)),
    )

    pipeline._process_page(
        create_document(session),
        create_page(text=""),
        Mock(render_page=Mock(return_value=b"page image")),
    )

    assert events == [("ocr", "processing"), ("ocr", "failed")]


def test_process_page_skips_already_processed_native_page(session):
    document = create_document(session)

    pipeline = create_pipeline(session)

    page = create_page()

    reader = Mock()

    pipeline._process_page(
        document=document,
        page=page,
        reader=reader,
    )

    reader.reset_mock()

    pipeline._process_page(
        document=document,
        page=page,
        reader=reader,
    )

    saved_page = get_document_page(
        session=session,
        document=document,
    )

    assert saved_page.status == PageStatus.PARSED
    assert saved_page.text == page.text

    reader.render_page.assert_not_called()


def test_native_page_with_different_text_is_reprocessed(session):
    document = create_document(session)

    pipeline = create_pipeline(session)

    first_page = create_page(
        text="First sufficiently long native text for testing.",
    )

    reader = Mock()

    pipeline._process_page(
        document=document,
        page=first_page,
        reader=reader,
    )

    saved_page = get_document_page(
        session=session,
        document=document,
    )

    first_hash = saved_page.content_hash

    second_page = create_page(
        text="Second sufficiently long native text for testing.",
    )

    pipeline._process_page(
        document=document,
        page=second_page,
        reader=reader,
    )

    saved_page = get_document_page(
        session=session,
        document=document,
    )

    assert saved_page.status == PageStatus.PARSED
    assert saved_page.text == second_page.text
    assert saved_page.content_hash != first_hash


def test_same_native_text_produces_same_hash(session):
    pipeline = create_pipeline(session)

    text = "Some sufficiently long text for hashing."

    first_hash = pipeline._hash_text(text)
    second_hash = pipeline._hash_text(text)

    assert first_hash == second_hash


def test_different_native_text_produces_different_hash(session):
    pipeline = create_pipeline(session)

    first_hash = pipeline._hash_text(
        "First sufficiently long text.",
    )

    second_hash = pipeline._hash_text(
        "Second sufficiently long text.",
    )

    assert first_hash != second_hash


def test_different_ocr_images_produce_different_hashes(session):
    pipeline = create_pipeline(session)

    first_hash = pipeline._hash_bytes(
        b"first image bytes",
    )

    second_hash = pipeline._hash_bytes(
        b"second image bytes",
    )

    assert first_hash != second_hash


def test_process_page_skips_already_processed_ocr_page(session):
    ocr_processor = Mock()
    ocr_processor.recognize.return_value = (
        "Georgian OCR text that is long enough for processing."
    )

    pipeline = create_pipeline(
        session=session,
        ocr_processor=ocr_processor,
    )

    document = create_document(session)

    page = create_page(
        page_number=1,
        text="",
    )

    reader = Mock()
    image_bytes = b"same image bytes"

    reader.render_page.return_value = image_bytes

    # First processing
    pipeline._process_page(
        document=document,
        page=page,
        reader=reader,
    )

    ocr_processor.recognize.assert_called_once()

    ocr_processor.reset_mock()

    # Second processing of the same page
    page = create_page(
        page_number=1,
        text="",
    )

    pipeline._process_page(
        document=document,
        page=page,
        reader=reader,
    )

    # OCR must not run again
    ocr_processor.recognize.assert_not_called()


def test_ocr_page_with_different_image_is_reprocessed(session):
    ocr_processor = Mock()
    ocr_processor.recognize.return_value = (
        "Georgian OCR text that is long enough for processing."
    )

    pipeline = create_pipeline(
        session=session,
        ocr_processor=ocr_processor,
    )

    document = create_document(session)

    reader = Mock()
    reader.render_page.return_value = b"first image"

    page = create_page(
        page_number=1,
        text="",
    )

    # First processing
    pipeline._process_page(
        document=document,
        page=page,
        reader=reader,
    )

    assert ocr_processor.recognize.call_count == 1

    # The page image has changed
    reader.render_page.return_value = b"different image"

    page = create_page(
        page_number=1,
        text="",
    )

    # Second processing
    pipeline._process_page(
        document=document,
        page=page,
        reader=reader,
    )

    # OCR must run again
    assert ocr_processor.recognize.call_count == 2


@pytest.mark.parametrize("native_text", [" \n" * 30, "Page 1" + " " * 30])
def test_whitespace_padded_native_text_falls_back_to_ocr(session, native_text):
    document = create_document(session)
    ocr_processor = Mock()
    ocr_processor.recognize.return_value = "Recognized page text"
    pipeline = create_pipeline(session, ocr_processor=ocr_processor)
    reader = Mock()
    reader.render_page.return_value = b"image"

    pipeline._process_page(
        document=document,
        page=create_page(text=native_text),
        reader=reader,
    )

    saved_page = get_document_page(session=session, document=document)
    assert saved_page.status == PageStatus.OCR
    assert saved_page.text == "Recognized page text"
