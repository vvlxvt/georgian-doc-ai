import hashlib
import tempfile
from collections.abc import Callable
from pathlib import Path
from uuid import uuid4

from app.config import settings
from app.models import Document, DocumentChunk, DocumentPage, PageStatus
from app.pdf import PDFPage, PDFReader
from app.repositories import DocumentChunkRepository

MIN_TEXT_LENGTH = settings.min_text_length


class DocumentPipeline:
    def __init__(
        self,
        session,
        ocr_processor,
        text_normalizer,
        text_chunker,
        chunk_indexer,
        min_text_length: int = MIN_TEXT_LENGTH,
        progress_callback: Callable[[str, str], None] | None = None,
        page_progress_callback: Callable[[int, int], None] | None = None,
    ):
        self.session = session
        self.ocr_processor = ocr_processor
        self.text_normalizer = text_normalizer
        self.text_chunker = text_chunker
        self.chunk_repository = DocumentChunkRepository(session)
        self.chunk_indexer = chunk_indexer
        self.min_text_length = min_text_length
        self.progress_callback = progress_callback
        self.page_progress_callback = page_progress_callback

    def _get_page(
        self,
        document: Document,
        page_number: int,
    ) -> DocumentPage | None:
        return (
            self.session.query(DocumentPage)
            .filter_by(
                document_id=document.id,
                page_number=page_number,
            )
            .first()
        )

    def _is_already_processed(
        self,
        existing_page: DocumentPage | None,
        page: PDFPage,
    ) -> bool:
        return (
            existing_page is not None
            and existing_page.content_hash == page.content_hash
            and existing_page.status
            in (
                PageStatus.PARSED,
                PageStatus.OCR,
            )
        )

    def process(self, path: str) -> str:
        path = Path(path)
        file_hash = self._hash_file(path)

        document = self.session.query(Document).filter_by(file_hash=file_hash).first()

        if not document:
            document = Document(
                filename=path.name,
                file_hash=file_hash,
            )
            self.session.add(document)
            self.session.commit()

        reader = PDFReader(
            str(path),
            progress_callback=self.progress_callback,
        )

        page_count_reported = False
        for page in reader.pages():
            if self.page_progress_callback is not None and not page_count_reported:
                self.page_progress_callback(page.total_pages, page.total_pages)
                page_count_reported = True
            self._process_page(
                document=document,
                page=page,
                reader=reader,
            )
            if self.page_progress_callback is not None:
                self.page_progress_callback(
                    page.total_pages - page.page_number,
                    page.total_pages,
                )

        return document.id

    def _save_page_text(
        self,
        document: Document,
        page: PDFPage,
        text: str,
        status: PageStatus,
        extraction_method: str,
    ) -> None:
        text = self.text_normalizer.normalize(text)

        if not text:
            return

        existing_page = self._get_page(document, page.page_number)
        page_id = existing_page.id if existing_page else str(uuid4())
        chunks = [
            DocumentChunk(
                id=str(uuid4()),
                page_id=page_id,
                page_number=page.page_number,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
            )
            for chunk in self.text_chunker.chunk(
                text=text,
                page_number=page.page_number,
            )
        ]
        new_ids = {chunk.id for chunk in chunks}

        # Embedding and Qdrant calls are slow, so they must finish before the
        # first SQLite write: an open write transaction blocks every other writer.
        self.chunk_indexer.index_chunks(
            chunks,
            progress_callback=self.progress_callback,
            document_id=document.id,
            prune_stale=False,
        )

        self._report_progress("storage", "processing")
        try:
            db_page = existing_page or DocumentPage(
                id=page_id,
                document_id=document.id,
                page_number=page.page_number,
            )
            db_page.content_hash = page.content_hash
            db_page.status = status
            db_page.extraction_method = extraction_method
            db_page.text = text
            db_page.error = None
            self.session.add(db_page)
            self.session.flush()

            previous_ids = {
                chunk.id for chunk in self.chunk_repository.get_by_page(page_id)
            }
            self.session.add_all(chunks)
            self.chunk_repository.delete_by_ids(previous_ids)
            self.session.commit()
        except Exception:
            self.session.rollback()
            self._report_progress("storage", "failed")
            self.chunk_indexer.delete_vectors(new_ids)
            raise

        self.chunk_indexer.delete_vectors(previous_ids)
        self._report_progress("storage", "completed")

        print(f"Page {page.page_number}: " f"{extraction_method}, {len(chunks)} chunks")

    def _get_or_create_page(
        self,
        document: Document,
        page: PDFPage,
    ) -> DocumentPage:
        db_page = self._get_page(
            document=document,
            page_number=page.page_number,
        )

        if db_page:
            return db_page

        db_page = DocumentPage(
            document_id=document.id,
            page_number=page.page_number,
            content_hash=page.content_hash,
        )

        self.session.add(db_page)

        return db_page

    def _process_page(
        self,
        document: Document,
        page: PDFPage,
        reader: PDFReader,
    ) -> None:
        existing_page = self._get_page(
            document=document,
            page_number=page.page_number,
        )

        native_text = self.text_normalizer.normalize(page.text)

        if native_text and len(native_text) >= self.min_text_length:
            page.content_hash = self._hash_text(page.text)

            if self._is_already_processed(
                existing_page=existing_page,
                page=page,
            ):
                print(f"Page {page.page_number}: " "skipped (already processed)")
                return

            self._save_page_text(
                document=document,
                page=page,
                text=page.text,
                status=PageStatus.PARSED,
                extraction_method="native",
            )
            return

        print(f"Page {page.page_number}: OCR required")

        try:
            image_bytes = reader.render_page(page.page_number)
            page.content_hash = self._hash_bytes(image_bytes)

            if self._is_already_processed(
                existing_page=existing_page,
                page=page,
            ):
                print(f"Page {page.page_number}: " "skipped (already processed)")
                return

        except Exception as exc:
            self._save_ocr_failure(
                document=document,
                page=page,
                error=f"Page rendering failed: {exc}",
            )
            return

        text = self._run_ocr(
            document=document,
            page=page,
            image_bytes=image_bytes,
        )

        if text is None:
            return

        self._save_page_text(
            document=document,
            page=page,
            text=text,
            status=PageStatus.OCR,
            extraction_method="tesseract",
        )

    def _run_ocr(
        self,
        document: Document,
        page: PDFPage,
        image_bytes: bytes,
    ) -> str | None:
        self._report_progress("ocr", "processing")
        try:
            with tempfile.TemporaryDirectory() as temp_dir:
                temp_path = Path(temp_dir) / "page.png"
                temp_path.write_bytes(image_bytes)

                text = self.ocr_processor.recognize(
                    str(temp_path),
                )

        except Exception as exc:
            self._save_ocr_failure(
                document=document,
                page=page,
                error=f"OCR failed: {exc}",
            )
            self._report_progress("ocr", "failed")
            return None

        if not text.strip():
            self._save_ocr_failure(
                document=document,
                page=page,
                error="OCR returned empty text",
            )
            self._report_progress("ocr", "failed")
            return None

        self._report_progress("ocr", "completed")
        return text

    def _save_ocr_failure(
        self,
        document: Document,
        page: PDFPage,
        error: str,
    ) -> None:
        db_page = self._get_or_create_page(
            document=document,
            page=page,
        )

        db_page.content_hash = page.content_hash
        db_page.status = PageStatus.OCR_FAILED
        db_page.extraction_method = "tesseract"
        db_page.error = error

        self.session.commit()

        print(f"Page {page.page_number}: {error}")

    def _hash_text(self, text: str) -> str:
        normalized_text = self.text_normalizer.normalize(text)
        return self._hash_bytes(normalized_text.encode("utf-8"))

    def _report_progress(self, step: str, status: str) -> None:
        if self.progress_callback is not None:
            self.progress_callback(step, status)

    @staticmethod
    def _hash_bytes(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    @staticmethod
    def _hash_file(path: Path) -> str:
        hasher = hashlib.sha256()

        with path.open("rb") as file:
            while chunk := file.read(1024 * 1024):
                hasher.update(chunk)

        return hasher.hexdigest()
