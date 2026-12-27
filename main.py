import argparse
from pathlib import Path

from sqlalchemy import select

from app.config import settings
from app.database import SessionLocal
from app.dependencies import create_document_pipeline, create_document_reindexer
from app.models import Document
from app.preflight import (
    PreflightError,
    validate_qdrant,
    validate_runtime,
    validate_schema,
)


def run_preflight() -> int:
    try:
        validate_runtime(settings)
    except PreflightError as exc:
        print(f"Preflight failed: {exc}")
        return 1

    print("Preflight passed.")
    return 0


def run_index(path: str) -> int:
    pdf_path = Path(path)

    if not pdf_path.is_file():
        print(f"Preflight failed: '{path}' is not a readable file")
        return 1

    try:
        validate_runtime(settings)
    except PreflightError as exc:
        print(f"Preflight failed: {exc}")
        return 1

    try:
        with SessionLocal() as session:
            document_id = create_document_pipeline(session).process(str(pdf_path))
    except Exception as exc:
        print(f"Indexing failed for '{pdf_path.name}': {exc}")
        return 1

    print(f"Indexed '{pdf_path.name}' as document {document_id}.")
    return 0


def run_reindex(document_id: str | None = None) -> int:
    """Rebuild vectors from SQLite; neither OCR nor the LLM provider is needed."""
    try:
        validate_schema(settings)
        validate_qdrant(settings)
    except PreflightError as exc:
        print(f"Preflight failed: {exc}")
        return 1

    current = "document list"
    try:
        with SessionLocal() as session:
            query = select(Document).order_by(Document.created_at, Document.id)
            if document_id is not None:
                query = query.where(Document.id == document_id)
            documents = session.scalars(query).all()

            if not documents:
                if document_id is not None:
                    print(f"Document '{document_id}' was not found")
                    return 1
                print("No documents to reindex.")
                return 0

            reindexer = create_document_reindexer(session)
            for position, document in enumerate(documents, start=1):
                current = f"{document.filename} ({document.id})"
                count = reindexer.reindex(document)
                print(f"[{position}/{len(documents)}] {current}: {count} vectors")
    except Exception as exc:
        print(f"Reindexing failed for {current}: {exc}")
        return 1

    print(f"Reindexed documents: {len(documents)}.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Georgian document RAG utilities")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("preflight", help="validate all runtime dependencies")

    index_parser = subparsers.add_parser(
        "index",
        help="ingest a PDF into SQLite and Qdrant",
    )
    index_parser.add_argument("path", help="path to the PDF file to index")

    reindex_parser = subparsers.add_parser(
        "reindex",
        help="rebuild Qdrant vectors from chunks stored in SQLite",
    )
    reindex_parser.add_argument(
        "--document-id",
        help="rebuild a single document instead of all documents",
    )

    args = parser.parse_args()

    if args.command == "preflight":
        return run_preflight()

    if args.command == "reindex":
        return run_reindex(args.document_id)

    return run_index(args.path)


if __name__ == "__main__":
    raise SystemExit(main())
