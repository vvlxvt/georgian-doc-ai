from collections.abc import Sequence
from dataclasses import dataclass

from app.retrieval import SearchResult


@dataclass(frozen=True)
class SourceRecord:
    source_id: str
    chunk_id: str
    document_id: str
    page_number: int
    text: str
    # Position among the searched documents; None when only one is searched.
    document_number: int | None = None

    @property
    def citation(self) -> str:
        if self.document_number is None:
            return f"[стр. {self.page_number}]"
        return f"[док. {self.document_number}, стр. {self.page_number}]"


@dataclass(frozen=True)
class BuiltContext:
    sources: tuple[SourceRecord, ...]
    text: str


class ContextBuilder:
    def build(self, results: list[SearchResult]) -> str:
        return self.build_context(results).text

    def build_context(
        self,
        results: list[SearchResult],
        document_ids: Sequence[str] | None = None,
    ) -> BuiltContext:
        if not results:
            return BuiltContext(sources=(), text="")

        document_numbers = (
            {value: number for number, value in enumerate(document_ids, start=1)}
            if document_ids and len(document_ids) > 1
            else {}
        )

        sources: list[SourceRecord] = []

        for result in results:
            chunk_id = result.id.strip() if isinstance(result.id, str) else ""
            document_id = result.payload.get("document_id")
            page_number = result.payload.get("page_number")
            raw_text = result.payload.get("text")
            text = raw_text.strip() if isinstance(raw_text, str) else ""

            if (
                not chunk_id
                or not isinstance(document_id, str)
                or not document_id.strip()
                or not isinstance(page_number, int)
                or isinstance(page_number, bool)
                or page_number < 1
                or not text
            ):
                continue

            sources.append(
                SourceRecord(
                    source_id=f"S{len(sources) + 1}",
                    chunk_id=chunk_id,
                    document_id=document_id.strip(),
                    page_number=page_number,
                    text=text,
                    document_number=document_numbers.get(document_id.strip()),
                )
            )

        sections = [
            (
                f"НАЧАЛО_ИСТОЧНИКА {source.citation} "
                f"[ID источника: {source.source_id}]\n"
                f"{source.text}\nКОНЕЦ_ИСТОЧНИКА"
            )
            for source in sources
        ]

        return BuiltContext(sources=tuple(sources), text="\n\n".join(sections))


@dataclass(frozen=True)
class SourceReference:
    """Citation-safe source metadata: document, page, and chunk identifiers only.
    Source text is intentionally excluded: references are used for display and
    persistence of page citations, never for re-injecting retrieved evidence."""

    document_id: str
    page_number: int
    chunk_id: str
    document_number: int | None = None
