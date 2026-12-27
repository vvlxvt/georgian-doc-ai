"""Page citations such as `[стр. 3]`, `[стр. 1-2]`, and `[док. 2, стр. 3]`."""

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol

_PAGES = r"\d+(?:\s*(?:[,;–—-]|и)\s*(?:стр\.?\s*)?\d+)*"
_DOCUMENT = r"док(?:умент)?\.?\s*№?\s*"
_GROUP = rf"(?:{_DOCUMENT}\d+\s*[,;:]?\s*)?стр\.?\s*{_PAGES}"

CITATION_PATTERN = re.compile(
    rf"\[\s*{_GROUP}(?:\s*[,;]\s*{_GROUP})*\s*\]",
    re.IGNORECASE,
)
_GROUP_PATTERN = re.compile(
    rf"(?:{_DOCUMENT}(\d+)\s*[,;:]?\s*)?стр\.?\s*({_PAGES})",
    re.IGNORECASE,
)
_RANGE_PATTERN = re.compile(r"(\d+)(?:\s*[–—-]\s*(?:стр\.?\s*)?(\d+))?", re.IGNORECASE)


class PageSource(Protocol):
    @property
    def page_number(self) -> int: ...

    @property
    def document_number(self) -> int | None: ...


@dataclass(frozen=True)
class CitedPages:
    document_number: int | None
    start: int
    end: int

    def includes(self, source: PageSource) -> bool:
        return (
            self.document_number is None
            or self.document_number == source.document_number
        ) and self.start <= source.page_number <= self.end


def parse_citations(text: str) -> list[CitedPages]:
    return [
        CitedPages(
            document_number=int(group.group(1)) if group.group(1) else None,
            start=int(pages.group(1)),
            end=int(pages.group(2) or pages.group(1)),
        )
        for citation in CITATION_PATTERN.finditer(text)
        for group in _GROUP_PATTERN.finditer(citation.group())
        for pages in _RANGE_PATTERN.finditer(group.group(2))
    ]


def is_available(cited: CitedPages, sources: Iterable[PageSource]) -> bool:
    """Check that every page of the citation was retrieved."""
    pages = {source.page_number for source in sources if cited.includes(source)}
    return cited.start <= cited.end and len(pages) == cited.end - cited.start + 1


def cited_sources[SourceT: PageSource](
    text: str,
    sources: Sequence[SourceT],
) -> tuple[SourceT, ...]:
    citations = parse_citations(text)
    return tuple(
        source
        for source in sources
        if any(cited.includes(source) for cited in citations)
    )
