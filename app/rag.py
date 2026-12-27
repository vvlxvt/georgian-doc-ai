from collections.abc import Sequence
from itertools import chain, zip_longest

from app.answer import AnswerGenerator, ChatAnswerResult, ConversationMessage
from app.context import ContextBuilder
from app.retrieval import Retriever, SearchResult


class RAGPipeline:
    def __init__(
        self,
        retriever: Retriever,
        context_builder: ContextBuilder,
        answer_generator: AnswerGenerator,
        score_threshold: float | None = None,
    ):
        self.retriever = retriever
        self.context_builder = context_builder
        self.answer_generator = answer_generator
        self.score_threshold = score_threshold

    def answer(
        self,
        question: str,
        limit: int = 5,
        score_threshold: float | None = None,
        document_id: str | None = None,
        document_ids: list[str] | None = None,
    ) -> str:
        results = self._search(
            question, limit, score_threshold, document_id, document_ids
        )

        context = self.context_builder.build_context(results, document_ids)

        return self.answer_generator.generate(
            question=question,
            context=context,
        )

    def answer_with_sources(
        self,
        question: str,
        limit: int = 5,
        score_threshold: float | None = None,
        document_id: str | None = None,
        document_ids: list[str] | None = None,
        follow_up_query: str | None = None,
        conversation_history: Sequence[ConversationMessage] = (),
    ) -> ChatAnswerResult:
        """Answer with sources, optionally helping an elliptical follow-up.

        follow_up_query adds conversation context. It is searched separately, so
        an earlier topic cannot displace the best matches for the question.
        """
        results = self._search(
            question, limit, score_threshold, document_id, document_ids
        )
        if follow_up_query is not None:
            follow_up_results = self._search(
                follow_up_query, limit, score_threshold, document_id, document_ids
            )
            results = _interleave(results, follow_up_results)[:limit]

        context = self.context_builder.build_context(results, document_ids)

        return self.answer_generator.generate_with_sources(
            question=question,
            context=context,
            conversation_history=conversation_history,
        )

    def _search(
        self,
        query: str,
        limit: int,
        score_threshold: float | None,
        document_id: str | None,
        document_ids: list[str] | None,
    ) -> list[SearchResult]:
        return self.retriever.search(
            query=query,
            limit=limit,
            score_threshold=(
                self.score_threshold if score_threshold is None else score_threshold
            ),
            document_id=document_id,
            document_ids=document_ids,
        )


def _interleave(
    primary: list[SearchResult],
    secondary: list[SearchResult],
) -> list[SearchResult]:
    """Alternate both rankings, starting with primary and dropping duplicates."""
    unique: dict[str, SearchResult] = {}
    for result in chain.from_iterable(zip_longest(primary, secondary)):
        if result is not None:
            unique.setdefault(result.id, result)
    return list(unique.values())
