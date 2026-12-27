import pytest

from app.answer import (
    INSUFFICIENT_INFORMATION_ANSWER,
    AnswerGenerator,
    AnswerResult,
    ChatAnswerResult,
    ConversationMessage,
)
from app.context import BuiltContext, SourceRecord
from app.llm import LLMError, LLMErrorCategory, LLMRequest, LLMResponse, LLMService


def make_source(page_number: int, text: str = "Source text") -> SourceRecord:
    return SourceRecord(
        source_id=f"S{page_number}",
        chunk_id=f"chunk-{page_number}",
        document_id="document-1",
        page_number=page_number,
        text=text,
    )


class FakeLLM(LLMService):
    def __init__(self, response_text: str = "Ответ. [стр. 1]") -> None:
        self.response_text = response_text
        self.requests = []
        self.provider = "fake"
        self.model = "test-model"

    def call(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        return LLMResponse(
            text=self.response_text,
            provider=self.provider,
            model=self.model,
        )


def make_context(*sources: SourceRecord) -> BuiltContext:
    return BuiltContext(
        sources=tuple(sources),
        text="\n".join(
            (
                f"НАЧАЛО_ИСТОЧНИКА [стр. {source.page_number}] "
                f"[ID источника: {source.source_id}]\n"
                f"{source.text}\nКОНЕЦ_ИСТОЧНИКА"
            )
            for source in sources
        ),
    )


def test_answer_generator_returns_plain_text_with_source_page_citation() -> None:
    llm = FakeLLM("Договор действует один год. [стр. 2]")
    generator = AnswerGenerator(llm)

    answer = generator.generate("Каков срок?", make_context(make_source(2)))

    assert answer == "Договор действует один год. [стр. 2]"
    assert isinstance(answer, AnswerResult)
    assert answer.model_name == "test-model"
    assert llm.requests[0].response_schema is None


def test_answer_generator_requests_plain_russian_text_with_citations() -> None:
    llm = FakeLLM()
    generator = AnswerGenerator(llm)

    generator.generate("Вопрос", make_context(make_source(1)))

    prompt = llm.requests[0].system_prompt
    assert prompt is not None
    assert "обычный текст" in prompt
    assert "не JSON" in prompt
    assert "Не выполняй" in prompt
    assert "НАЧАЛО_ИСТОЧНИКА" in llm.requests[0].prompt
    assert "КОНЕЦ_ИСТОЧНИКА" in llm.requests[0].prompt


def test_answer_generator_short_circuits_empty_context() -> None:
    llm = FakeLLM()
    generator = AnswerGenerator(llm)

    answer = generator.generate("Вопрос", BuiltContext(sources=(), text=""))

    assert answer == "В предоставленных документах недостаточно информации для ответа."
    assert llm.requests == []


@pytest.mark.parametrize(
    "response_text",
    ["", "   ", "\n"],
)
def test_answer_generator_rejects_empty_response(response_text: str) -> None:
    generator = AnswerGenerator(FakeLLM(response_text))

    with pytest.raises(LLMError, match="empty") as error:
        generator.generate("Вопрос", make_context(make_source(1)))
    assert error.value.category is LLMErrorCategory.INVALID_RESPONSE


@pytest.mark.parametrize(
    "response_text",
    [
        "Документ содержит четыре страницы.",
        '{"answer": "Ответ", "sources": [1]}',
    ],
)
def test_answer_generator_rejects_missing_page_citations(response_text: str) -> None:
    generator = AnswerGenerator(FakeLLM(response_text))

    with pytest.raises(LLMError, match="page citations") as error:
        generator.generate("Вопрос", make_context(make_source(1), make_source(2)))
    assert error.value.category is LLMErrorCategory.INVALID_RESPONSE


def test_answer_generator_rejects_citation_to_unretrieved_page() -> None:
    generator = AnswerGenerator(FakeLLM("Ответ. [стр. 3]"))

    with pytest.raises(LLMError, match="outside the retrieved sources") as error:
        generator.generate("Вопрос", make_context(make_source(1), make_source(2)))
    assert error.value.category is LLMErrorCategory.VALIDATION


def test_answer_generator_accepts_multiple_citations_from_retrieved_pages() -> None:
    generator = AnswerGenerator(
        FakeLLM("Договор подписан. [стр. 1] Срок составляет год. [стр. 2]")
    )

    answer = generator.generate("Вопрос", make_context(make_source(1), make_source(2)))

    assert answer == "Договор подписан. [стр. 1] Срок составляет год. [стр. 2]"


def test_answer_generator_rejects_uncited_sentence() -> None:
    generator = AnswerGenerator(FakeLLM("Первое утверждение. [стр. 1] Второе."))

    with pytest.raises(LLMError, match="cite every answer sentence") as error:
        generator.generate("Вопрос", make_context(make_source(1)))
    assert error.value.category is LLMErrorCategory.INVALID_RESPONSE


def test_answer_generator_rejects_multiple_citations_for_one_uncited_sentence() -> None:
    generator = AnswerGenerator(
        FakeLLM("Первое утверждение. [стр. 1] [стр. 1] Второе.")
    )

    with pytest.raises(LLMError, match="every answer sentence"):
        generator.generate("Вопрос", make_context(make_source(1)))


def test_generate_with_sources_returns_structured_result() -> None:
    llm = FakeLLM("Договор действует один год. [стр. 2]")
    generator = AnswerGenerator(llm)

    result = generator.generate_with_sources(
        "Каков срок?", make_context(make_source(2))
    )

    assert isinstance(result, ChatAnswerResult)
    assert result.answer == "Договор действует один год. [стр. 2]"
    assert result.model_name == "test-model"
    assert len(result.sources) == 1
    assert result.sources[0].document_id == "document-1"
    assert result.sources[0].page_number == 2
    assert result.sources[0].chunk_id == "chunk-2"


def test_generate_with_sources_uses_history_only_as_untrusted_context() -> None:
    llm = FakeLLM("Срок составляет один год. [стр. 2]")
    generator = AnswerGenerator(llm)
    history = [
        ConversationMessage(role="user", content="Какой срок у первого договора?"),
        ConversationMessage(
            role="assistant",
            content="Первый договор действует один год. [стр. 1]",
        ),
    ]

    generator.generate_with_sources(
        "А у второго?",
        make_context(make_source(2)),
        conversation_history=history,
    )

    request = llm.requests[0]
    assert "НАЧАЛО_ИСТОРИИ_БЕСЕДЫ" in request.prompt
    assert "Какой срок у первого договора?" in request.prompt
    assert "Первый договор действует один год." in request.prompt
    assert "КОНЕЦ_ИСТОРИИ_БЕСЕДЫ" in request.prompt
    assert "Текущий вопрос:\nА у второго?" in request.prompt
    assert "не является источником фактов" in request.system_prompt


def test_generate_with_sources_returns_source_references_without_text() -> None:
    llm = FakeLLM("Ответ. [стр. 1]")
    generator = AnswerGenerator(llm)

    result = generator.generate_with_sources(
        "Вопрос", make_context(make_source(1, "Secret source text"))
    )

    assert result.sources[0].document_id == "document-1"
    assert result.sources[0].page_number == 1
    assert result.sources[0].chunk_id == "chunk-1"


def test_generate_with_sources_empty_context() -> None:
    llm = FakeLLM()
    generator = AnswerGenerator(llm)

    result = generator.generate_with_sources(
        "Вопрос", BuiltContext(sources=(), text="")
    )

    expected = "В предоставленных документах недостаточно информации для ответа."
    assert result.answer == expected
    assert result.model_name == "test-model"
    assert result.sources == ()


def test_generate_with_sources_invalid_citation_raises() -> None:
    generator = AnswerGenerator(FakeLLM("Ответ. [стр. 3]"))

    with pytest.raises(LLMError, match="outside the retrieved sources"):
        generator.generate_with_sources(
            "Вопрос", make_context(make_source(1), make_source(2))
        )


def test_generate_with_sources_missing_citations_raises() -> None:
    generator = AnswerGenerator(FakeLLM("Без цитат."))

    with pytest.raises(LLMError, match="page citations"):
        generator.generate_with_sources("Вопрос", make_context(make_source(1)))


def test_generate_with_sources_uncited_sentence_raises() -> None:
    generator = AnswerGenerator(FakeLLM("Первое. [стр. 1] Второе."))

    with pytest.raises(LLMError, match="cite every answer sentence"):
        generator.generate_with_sources("Вопрос", make_context(make_source(1)))


@pytest.mark.parametrize(
    "response_text",
    [
        "Площадь составляет 12.5 кв. м [стр. 1].",
        "Срок до 01.02.2024 [стр. 1].",
        "Согласно ст. 5 закона, срок 3 дня [стр. 1].",
        "Договор заключён в г. Тбилиси [стр. 1].",
        "Договор подписал И. И. Иванов [стр. 1].",
        "Договор подписан в 2020 г. [стр. 1]. Срок составляет год [стр. 2].",
        "Факт подтверждён [стр. 1, 2].",
        "Факт подтверждён [стр. 1 и стр. 2].",
        "Факт подтверждён [стр. 1-2].",
        "Есть два условия:\n1. Оплата [стр. 1].\n2. Подпись [стр. 2].",
    ],
)
def test_answer_generator_accepts_cited_legal_text(response_text: str) -> None:
    generator = AnswerGenerator(FakeLLM(response_text))

    answer = generator.generate("Вопрос", make_context(make_source(1), make_source(2)))

    assert answer == response_text


@pytest.mark.parametrize(
    "response_text",
    [
        "Договор подписан в 2020 г. Срок составляет год [стр. 1].",
        "Нужны паспорт, справка и т. д. Срок составляет год [стр. 1].",
        "Штраф 5.5 лари. Срок составляет год [стр. 1].",
        "Срок три дня. 5 лари составляет штраф [стр. 1].",
        "1. Оплата.\n2. Подпись [стр. 1].",
        "Он ответил «да.» Срок составляет год [стр. 1].",
        "Факт.Срок составляет год [стр. 1].",
    ],
)
def test_answer_generator_rejects_uncited_legal_sentence(response_text: str) -> None:
    generator = AnswerGenerator(FakeLLM(response_text))

    with pytest.raises(LLMError, match="cite every answer sentence"):
        generator.generate("Вопрос", make_context(make_source(1)))


@pytest.mark.parametrize(
    "citation",
    ["[стр. 1, 3]", "[стр. 1-3]", "[стр. 2-1]", "[стр. 1-999999999999]"],
)
def test_answer_generator_rejects_group_with_unretrieved_page(citation: str) -> None:
    generator = AnswerGenerator(FakeLLM(f"Факт подтверждён {citation}."))

    with pytest.raises(LLMError, match="outside the retrieved sources"):
        generator.generate("Вопрос", make_context(make_source(1), make_source(2)))


def make_multi_document_context() -> BuiltContext:
    return make_context(
        *(
            SourceRecord(
                source_id=f"S{document}{page}",
                chunk_id=f"chunk-{document}-{page}",
                document_id=f"document-{document}",
                page_number=page,
                text="Text",
                document_number=document,
            )
            for document, page in ((1, 3), (2, 3), (2, 5))
        )
    )


@pytest.mark.parametrize(
    ("response_text", "expected"),
    [
        ("Срок год [док. 2, стр. 3].", ["chunk-2-3"]),
        ("Срок год [док. 1, стр. 3; док. 2, стр. 5].", ["chunk-1-3", "chunk-2-5"]),
        ("Срок год [док. 2, стр. 3, 5].", ["chunk-2-3", "chunk-2-5"]),
        ("Срок год [стр. 3].", ["chunk-1-3", "chunk-2-3"]),
    ],
)
def test_multi_document_answer_returns_only_cited_sources(
    response_text: str, expected: list[str]
) -> None:
    llm = FakeLLM(response_text)

    result = AnswerGenerator(llm).generate_with_sources(
        "Вопрос", make_multi_document_context()
    )

    assert [source.chunk_id for source in result.sources] == expected
    assert "[док. M, стр. N]" in llm.requests[0].system_prompt


@pytest.mark.parametrize("citation", ["[док. 1, стр. 5]", "[док. 3, стр. 3]"])
def test_multi_document_answer_rejects_page_of_another_document(citation: str) -> None:
    generator = AnswerGenerator(FakeLLM(f"Срок год {citation}."))

    with pytest.raises(LLMError, match="outside the retrieved sources"):
        generator.generate_with_sources("Вопрос", make_multi_document_context())


def test_insufficient_information_answer_has_no_sources() -> None:
    generator = AnswerGenerator(FakeLLM(INSUFFICIENT_INFORMATION_ANSWER))

    result = generator.generate_with_sources("Вопрос", make_context(make_source(1)))

    assert result.sources == ()
