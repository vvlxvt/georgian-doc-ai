import httpx
import pytest

from app import availability
from app.availability import (
    CACHE_SECONDS,
    ServiceAvailability,
    ServiceState,
    check_llm,
    check_vector_store,
)
from app.config import Settings

MODEL = "vendor/model:free"
HEALTHY = {"status": 0, "uptime_last_5m": 100}
DOWN = {"status": -5, "uptime_last_5m": 0}


def make_settings(**overrides):
    values = {
        "llm_provider": "openrouter",
        "openrouter_url": "https://openrouter.test",
        "openrouter_api_key": "secret-key",
        "openrouter_model": MODEL,
        "qdrant_url": "https://qdrant.test",
    }
    return Settings(**(values | overrides), _env_file=None)


@pytest.fixture
def responses(monkeypatch):
    """Map URL suffixes to (status, JSON) or an exception."""
    configured = {
        "/key": (200, {"data": {}}),
        "/endpoints": (200, {"data": {"endpoints": [HEALTHY]}}),
        "/collections/documents": (200, {"result": {"points_count": 5}}),
        "/api/tags": (200, {"models": [{"name": "llama3.2:3b"}]}),
    }
    requested = []

    def fake_get(url, headers=None):
        requested.append((url, headers))
        result = next(
            value for suffix, value in configured.items() if url.endswith(suffix)
        )
        if isinstance(result, Exception):
            raise result
        return httpx.Response(result[0], json=result[1])

    monkeypatch.setattr(availability, "_get", fake_get)
    configured["requested"] = requested
    return configured


def endpoints(*items):
    return 200, {"data": {"endpoints": list(items)}}


@pytest.mark.parametrize(
    ("suffix", "response", "state", "message"),
    [
        ("/endpoints", endpoints(HEALTHY, DOWN), "available", "доступна"),
        (
            "/endpoints",
            endpoints({"status": -2, "uptime_last_5m": 100}),
            "available",
            "доступна",
        ),
        (
            "/endpoints",
            endpoints({"status": -2, "uptime_last_5m": None}),
            "degraded",
            "нестабильно",
        ),
        ("/endpoints", endpoints(DOWN), "unavailable", "провайдеры недоступны"),
        (
            "/endpoints",
            endpoints({"status": -2, "uptime_last_5m": 40}),
            "degraded",
            "нестабильно",
        ),
        ("/endpoints", endpoints(), "unavailable", "нет провайдеров"),
        ("/endpoints", (404, {}), "unavailable", "не найдена"),
        ("/endpoints", (500, {}), "degraded", "Не удалось проверить"),
        ("/key", (401, {}), "unavailable", "отклонил ключ"),
        ("/key", (500, {}), "degraded", "не подтвердил"),
        ("/key", httpx.ConnectError("private"), "unavailable", "не отвечает"),
        (
            "/key",
            (200, {"data": {"limit_remaining": 0}}),
            "unavailable",
            "лимит расходов",
        ),
        (
            "/key",
            (200, {"data": {"free_model_daily_requests": {"remaining": 0}}}),
            "unavailable",
            "дневной лимит",
        ),
    ],
)
def test_openrouter_status(responses, suffix, response, state, message):
    responses[suffix] = response

    status = check_llm(make_settings())

    assert status.state == state
    assert message in status.message
    assert "secret-key" not in status.message
    assert "private" not in status.message


def test_openrouter_key_is_sent_only_to_the_key_endpoint(responses):
    check_llm(make_settings())

    assert responses["requested"] == [
        (
            "https://openrouter.test/api/v1/key",
            {"Authorization": "Bearer secret-key"},
        ),
        (f"https://openrouter.test/api/v1/models/{MODEL}/endpoints", None),
    ]


def test_missing_openrouter_key_is_reported_without_requests(responses):
    status = check_llm(make_settings(openrouter_api_key=""))

    assert status.state is ServiceState.UNAVAILABLE
    assert "OPENROUTER_API_KEY" in status.message
    assert responses["requested"] == []


@pytest.mark.parametrize(
    ("model", "state"),
    [("openrouter/auto", "available"), ("gpt-4o-mini", "degraded")],
)
def test_openrouter_models_without_measured_endpoints(responses, model, state):
    responses["/endpoints"] = endpoints()

    assert check_llm(make_settings(openrouter_model=model)).state == state


@pytest.mark.parametrize(
    ("response", "state", "message"),
    [
        ((200, {"models": [{"name": "llama3.2:3b"}]}), "available", "установлена"),
        ((200, {"models": []}), "unavailable", "ollama pull"),
        ((500, {}), "unavailable", "HTTP 500"),
        (httpx.ReadTimeout("private"), "unavailable", "не отвечает"),
    ],
)
def test_ollama_status(responses, response, state, message):
    responses["/api/tags"] = response

    status = check_llm(make_settings(llm_provider="ollama"))

    assert status.state == state
    assert message in status.message


@pytest.mark.parametrize(
    ("response", "state", "message"),
    [
        ((200, {"result": {"points_count": 5}}), "available", "отвечает"),
        ((200, {"result": {"points_count": 0}}), "degraded", "reindex"),
        ((404, {}), "degraded", "нет коллекции"),
        ((403, {}), "unavailable", "QDRANT_API_KEY"),
        ((503, {}), "unavailable", "HTTP 503"),
        (httpx.ConnectError("private"), "unavailable", "разрывает соединение"),
    ],
)
def test_qdrant_status(responses, response, state, message):
    responses["/collections/documents"] = response

    status = check_vector_store(make_settings())

    assert status.state == state
    assert message in status.message
    assert "private" not in status.message


def test_statuses_are_cached_until_expiry_or_refresh(responses):
    now = [100.0]
    service = ServiceAvailability(
        make_settings(), is_embedding_loaded=lambda: False, monotonic=lambda: now[0]
    )

    statuses = service.check()
    assert [status.name for status in statuses] == ["llm", "vector_store", "embedding"]
    assert "первом вопросе" in statuses[-1].message
    request_count = len(responses["requested"])

    service.check()
    assert len(responses["requested"]) == request_count
    service.check(refresh=True)
    assert len(responses["requested"]) == request_count * 2
    now[0] += CACHE_SECONDS
    service.check()
    assert len(responses["requested"]) == request_count * 3


@pytest.mark.parametrize(
    ("failures", "expected_calls", "succeeds"),
    [
        ([httpx.ConnectError("blip")], 2, True),
        ([httpx.ConnectError("down"), httpx.ConnectError("down")], 2, False),
        ([httpx.ReadTimeout("slow")], 1, False),
    ],
)
def test_only_dropped_connections_are_retried_once(
    monkeypatch, failures, expected_calls, succeeds
):
    calls = []

    def fake_get(url, **kwargs):
        calls.append(url)
        if failures:
            raise failures.pop(0)
        return httpx.Response(200, json={"result": {"points_count": 1}})

    monkeypatch.setattr("app.availability.httpx.get", fake_get)

    status = check_vector_store(make_settings())

    assert (status.state is ServiceState.AVAILABLE) is succeeds
    assert len(calls) == expected_calls
