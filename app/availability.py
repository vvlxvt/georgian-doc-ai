"""User-facing availability checks of the services needed to answer a question.

The checks send only free metadata requests: no prompt reaches the LLM provider.
"""

import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import httpx

from app.config import Settings

CHECK_TIMEOUT_SECONDS = 8.0
CACHE_SECONDS = 15.0
STABLE_UPTIME_PERCENT = 90
CHANGE_MODEL_HINT = "Повторите позже или укажите другую модель в OPENROUTER_MODEL."


class ServiceState(StrEnum):
    AVAILABLE = "available"
    DEGRADED = "degraded"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class ServiceStatus:
    name: str
    label: str
    state: ServiceState
    message: str


class ServiceAvailability:
    """Checks the services in parallel and briefly caches the result."""

    def __init__(
        self,
        config: Settings,
        is_embedding_loaded: Callable[[], bool],
        monotonic: Callable[[], float] = time.monotonic,
    ):
        self.config = config
        self.is_embedding_loaded = is_embedding_loaded
        self.monotonic = monotonic
        self._lock = threading.Lock()
        self._cached: tuple[ServiceStatus, ...] = ()
        self._checked_at = 0.0

    def check(self, refresh: bool = False) -> tuple[ServiceStatus, ...]:
        with self._lock:
            age = self.monotonic() - self._checked_at
            if not self._cached or refresh or age >= CACHE_SECONDS:
                with ThreadPoolExecutor(max_workers=2) as executor:
                    llm = executor.submit(check_llm, self.config)
                    vector_store = executor.submit(check_vector_store, self.config)
                    self._cached = (llm.result(), vector_store.result())
                self._checked_at = self.monotonic()
            return (*self._cached, self._embedding_status())

    def _embedding_status(self) -> ServiceStatus:
        return ServiceStatus(
            name="embedding",
            label="Модель поиска",
            state=ServiceState.AVAILABLE,
            message=(
                "Загружена."
                if self.is_embedding_loaded()
                else "Загрузится при первом вопросе, поэтому он займёт больше времени."
            ),
        )


def check_llm(config: Settings) -> ServiceStatus:
    check = _check_ollama if config.llm_provider == "ollama" else _check_openrouter
    state, message = check(config)
    return ServiceStatus("llm", "Нейросеть", state, message)


def check_vector_store(config: Settings) -> ServiceStatus:
    state, message = _check_qdrant(config)
    return ServiceStatus("vector_store", "Поиск по документам", state, message)


def _check_qdrant(config: Settings) -> tuple[ServiceState, str]:
    headers = {"api-key": config.qdrant_api_key} if config.qdrant_api_key else {}
    try:
        response = _get(
            f"{config.qdrant_url.rstrip('/')}/collections/{config.qdrant_collection}",
            headers,
        )
    except httpx.HTTPError:
        return ServiceState.UNAVAILABLE, (
            "База Qdrant не отвечает или разрывает соединение. Проверьте, что она "
            "запущена, адрес QDRANT_URL верен, а сеть или VPN не блокирует доступ."
        )

    if response.status_code in (401, 403):
        return ServiceState.UNAVAILABLE, (
            "База Qdrant отклонила ключ доступа. Проверьте QDRANT_API_KEY."
        )
    if response.status_code == 404:
        return ServiceState.DEGRADED, (
            "В Qdrant нет коллекции с документами. Загрузите документ или выполните "
            "main.py reindex."
        )
    if response.status_code != 200:
        return ServiceState.UNAVAILABLE, (
            f"База Qdrant вернула ошибку HTTP {response.status_code}."
        )
    if _mapping(_mapping(_json(response)).get("result")).get("points_count") == 0:
        return ServiceState.DEGRADED, (
            "В Qdrant нет фрагментов документов. Загрузите документ или выполните "
            "main.py reindex."
        )
    return ServiceState.AVAILABLE, "База Qdrant отвечает."


def _check_ollama(config: Settings) -> tuple[ServiceState, str]:
    try:
        response = _get(f"{config.ollama_url.rstrip('/')}/api/tags")
    except httpx.HTTPError:
        return ServiceState.UNAVAILABLE, (
            "Ollama не отвечает. Проверьте, что она запущена, а адрес OLLAMA_URL верен."
        )
    if response.status_code != 200:
        return ServiceState.UNAVAILABLE, (
            f"Ollama вернула ошибку HTTP {response.status_code}."
        )

    models = {
        model.get("name") for model in _mappings(_mapping(_json(response)), "models")
    }
    if config.ollama_model not in models:
        return ServiceState.UNAVAILABLE, (
            f"Модель {config.ollama_model} не установлена в Ollama. Выполните "
            f"ollama pull {config.ollama_model}."
        )
    return ServiceState.AVAILABLE, f"Модель {config.ollama_model} установлена."


def _check_openrouter(config: Settings) -> tuple[ServiceState, str]:
    if not config.openrouter_api_key.strip():
        return ServiceState.UNAVAILABLE, (
            "Не задан ключ OpenRouter. Укажите OPENROUTER_API_KEY."
        )

    base_url = f"{config.openrouter_url.rstrip('/')}/api/v1"
    try:
        key_response = _get(
            f"{base_url}/key",
            {"Authorization": f"Bearer {config.openrouter_api_key}"},
        )
        key_problem = _openrouter_key_problem(key_response, config.openrouter_model)
        if key_problem is not None:
            return ServiceState.UNAVAILABLE, key_problem
        if key_response.status_code != 200:
            return ServiceState.DEGRADED, (
                "OpenRouter не подтвердил состояние ключа "
                f"(HTTP {key_response.status_code}). Ответ может не прийти."
            )
        return _check_openrouter_model(base_url, config.openrouter_model)
    except httpx.HTTPError:
        return ServiceState.UNAVAILABLE, (
            "OpenRouter не отвечает. Проверьте интернет-соединение и OPENROUTER_URL."
        )


def _openrouter_key_problem(response: httpx.Response, model: str) -> str | None:
    if response.status_code in (401, 403):
        return "OpenRouter отклонил ключ доступа. Проверьте OPENROUTER_API_KEY."

    data = _mapping(_mapping(_json(response)).get("data"))
    if _is_exhausted(data.get("limit_remaining")) or _is_exhausted(
        _mapping(data.get("effective_budget")).get("remaining_usd")
    ):
        return "Исчерпан лимит расходов ключа OpenRouter. Увеличьте лимит ключа."
    if model.endswith(":free") and _is_exhausted(
        _mapping(data.get("free_model_daily_requests")).get("remaining")
    ):
        return (
            "Исчерпан дневной лимит запросов к бесплатным моделям OpenRouter. "
            "Он обновится в 00:00 UTC."
        )
    return None


def _check_openrouter_model(base_url: str, model: str) -> tuple[ServiceState, str]:
    unverified = (
        ServiceState.DEGRADED,
        f"Не удалось проверить состояние модели {model}. Ответ может не прийти.",
    )
    if "/" not in model:
        return unverified

    response = _get(f"{base_url}/models/{model}/endpoints")
    if response.status_code == 404:
        return ServiceState.UNAVAILABLE, (
            f"Модель {model} не найдена в OpenRouter. Проверьте OPENROUTER_MODEL."
        )
    if response.status_code != 200:
        return unverified

    data = _mapping(_mapping(_json(response)).get("data"))
    endpoints = _mappings(data, "endpoints")
    if not endpoints:
        if model.startswith("openrouter/"):
            return ServiceState.AVAILABLE, (
                f"OpenRouter отвечает и сам выберет модель ({model})."
            )
        return ServiceState.UNAVAILABLE, (
            f"У модели {model} сейчас нет провайдеров. {CHANGE_MODEL_HINT}"
        )

    # OpenRouter does not document the negative status codes, and models with one
    # can still serve requests, so the measured uptime decides.
    uptimes = [endpoint.get("uptime_last_5m") for endpoint in endpoints]
    if any(not _is_negative(endpoint.get("status")) for endpoint in endpoints) or any(
        isinstance(uptime, int | float) and uptime >= STABLE_UPTIME_PERCENT
        for uptime in uptimes
    ):
        return ServiceState.AVAILABLE, f"Модель {model} доступна."
    if all(uptime == 0 for uptime in uptimes):
        return ServiceState.UNAVAILABLE, (
            f"Модель {model} сейчас не отвечает: все её провайдеры недоступны. "
            f"{CHANGE_MODEL_HINT}"
        )
    return ServiceState.DEGRADED, (
        f"Модель {model} работает нестабильно. Ответ может не прийти."
    )


def _get(url: str, headers: dict[str, str] | None = None) -> httpx.Response:
    """Single network seam, replaced by tests.

    A dropped connection is retried once so that a blip is not shown as an outage.
    """
    try:
        return httpx.get(url, headers=headers or {}, timeout=CHECK_TIMEOUT_SECONDS)
    except httpx.NetworkError:
        return httpx.get(url, headers=headers or {}, timeout=CHECK_TIMEOUT_SECONDS)


def _json(response: httpx.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        return None


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _mappings(data: dict[str, Any], key: str) -> list[dict[str, Any]]:
    value = data.get(key)
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def _is_exhausted(value: Any) -> bool:
    return isinstance(value, int | float) and value <= 0


def _is_negative(value: Any) -> bool:
    return isinstance(value, int | float) and value < 0
