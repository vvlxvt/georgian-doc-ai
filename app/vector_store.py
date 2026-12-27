from abc import ABC, abstractmethod


class VectorStore(ABC):
    @abstractmethod
    def upsert(
        self,
        vector_id: str,
        vector: list[float],
        payload: dict,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def search(
        self,
        vector: list[float],
        limit: int = 5,
        document_id: str | None = None,
        document_ids: list[str] | None = None,
    ) -> list[dict]:
        raise NotImplementedError

    @abstractmethod
    def delete(self, vector_id: str) -> None:
        raise NotImplementedError

    @abstractmethod
    def delete_by_page(
        self,
        page_id: str,
        exclude_ids: set[str] | None = None,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def delete_by_document(
        self,
        document_id: str,
        exclude_ids: set[str] | None = None,
    ) -> None:
        raise NotImplementedError
