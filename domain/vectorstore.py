from abc import ABC, abstractmethod


class VectorStore(ABC):

    @abstractmethod
    def add(self, embeddings: list[list[float]], texts: list[str]):
        pass

    @abstractmethod
    def search(self, query_embedding: list[float], k: int = 3) -> list[str]:
        pass