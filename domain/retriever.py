from abc import ABC, abstractmethod


class Retriever(ABC):

    @abstractmethod
    def search(self, query: str) -> list[str]:
        pass