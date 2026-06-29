from abc import ABC, abstractmethod
from domain.query import QueryDomain


class QueryProcessor(ABC):
    """
    Abstract interface for query processing.
    Converts raw query into structured QueryDomain.
    """

    @abstractmethod
    def process(self, query: str) -> QueryDomain:
        """
        Process user query into structured QueryDomain.
        """
        pass