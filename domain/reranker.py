from abc import ABC, abstractmethod


class BaseReranker(ABC):
    """
    Abstract base class for rerankers
    """

    @abstractmethod
    def rerank(self, query_obj, results):
        """
        Args:
            query_obj : processed query object
            results   : list of retrieved chunks

        Returns:
            reranked results (list)
        """
        pass
