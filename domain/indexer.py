from abc import ABC,abstractmethod

class Indexer(ABC):

    @abstractmethod
    def index(self,chunks: list[str]):
        pass