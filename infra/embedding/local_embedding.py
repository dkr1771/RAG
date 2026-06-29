from domain.embedding import Embedding
from sentence_transformers import SentenceTransformer


class LocalEmbedding(Embedding):

    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts).tolist()

    def embed_query(self, query: str) -> list[float]:
        #return self.model.encode([query])[0].tolist()
        return self.embed([query])[0]