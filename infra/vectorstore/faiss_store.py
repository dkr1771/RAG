import faiss
import numpy as np
from domain.vectorstore import VectorStore


class FAISSVectorStore(VectorStore):

    def __init__(self, dim: int):
        self.dim = dim
        self.index = faiss.IndexFlatL2(dim)
        self.texts = []

    def add(self, embeddings: list[list[float]], texts: list[str]):
        vectors = np.array(embeddings).astype("float32")

        self.index.add(vectors)
        self.texts.extend(texts)

    def search(self, query_embedding: list[float], k: int = 3) -> list[str]:
        query_vector = np.array([query_embedding]).astype("float32")

        distances, indices = self.index.search(query_vector, k)

        results = []
        for idx in indices[0]:
            if idx < len(self.texts):
                results.append(self.texts[idx])

        return results
