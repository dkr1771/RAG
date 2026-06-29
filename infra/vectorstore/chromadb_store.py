import chromadb
from chromadb.config import Settings
from typing import List, Dict, Any
from domain.vectorstore import VectorStore


class ChromaVectorStore(VectorStore):

    def __init__(self, collection_name: str = "documents"):
        self.client = chromadb.PersistentClient(path="./chroma_db")

        self.collection = self.client.get_or_create_collection(
            name=collection_name
        )

    def add(self, id: str, vector: List[float], metadata: Dict[str, Any]):
        self.collection.add(
            ids=[id],
            embeddings=[vector],
            metadatas=[metadata]
        )

    def search(self, query_vector: List[float], filter: Dict[str, Any] = None, top_k: int = 3):

        results = self.collection.query(
            query_embeddings=[query_vector],
            n_results=top_k,
            where=filter
        )

        # ✅ Safety check
        if not results["ids"] or not results["ids"][0]:
            return []

        output = []

        for i in range(len(results["ids"][0])):
            output.append({
                "id": results["ids"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i]
            })

        return output

