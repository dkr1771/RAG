from domain.retriever import Retriever
from domain.embedding import Embedding
from domain.vectorstore import VectorStore
from domain.reranker import BaseReranker
from domain.query_processor import QueryProcessor



class VectorRetriever(Retriever):

    def __init__(self, query_processor: QueryProcessor, embedder: Embedding, vector_store: VectorStore,reranker:BaseReranker=None):
        self.query_processor = query_processor
        self.embedder = embedder
        self.vector_store = vector_store
        self.reranker= reranker

    def search(self, query: str):

        # ✅ Step 1: Process query
        query_obj = self.query_processor.process(query)

        # ✅ Step 2: Embed query
        query_vector = self.embedder.embed_query(query)

        # ✅ Step 3: Initial retrieval (keep your domain filter if you like)
        results = self.vector_store.search(
            query_vector=query_vector,
            filter={"domain": query_obj.domain},
            top_k=5   # ✅ slightly higher for reranking
        )

        # ✅ Step 4: Fallback (broader search)
        if not results:
            results = self.vector_store.search(
                query_vector=query_vector,
                filter=None,
                top_k=10
            )

        # ✅ Step 5: Apply reranker ONLY if available
        if self.reranker is not None:
            results = self.reranker.rerank(query_obj, results)

        # ✅ Step 6: Final trim
        return results[:3]


        

