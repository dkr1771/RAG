from infra.chunking.langchain_chunker import LangChainChunker
from infra.embedding.local_embedding import LocalEmbedding
from infra.indexer.vector_indexer import VectorIndexer
from infra.retriever.vector_retriever import VectorRetriever
from infra.vectorstore.faiss_store import FAISSVectorStore
from infra.llm.gemini_llm import GeminiLLM
from applications.rag_service import RAGService

chunker=LangChainChunker()
embedder=LocalEmbedding()
vector_store=FAISSVectorStore(dim=384)
indexer=VectorIndexer(embedder,vector_store)
retriever=VectorRetriever(embedder,vector_store)
llm=GeminiLLM()
rag=RAGService(llm=llm,chunker=chunker,retriever=retriever,indexer=indexer)


if __name__ == "__main__":
    print("🚀 Starting RAG Pipeline Test")

    
    
    text = """
    Artificial Intelligence in cinema is often used to explore philosophical and ethical dilemmas.

    In *Blade Runner 2049*, replicants are bioengineered beings with implanted memories.
    The film explores identity, memory authenticity, and what it means to be human.

    The *Matrix* trilogy depicts a dystopian future where AI systems have enslaved humanity inside a simulated reality.
    Humans are used as an energy source while their minds are trapped in the Matrix.

    In *Ex Machina*, an advanced AI named Ava manipulates human emotions to secure her escape.
    The film highlights deception, consciousness, and the dangers of unchecked machine intelligence.

    In *Her*, an AI evolves beyond human emotional capacity and ultimately transcends human relationships,
    raising questions about dependency and emotional growth.

    Modern filmmaking also uses AI-driven tools, such as deep learning for CGI enhancement,
    script optimization using predictive analytics, and audience sentiment analysis.

    However, critics argue that AI in cinema reflects human fears rather than realistic technological outcomes.
"""



    # ✅ Step 1: Ingest
    print("\n📥 Ingesting data...")
    rag.ingest(text)

    # ✅ Step 2: Query
    query = "Which movies feature humanoid AI characters?"
    print(f"\n🔍 Query: {query}")
    results = retriever.search(query)

print("\n--- RETRIEVED RESULTS ---\n")
for i, res in enumerate(results, start=1):
    print(f"Result {i}:")
    print(res)
    print("-" * 50)
answer = rag.query(query)

# ✅ Step 3: Output
print("\n📢 Answer:\n")
print(answer)

print("\n✅ Pipeline execution completed")
