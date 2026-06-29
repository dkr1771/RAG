from infra.embedding.local_embedding import LocalEmbedding
from infra.vectorstore.chromadb_store import ChromaVectorStore
from infra.retriever.vector_retriever import VectorRetriever
from infra.query_processor.advance_query import MetadataRuleBasedQueryProcessor
from infra.reranker.simple_reranker import SimpleMetadataReranker

# =====================================================
# ✅ INIT COMPONENTS
# =====================================================

embedder = LocalEmbedding()
vector_store = ChromaVectorStore()

# ✅ Create processor
query_processor = MetadataRuleBasedQueryProcessor()
reranker=SimpleMetadataReranker(debug=True)

# =====================================================
# ✅ LOAD METADATA FROM CHROMADB (REPLACE JSON)
# =====================================================

# 🔥 Get ALL stored data (no embeddings, only metadata needed)
data = vector_store.collection.get(include=["metadatas"])

# Flatten structure → [[...]] → [...]
metadata_list = data.get("metadatas", [])

if metadata_list and isinstance(metadata_list[0], list):
    metadata_list = metadata_list[0]

# ✅ Index into query processor (ONLY ONCE)
query_processor.index_chunks(metadata_list)


# =====================================================
# ✅ RETRIEVER
# =====================================================

retriever = VectorRetriever(
    query_processor=query_processor,
    embedder=embedder,
    vector_store=vector_store,
    reranker=reranker
)


# =====================================================
# ✅ DEBUG PRINT FUNCTION
# =====================================================

def print_results(results):
    print("\n📦 FINAL RETRIEVED RESULTS\n")

    if not results:
        print("❌ No results found")
        return

    for i, res in enumerate(results):
        meta = res.get("metadata", {})

        print(f"""
==============================
RESULT {i+1}
==============================
Chunk ID   : {res.get("id")}
Domain     : {meta.get("domain")}
Score      : {res.get("distance")}

Summary    : {meta.get("summary")}
Entities   : {meta.get("entities")}
Concepts   : {meta.get("concepts")}

TEXT:
{meta.get("text")}
""")


# =====================================================
# ✅ TEST QUERIES
# =====================================================

queries = [
    "How is AI used in healthcare?",
    "fraud detection in banking",
    "autonomous vehicles AI",
    "AI bias and fairness",
    "future impact of artificial intelligence"
]


# =====================================================
# ✅ RUN TEST
# =====================================================

for query in queries:
    print("\n" + "=" * 60)
    print(f"🔍 TEST QUERY: {query}")
    print("=" * 60)

    # ✅ Step 1: Query processing
    q_obj = query_processor.process(query)

    print("\n🧠 QUERY PROCESSING DEBUG")
    print("Domain       :", q_obj.domain)
    print("Domains      :", q_obj.domains)
    print("Concepts     :", q_obj.concepts)
    print("Entities     :", q_obj.entities)
    print("EntityTypes  :", q_obj.entity_types)
    print("Intent       :", q_obj.intent)
    print("EmbeddingTxt :", q_obj.embedding_text)

    # ✅ Step 2: Retrieval
    results = retriever.search(query)

    # ✅ Step 3: Print results
    print_results(results)
