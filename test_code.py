import json
from infra.embedding.local_embedding import LocalEmbedding
from infra.vectorstore.chromadb_store import ChromaVectorStore

# ✅ Load metadata JSON
with open(r"C:\Users\Durgesh.R\ai\doc_intell\cache\metadata.json", "r", encoding="utf-8") as f:
    metadata_list = json.load(f)

embedder = LocalEmbedding()
vector_store = ChromaVectorStore()

print("🚀 Starting ingestion from metadata JSON...\n")

for item in metadata_list:

    print(f"⚡ Embedding {item['chunk_id']}")

    # ✅ Use embedding_text (very important)
    vector = embedder.embed_query(item["embedding_text"])

    # ✅ Store everything as metadata
    vector_store.add(
        id=item["chunk_id"],
        vector=vector,
        metadata=item
    )

    print(f"💾 Stored {item['chunk_id']}")

print("\n✅ JSON INGESTION COMPLETE ✅")