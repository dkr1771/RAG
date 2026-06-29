import os
import json
from collections import Counter
from infra.chunking.langchain_chunker import LangChainChunker
from infra.enrichment.llm_enricher import LLMEnricher
from infra.enrichment.rule_based_enricher import RuleBasedEnricher
from infra.llm.gemini_llm import GeminiLLM
from core.metadata.metadata_builder import build_metadata
from infra.vectorstore.chromadb_store import ChromaVectorStore
from infra.embedding.local_embedding import LocalEmbedding
from infra.scoring.chunk_scorer import ChunkScorer


# =====================================================
# ✅ CONFIG
# =====================================================

USE_CACHE = True

CACHE_DIR = "cache"
CHUNK_FILE = f"{CACHE_DIR}/chunks.json"
ENRICH_FILE = f"{CACHE_DIR}/enriched.json"
METADATA_FILE = f"{CACHE_DIR}/metadata.json"

os.makedirs(CACHE_DIR, exist_ok=True)


# =====================================================
# ✅ CLEAN TEXT
# =====================================================

def clean_text(text: str) -> str:
    return "\n".join(
        line.strip()
        for line in text.splitlines()
        if line.strip()
    )


# =====================================================
# ✅ LOAD TEXT
# =====================================================

with open(r"C:\Users\Durgesh.R\Documents\What is Git.txt", "r", encoding="utf-8") as f:
    text = clean_text(f.read())


# =====================================================
# ✅ INIT COMPONENTS
# =====================================================

chunker = LangChainChunker()
llm = GeminiLLM()
enricher = LLMEnricher(llm)
scorer=ChunkScorer()
embedder = LocalEmbedding()
vector_store = ChromaVectorStore()


# =====================================================
# ✅ STEP 1: CHUNKING
# =====================================================

if USE_CACHE and os.path.exists(CHUNK_FILE):
    print("✅ Loading chunks from cache")
    with open(CHUNK_FILE, "r", encoding="utf-8") as f:
        valid_chunks = json.load(f)

else:
    chunks = chunker.split(text)

    valid_chunks = [
        c for c in chunks
        if c.strip() and len(c.split()) >= 10 and c.strip() not in [".", ","]
    ]

    print(f"\n✅ VALID CHUNKS: {len(valid_chunks)}")

    with open(CHUNK_FILE, "w", encoding="utf-8") as f:
        json.dump(valid_chunks, f, indent=2)

# 🔍 Debug
for i, c in enumerate(valid_chunks):
    print(f"\n--- Chunk {i} ---\n{c}")




# =====================================================
# ✅ STEP 2: SCORING (ROUTING DECISION)
# =====================================================

print("\n============================")
print("🔍 SCORING RESULTS")
print("============================")



scored_results = []

for i, chunk in enumerate(valid_chunks):
    result = scorer.score(chunk)
    scored_results.append((chunk, result))

    print(f"\n--- Chunk {i} ---")
    print(f"📝 Preview: {chunk[:100]}...")

    print(f"\n✅ Score: {result.score}")
    print(f"🚦 Route: {result.route}")

    print("\n📊 Sub-scores:")
    for k, v in result.sub_scores.items():
        print(f"  {k:20} : {v}")

    print("\n🧠 Signals:")
    signals = result.metadata.get("signals", {})
    if signals:
        for k, v in signals.items():
            print(f"  {k:15} : {v}")
    else:
        print("  (none)")

    print("\n-----------------------------")


# =====================================================
# ✅ ROUTE SUMMARY
# =====================================================



route_counts = Counter(res.route for _, res in scored_results)

print("\n============================")
print("📈 ROUTE SUMMARY")
print("============================")
print(route_counts)



# =====================================================
# ✅ STEP 2: ENRICHMENT
# =====================================================

if USE_CACHE and os.path.exists(ENRICH_FILE):
    print("\n✅ Loading enriched data from cache")
    with open(ENRICH_FILE, "r", encoding="utf-8") as f:
        enriched_data = json.load(f)

else:
    enriched_data = []

    for i, chunk in enumerate(valid_chunks):
        print(f"\n🧠 ENRICHING CHUNK {i}")

        enriched = enricher.enrich(chunk)

        if not enriched or not enriched.get("summary"):
            print(f"⚠️ Skipping chunk {i}")
            continue

        record = {
            "chunk_id": f"chunk_{i}",
            "text": chunk,
            "enriched": enriched
        }

        enriched_data.append(record)

    with open(ENRICH_FILE, "w", encoding="utf-8") as f:
        json.dump(enriched_data, f, indent=2)

# 🔍 Debug
for item in enriched_data:
    print("\n--- ENRICHED ---")
    print("ID:", item["chunk_id"])
    print("Summary:", item["enriched"]["summary"])


# =====================================================
# ✅ STEP 3: METADATA BUILD
# =====================================================

if USE_CACHE and os.path.exists(METADATA_FILE):
    print("\n✅ Loading metadata from cache")
    with open(METADATA_FILE, "r", encoding="utf-8") as f:
        metadata_list = json.load(f)

else:
    metadata_list = []

    for item in enriched_data:
        metadata = build_metadata(
            enriched=item["enriched"],
            chunk_id=item["chunk_id"]
        )

        metadata_list.append(metadata)

        print(f"\n📦 METADATA BUILT: {item['chunk_id']}")
        print("Domain:", metadata["domain"])

    with open(METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(metadata_list, f, indent=2)

# 🔍 Debug
for meta in metadata_list:
    print("\n--- METADATA ---")
    print("ID:", meta["chunk_id"])
    print("Domain:", meta["domain"])
    print("Entities:", meta["entities"])


# =====================================================
# ✅ STEP 4: EMBEDDING + VECTOR STORE
# =====================================================

for meta in metadata_list:
    print(f"\n⚡ Embedding {meta['chunk_id']}")

    vector = embedder.embed_query(meta["embedding_text"])

    vector_store.add(
        id=meta["chunk_id"],
        vector=vector,
        metadata=meta
    )

    print(f"💾 Stored {meta['chunk_id']}")


# =====================================================
# ✅ DONE
# =====================================================

print("\n✅ PIPELINE COMPLETE ✅")