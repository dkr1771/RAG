
from infra.chunking.langchain_chunker import LangChainChunker
from infra.enrichment.llm_enricher import LLMEnricher
from infra.llm.gemini_llm import GeminiLLM
from core.metadata.metadata_builder import build_metadata
from infra.query_processor.rulebased_processor import RuleBasedQueryProcessor
import time



"""
The team won the match with a high score after a strong performance by the player.
The tournament featured several competitive teams and exciting games.
Coaches emphasized teamwork and strategy to secure victory.
"""





"""


# ✅ Initialize components
chunker = LangChainChunker()
llm = GeminiLLM()
enricher = LLMEnricher(llm)


# ✅ Step 1: Chunking
chunks = chunker.split(text)

print("\n🔹 CHUNKS:\n")
for i, chunk in enumerate(chunks):
    print(f"Chunk {i+1}:")
    print(chunk)
    print("-" * 50)


# ✅ Step 2: Enrichment
print("\n🔹 ENRICHED OUTPUT:\n")

for i, chunk in enumerate(chunks):
    enriched = enricher.enrich(chunk)

    print(f"Chunk {i+1} Enriched:")
    print(enriched)
    print("=" * 80)

    
    metadata = build_metadata(enriched, chunk_id=f"chunk_{i+1}")

    print(f"\n✅ Chunk {i+1} Metadata:")
    print(metadata)

    print("=" * 80)
"""
start_time = time.time()
queries = [
    "What is diabetes?",
    "Who won the match?",
    "What are contract obligations?",
    "Which film explores identity?"
]

qp = RuleBasedQueryProcessor()

for q in queries:
    print("\nQuery:", q)
    print(qp.process(q))
end_time = time.time()
print("total_time:",end_time-start_time)