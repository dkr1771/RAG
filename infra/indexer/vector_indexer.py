from domain.indexer import Indexer
from domain.embedding import Embedding
from domain.vectorstore import VectorStore
from core.metadata.metadata_builder import build_metadata


class VectorIndexer(Indexer):

    def __init__(self, embedder: Embedding, vector_store: VectorStore, enricher, chunker):
        self.embedder = embedder
        self.vector_store = vector_store
        self.enricher = enricher
        self.chunker = chunker

    def index(self, text: str):

        # ✅ Step 1: Chunking
        chunks = self.chunker.split(text)

        # ✅ Step 2: Process each chunk
        for i, chunk in enumerate(chunks):

            enriched = self.enricher.enrich(chunk)

            metadata = build_metadata(enriched, chunk_id=f"chunk_{i}")

            # ✅ Step 3: Embed
            vector = self.embedder.embed_query(metadata["embedding_text"])

            # ✅ Step 4: Store in vector DB
            self.vector_store.add(
                id=metadata["chunk_id"],
                vector=vector,
                metadata=metadata
            )
        