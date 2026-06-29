from domain.reranker import BaseReranker


class SimpleMetadataReranker(BaseReranker):
    """
    Lightweight reranker using metadata signals
    """

    def __init__(self, config=None, debug=False):
        self.config = config or {
            "domain_weight": 0.2,
            "concept_weight": 0.1,
            "entity_weight": 0.1,
            "keyword_weight": 0.02
        }
        self.debug = debug  # ✅ Debug flag

    def rerank(self, query_obj, results):
        reranked = []

        if self.debug:
            print("\n🔁 RERANKER DEBUG START\n")

        for i, res in enumerate(results):
            meta = res.get("metadata", {})
            base_score = res.get("distance", 0)

            boost = 0
            debug_messages = []

            # ✅ Domain boost
            if meta.get("domain") in query_obj.domains:
                boost += self.config["domain_weight"]
                debug_messages.append(f"Domain match (+{self.config['domain_weight']})")

            # ✅ Concept overlap
            meta_concepts = set(meta.get("concepts", []))
            query_concepts = set(query_obj.concepts)

            concept_overlap = len(meta_concepts & query_concepts)
            if concept_overlap:
                gain = concept_overlap * self.config["concept_weight"]
                boost += gain
                debug_messages.append(f"Concept overlap {concept_overlap} (+{gain})")

            # ✅ Entity overlap
            meta_entities = set(meta.get("entities", []))
            query_entities = set(query_obj.entities)

            entity_overlap = len(meta_entities & query_entities)
            if entity_overlap:
                gain = entity_overlap * self.config["entity_weight"]
                boost += gain
                debug_messages.append(f"Entity overlap {entity_overlap} (+{gain})")

            # ✅ Keyword bonus
            text = (meta.get("text", "") or "").lower()
            keyword_hits = 0

            for word in query_obj.embedding_text.split():
                if word in text:
                    boost += self.config["keyword_weight"]
                    keyword_hits += 1

            if keyword_hits:
                debug_messages.append(
                    f"Keyword hits {keyword_hits} (+{keyword_hits * self.config['keyword_weight']})"
                )

            # ✅ Final score
            adjusted_score = base_score - boost

            res["rerank_score"] = adjusted_score
            reranked.append(res)

            # ✅ Debug print per result
            if self.debug:
                print(f"""
Result {i+1}
-----------
Chunk ID    : {res.get("id")}
Base Score  : {base_score}
Boost       : {boost}
Final Score : {adjusted_score}
Details     : {', '.join(debug_messages) if debug_messages else 'No boosts'}
""")

        # ✅ Sort (lower is better)
        reranked.sort(key=lambda x: x["rerank_score"])

        # ✅ Final ordering debug
        if self.debug:
            print("✅ FINAL ORDER AFTER RERANK:\n")
            for i, r in enumerate(reranked):
                print(f"{i+1}. {r.get('id')} → {r.get('rerank_score')}")

        return reranked